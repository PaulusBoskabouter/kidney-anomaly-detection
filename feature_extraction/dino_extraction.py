import os
import sys
import random
from pathlib import Path

import numpy as np
import openslide
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from hs2p import (
    SegmentationConfig,
    MaskSamplingConfig,
    SlideSpec,
    TilingConfig,
    tile_slide,
)

INPUT_DIR = Path(sys.argv[1])
OUT_DIR = Path(sys.argv[2]) / "embeddings" / "dinov2-giant"
OUT_DIR.mkdir(exist_ok=True, parents=True)

MODEL_NAME = "facebook/dinov2-giant"
TILE_SIZE = 224
BATCH_SIZE = 128
NUM_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))

# Keep both False to match your previously extracted features exactly
# (HF default: resize to 256, then center-crop to 224, which drops the
# outer ~12% of each tile). Set USE_FULL_TILE=True to feed the whole 224px
# tile; then do it for the entire dataset.
USE_FULL_TILE = False
# fp16/bf16 autocast: big speedup for ViT-g, tiny effect on embeddings.
# Like the above, keep it consistent across the dataset.
USE_AMP = False
AMP_DTYPE = torch.bfloat16


class SlideTiles(Dataset):
    """Reads tiles straight from a whole-slide image, no disk round trip."""

    def __init__(self, slide_path: Path, xs, ys, tile_size: int = TILE_SIZE):
        self.slide_path = str(slide_path)
        self.xs = xs
        self.ys = ys
        self.tile_size = tile_size
        self.slide = None  # opened lazily, once per worker process

    def __len__(self):
        return len(self.xs)

    def __getitem__(self, i):
        if self.slide is None:
            self.slide = openslide.OpenSlide(self.slide_path)
        tile = self.slide.read_region(
            (int(self.xs[i]), int(self.ys[i])),
            0,
            (self.tile_size, self.tile_size),
        )
        return tile.convert("RGB")

    def close(self):
        if self.slide is not None:
            self.slide.close()
            self.slide = None


def collate_pil(images):
    # Keep PIL images as a list; the HF processor handles batching.
    return images


def extract_features(
    slide_path: Path,
    xs,
    ys,
    model,
    processor,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
):
    """
    Extract DINOv2 CLS-token features for tiles read directly from a slide.

    Tiles are read in DataLoader workers (overlapping slide I/O with GPU
    inference) and never written to disk. Order is preserved, so row i of the
    output corresponds to coordinate (xs[i], ys[i]).

    Parameters
    ----------
    slide_path: Path
        Path to the whole-slide image.
    xs, ys: array-like
        Level-0 tile coordinates.
    model, processor:
        Preloaded DINOv2 model (on device, eval mode) and image processor.
    device: torch.device
        Device the model lives on.
    batch_size: int
        Number of tiles per forward pass.
    num_workers: int
        Number of DataLoader worker processes for slide reading.

    Returns
    -------
    torch.Tensor
        Feature tensor of shape (n_tiles, output_dim), stored on CPU.
    """
    dataset = SlideTiles(slide_path, xs, ys)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_pil,
        shuffle=False,  # order must match coordinates
        prefetch_factor=2 if num_workers > 0 else None,
    )

    features = []
    try:
        with torch.inference_mode():
            for images in tqdm(
                loader,
                desc=f"Extracting features on {device}",
                total=len(loader),
            ):
                inputs = processor(images=images, return_tensors="pt").to(device)

                with torch.autocast(
                    device_type=device.type,
                    dtype=AMP_DTYPE,
                    enabled=USE_AMP and device.type == "cuda",
                ):
                    outputs = model(**inputs)

                batch_features = outputs.last_hidden_state[:, 0, :]
                features.append(batch_features.float().cpu())
    finally:
        dataset.close()  # only matters when num_workers == 0

    return torch.cat(features, dim=0)


def process_slide(
    slide_path: Path,
    output_dir: Path,
    model,
    processor,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
):
    """
    Tile a whole-slide image and extract DINOv2 features for each tile.

    Performs tissue segmentation and tile generation, then reads tiles
    directly from the slide in memory and embeds them in batches. Only the
    final feature tensor is written to disk.

    Parameters
    ----------
    slide_path: Path
        Path to the input whole-slide image (e.g. .svs).
    output_dir: Path
        Root directory for storing extracted features.
    model, processor:
        Preloaded DINOv2 model and image processor.
    device: torch.device
        Device the model lives on.
    batch_size: int
        Number of tiles processed simultaneously during feature extraction.
    """
    slide_name = slide_path.stem
    feature_dir = output_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tiling
    result = tile_slide(
        SlideSpec(
            sample_id=slide_name,
            image_path=slide_path,
        ),
        tiling=TilingConfig(
            backend="openslide",
            mask_backend="openslide",
            requested_spacing_um=0.5,
            requested_tile_size_px=TILE_SIZE,
            tolerance=0.0,
            overlap=0.0,
        ),
        segmentation=SegmentationConfig(
            method="hsv",
            downsample=64,
            sthresh_up=2,
        ),
        masks=MaskSamplingConfig(
            pixel_mapping={
                "background": (0,),
                "tissue": (1,),
            },
            min_coverage={
                "tissue": 0.3,
            },
        ),
    )

    print(f"Generated {len(result.x)} tiles ({slide_path.name})")

    if result.x.size == 0:
        raise ValueError(f"No tiles generated for {slide_name}")

    # 2. Feature extraction straight from the slide
    features = extract_features(
        slide_path=slide_path,
        xs=result.x,
        ys=result.y,
        model=model,
        processor=processor,
        device=device,
        batch_size=batch_size,
    )

    # 3. Atomic save (tmp + replace)
    feature_path = feature_dir / f"{slide_name}.pt"
    tmp_path = feature_path.with_name(feature_path.name + ".tmp")
    torch.save(features, tmp_path)
    tmp_path.replace(feature_path)


def load_model(model_name: str = MODEL_NAME):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = AutoImageProcessor.from_pretrained(
        model_name, do_resize=False, do_center_crop=False
    )

    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return model, processor, device


if __name__ == "__main__":
    feature_dir = OUT_DIR / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    slides = list(INPUT_DIR.rglob("*/Kidney/*.svs"))
    random.shuffle(slides)

    total = len(slides)
    completed = 0
    skipped = 0
    error = 0

    print(f"Found {total} slides")

    # Load the model once, not per slide
    model, processor, device = load_model()

    for slide in slides:
        feature_path = feature_dir / f"{slide.stem}.pt"
        lock_path = feature_dir / f"{slide.stem}.lock"

        # Already successfully processed
        if feature_path.exists():
            skipped += 1
            continue

        # Atomically claim the slide
        try:
            lock_path.touch(exist_ok=False)
        except FileExistsError:
            skipped += 1
            continue

        # Check again after acquiring the lock
        if feature_path.exists():
            lock_path.unlink(missing_ok=True)
            skipped += 1
            continue

        print(
            f"Processing ({completed + 1}/{total - skipped}): "
            f"{slide.name}"
        )

        try:
            process_slide(
                slide_path=slide,
                output_dir=OUT_DIR,
                model=model,
                processor=processor,
                device=device,
            )

            completed += 1

        except Exception as e:
            print(f"ERROR processing {slide.name}: {e}")
            error += 1

        finally:
            # Release claim
            lock_path.unlink(missing_ok=True)

    print(
        f"Finished. Completed: {completed}, "
        f"Errors: {error}, "
        f"Skipped: {skipped}, Total: {total}"
    )
