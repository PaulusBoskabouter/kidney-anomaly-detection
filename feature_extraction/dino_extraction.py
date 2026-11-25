import sys, os, shutil, torch
import shutil
import torch
import openslide

from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from tqdm import tqdm

INPUT_DIR = Path(sys.argv[1])
OUT_DIR = Path(sys.argv[2]) / 'embeddings' / 'dinov2-giant'

OUT_DIR.mkdir(exist_ok=True, parents=True)


from hs2p import (
    SegmentationConfig,
    MaskSamplingConfig,
    SlideSpec,
    TilingConfig,
    tile_slide,
    save_tiling_result,
    write_tiling_preview,
)


def extract_features(
    tile_dir: Path,
    output_path: Path,
    model_name: str = "facebook/dinov2-small",
    batch_size: int = 32,
):
    """
    Extract DINOv2 CLS-token features from a directory of image tiles.

    Images are processed in batches on the available device (CUDA or CPU).
    The extracted features are concatenated and saved as a PyTorch tensor.

    Parameters
    ----------
    tile_dir: Path
        Directory containing the individual tile images.
    output_path: Path
        Destination path for the extracted feature tensor (.pt).
    model_name: str
        Hugging Face model identifier for the DINOv2 model.
    batch_size: int
        Number of tiles processed simultaneously during inference.

    Returns
    -------
    torch.Tensor
        Feature tensor of shape (n_tiles, output_dim), stored on CPU.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    tile_paths = sorted(tile_dir.glob("tile_*.jpg"))

    if not tile_paths:
        raise ValueError(f"No tiles found in {tile_dir}")

    features = []

    with torch.inference_mode():
        for i in tqdm(range(0, len(tile_paths), batch_size), desc="Extracting features"):

            batch_paths = tile_paths[i:i + batch_size]

            images = [
                Image.open(path).convert("RGB")
                for path in batch_paths
            ]

            inputs = processor(
                images=images,
                return_tensors="pt",
            ).to(device)

            outputs = model(**inputs)

            batch_features = outputs.last_hidden_state[:, 0, :]
            features.append(batch_features.cpu())

    features = torch.cat(features, dim=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, output_path)

    return features


def process_slide(
    slide_path: Path,
    output_dir: Path,
    model_name: str = "facebook/dinov2-giant",
    batch_size: int = 128,
):
    """
    Tile a whole-slide image and extract DINOv2 features for each tile.

    Performs tissue segmentation, tile generation, tile export, and batched
    feature extraction. Individual tile images are temporarily stored on disk
    and removed after successful feature extraction.

    Tiling coordinates, metadata, and preview artifacts are saved separately.

    Parameters
    ----------
    slide_path: Path
        Path to the input whole-slide image (e.g. .svs).
    output_dir: Path
        Root directory for storing tiling artifacts and extracted features.
    model_name: str
        Hugging Face model identifier for the DINOv2 model.
    batch_size: int
        Number of tiles processed simultaneously during feature extraction.

    Returns
    -------
    torch.Tensor
        Feature tensor of shape (n_tiles, output_dim), stored on CPU.
    """

    slide_name = slide_path.stem



    # Directories
    tile_dir = output_dir / "temp_tiles" / slide_name
    feature_dir = output_dir / "features"

    # Start by clearing any potential leftover old tiles
    if tile_dir.exists():
        shutil.rmtree(tile_dir)

    tile_dir.mkdir(parents=True, exist_ok=True)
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
            requested_tile_size_px=224,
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

    artifacts = save_tiling_result(result, output_dir=output_dir)

    print(f"Generated {len(result.x)} tiles ({slide_path.name})")

    if result.x.size == 0:
        raise ValueError(f"No tiles generated for {slide_name}")

    write_tiling_preview(
        result=result,
        output_dir=output_dir,
        downsample=64,
    )

    # 2. Export individual tiles
    slide = openslide.OpenSlide(str(slide_path))
    try:
        for i, (x, y) in enumerate(zip(result.x, result.y)):

            tile = slide.read_region(
                (int(x), int(y)),
                0,
                (224, 224),
            )

            tile = tile.convert("RGB")
            tile.save(
                tile_dir / f"tile_{i:06d}.jpg",
                quality=100,
            )

    finally:
        slide.close()

    print(f"Exported {len(result.x)} tiles")

    # 3. Feature extraction
    feature_path = feature_dir / f"{slide_name}.pt"

    features = extract_features(
        tile_dir=tile_dir,
        output_path=feature_path,
        model_name=model_name,
        batch_size=batch_size,
    )

    return features


if __name__ == "__main__":
    os.environ["HF_TOKEN"] = open("./feature_extraction/TOKEN.txt").read().strip()

    done = [a.stem for a in OUT_DIR.rglob('*.pt')]
    todo = [file for file in INPUT_DIR.rglob('*.svs') if file.stem not in done]

    total = len(list(INPUT_DIR.rglob('*.svs')))
    counter = len(done)
    while todo:
        counter += 1
        print(f"Pre-processing and embedding file ({counter:5}/{total:5})")
        file = todo.pop()
        # Run pipeline
        features = process_slide(
            slide_path=file,
            output_dir=OUT_DIR
        )
