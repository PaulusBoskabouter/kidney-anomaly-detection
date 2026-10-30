import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path


class TileBatches(torch.utils.data.Dataset):
    """
    Tile-level dataset that serves ready-made, shuffled batches of tile embeddings.

    Every item is one whole batch: B tiles drawn without replacement from all tiles of one split, so each epoch
    visits every tile once and each batch mixes tiles from many different slides. The first time a (model, split)
    pair is used, a cache is built from the per-slide `.pt` embeddings: all tiles are stored back to back in one flat
    fp16 file, plus one label per tile. Afterwards, batches are read from that file with `np.memmap`, so only the
    requested rows are loaded. Use it with `DataLoader(..., batch_size=None)`, because items are already batches.

    Parameters
    ----------
    model : str
        Name of the foundation model, used to find `embeddings/<model>/tile_embeddings` and to name the cache files.
    split_type : str
        Which split to serve, one of 'train', 'val' or 'test'.
    D : int
        Embedding dimension of the model (columns per tile). Checked against the data when the cache is built.
    B : int, default 256
        Number of tiles per batch.
    seed : int, default 0
        Seed for the per-epoch shuffle. The same (seed, epoch) always gives the same order.
    drop_last : bool, default True
        Skip the final batch if it has fewer than B tiles. Use False for validation/test so no tile is left out.
    cache_dir : str, default 'cache'
        Directory holding the cache files `<model>_<split>.bin` and `<model>_<split>_y.npy`.

    Attributes
    ----------
    bin_path : Path
        Flat fp16 file containing all tiles of the split, shape [n_tiles_total, D] once reshaped.
    labels_path : Path
        `.npy` file with one label per tile, in the same row order as `bin_path`.
    y : np.ndarray
        Labels per tile (uint8), loaded from `labels_path`.
    order : np.ndarray
        Shuffled row numbers for the current epoch, set by `set_epoch`.
    """

    def __init__(self, model, split_type, D, B=256, seed=0, drop_last=False, cache_dir="cache"):
        assert split_type in ("train", "val", "test"), split_type
        self.D, self.B, self.seed, self.drop_last = D, B, seed, drop_last
        self.bin_path = Path(cache_dir) / f"{model}_{split_type}.bin"
        self.labels_path = Path(cache_dir) / f"{model}_{split_type}_y.npy"

        if not (self.bin_path.exists() and self.labels_path.exists()):
            self._build_cache(model, split_type)

        self.y = np.load(self.labels_path)               # one label per tile (= per row)
        expected = len(self.y) * D * 2                   # rows x D numbers x 2 bytes (fp16)
        actual = self.bin_path.stat().st_size
        assert actual == expected, f"{self.bin_path}: {actual} bytes, expected {expected} (wrong D, or incomplete file?)"

        self.tiles = None                                # the big file is opened lazily, per worker
        self.set_epoch(0)

    # ---------- building the cache (runs once) ----------
    @staticmethod
    def _slides_of_split(model, split_type):
        """
        Find the embedding files and slide labels that belong to one split.

        Joins the available `.pt` embeddings with the master list (slide_id -> organ UID and label) and with
        `split.csv` (organ UID -> split), then keeps the slides of the requested split in a fixed order.

        Parameters
        ----------
        model : str
            Name of the foundation model whose embeddings are used.
        split_type : str
            One of 'train', 'val' or 'test'.

        Returns
        -------
        paths : list[Path]
            Embedding files of this split, sorted by slide_id so the cache is reproducible.
        labels : list[int]
            Slide-level label (0/1) for each path, in the same order.

        Raises
        ------
        AssertionError
            If an organ UID is in more than one split, or if any embedding has no metadata, split or label.
        """
        embeddings = list((Path("embeddings") / model / "tile_embeddings").rglob("*.pt"))
        splits = pd.read_csv(Path("metadata") / "split.csv", dtype=str)
        metadata = pd.read_csv(Path("metadata") / "open_tggates_master_list.csv", dtype=str,
                               usecols=["slide_id", "subject_organ_UID", "abnormal"])

        long = splits.melt(var_name="split", value_name="uid").dropna().drop_duplicates()
        assert long["uid"].is_unique, "a subject_organ_UID is in more than one split"
        uid_to_split = dict(zip(long["uid"], long["split"]))

        df = pd.DataFrame({"path": embeddings})
        df["slide_id"] = df["path"].map(lambda p: p.stem)
        df = df.merge(metadata, on="slide_id", how="left", validate="many_to_one")
        df["split"] = df["subject_organ_UID"].map(uid_to_split)

        bad = df[df["split"].isna() | df["abnormal"].isna()]
        assert bad.empty, f"{len(bad)} embeddings without metadata, split or label:\n{bad.head()}"

        subset = df[df["split"] == split_type].sort_values("slide_id")    # fixed order = reproducible cache
        return subset["path"].tolist(), subset["abnormal"].astype(int).tolist()

    def _build_cache(self, model, split_type):
        """
        Build the flat tile file and the per-tile label file for one split.

        Reads the slides of the split one at a time, appends their tiles (as fp16) to a temporary file and repeats
        the slide label once per tile. The `.bin` only gets its final name after the last slide, and the labels
        are saved last, so a crash halfway never leaves something that looks like a finished cache.

        Parameters
        ----------
        model : str
            Name of the foundation model whose embeddings are used.
        split_type : str
            One of 'train', 'val' or 'test'.

        Raises
        ------
        AssertionError
            If a slide's embedding dimension differs from `D`, or if converting to fp16 overflows (inf/nan).
        """
        paths, slide_labels = self._slides_of_split(model, split_type)
        self.bin_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.bin_path.with_name(self.bin_path.name + ".tmp")

        labels = []
        with open(tmp, "wb") as f:
            for path, y in zip(paths, slide_labels):                      # one slide at a time
                x = torch.load(path, map_location="cpu").half()           # [n_tiles, D]
                assert x.shape[1] == self.D, f"{path}: D={x.shape[1]}, expected {self.D}"
                assert torch.isfinite(x).all(), f"fp16 overflow in {path}"
                f.write(x.numpy().tobytes())
                labels.append(np.full(len(x), y, dtype=np.uint8))         # slide label, once per tile
        os.replace(tmp, self.bin_path)                                    # only now does the .bin "exist"
        np.save(self.labels_path, np.concatenate(labels))                 # labels last

    # ---------- serving batches ----------
    def set_epoch(self, epoch):
        """
        Reshuffle the tiles for a new epoch.

        Draws a random order over all tiles that depends only on (seed, epoch), so every epoch visits each
        tile exactly once and a restarted run can reproduce any epoch. Call it before iterating the DataLoader.

        Parameters
        ----------
        epoch : int
            Epoch number; different numbers give different shuffles.
        """
        rng = np.random.default_rng([self.seed, epoch])
        self.order = rng.permutation(len(self.y)).astype(np.int32)        # shuffled row numbers

    def __len__(self):
        """
        Number of batches in one epoch.

        Returns
        -------
        n_batches : int
            Total tiles // B if `drop_last` is True, otherwise rounded up so every tile is used.
        """
        n = len(self.y)
        return n // self.B if self.drop_last else -(-n // self.B)

    def __getitem__(self, b):
        """
        Read one batch of tiles.

        Takes the b-th chunk of the shuffled row order and loads just those rows from the memory-mapped file
        (opened on first use, so every DataLoader worker gets its own handle).

        Parameters
        ----------
        b : int
            Batch number, from 0 to len(self) - 1.

        Returns
        -------
        x : torch.Tensor
            Tile embeddings of shape [B, D] (float32). The last batch can be smaller if `drop_last` is False.
        y : torch.Tensor
            Label of each tile's slide, shape [B] (int64).
        """
        if self.tiles is None:
            self.tiles = np.memmap(self.bin_path, dtype=np.float16, mode="r").reshape(-1, self.D)
        rows = np.sort(self.order[b * self.B:(b + 1) * self.B])
        x = torch.from_numpy(self.tiles[rows].astype(np.float32))
        y = torch.from_numpy(self.y[rows].astype(np.int64))
        return x, y
