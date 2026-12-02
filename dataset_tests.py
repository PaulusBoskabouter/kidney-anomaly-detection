"""
No need to really document any of this. It's a short script for collecting important data about the train/test/val split.
Alongside tile count per different image embedder.
"""

import matplotlib.pyplot as plt
import pandas as pd
import torch
import sys

from pathlib import Path



if __name__ == "__main__":
    SPLIT = {}
    SPLIT_DF = pd.read_csv(Path('classifiers')/ 'metadata' / "split.csv", dtype=str)

    for split_type in ['train', 'val', 'test']:
        for x in SPLIT_DF[split_type].unique():
            SPLIT[x] = split_type

    METADATA = pd.read_csv(Path('classifiers')/ 'metadata' / "open_tggates_master_list.csv", usecols=['slide_id', 'findings', 'subject_organ_UID', 'abnormal'], dtype=str)
    EMBEDDING_DIR = Path(sys.argv[1])
    OUT_FOLDER = Path('output') / 'dataset'
    OUT_FOLDER.mkdir(exist_ok=True, parents=True)

    tile_counter = {'h-optimus-1': 0, 'conchv15': 0, 'gigapath': 0, 'virchow2': 0, 'dinov2-large': 0}

    for model in tile_counter.keys():
        files = {
            'train': [],
            'val': [],
            'test': []
        }

        labels = {
            'train': [],
            'val': [],
            'test': []
        }

        tile_label_count = {
            'train' : {0: 0, 1:0},
            'val' : {0: 0, 1:0},
            'test' : {0: 0, 1:0},
        }

        file_label_count = {
            'train' : {0: 0, 1:0},
            'val' : {0: 0, 1:0},
            'test' : {0: 0, 1:0},
        }



        EMBEDDINGS = list((EMBEDDING_DIR / model / 'tile_embeddings').rglob("*.pt"))
        METADATA = pd.read_csv(Path('classifiers')/ 'metadata' / "open_tggates_master_list.csv", dtype=str) #usecols=['slide_id', 'findings', 'subject_organ_UID', 'abnormal'], dtype=str)


        for file in EMBEDDINGS:
            uid = list(METADATA[METADATA['slide_id'] == file.stem]['subject_organ_UID'])[0]
            label = int(list(METADATA[METADATA['slide_id'] == file.stem]['abnormal'])[0])
            split_type = SPLIT[uid]
            tiles = torch.load(file)
            tile_label_count[split_type][label] += tiles.shape[0]
            tile_counter[model] += tiles.shape[0]
            file_label_count[split_type][label] += 1


        # Display the label proportions over all tiles and slides
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        class_names = {0: "normal", 1: "abnormal"}
        colors = {0: "#4C72B0", 1: "#C44E52"}

        for row, (title, counts) in enumerate([("Tiles", tile_label_count),
                                                ("Slides", file_label_count)]):
            df = pd.DataFrame(counts).T.rename(columns=class_names)  # index = split
            df = df.loc[["train", "val", "test"]]

            # absolute counts
            ax = axes[row, 0]
            df.plot.bar(ax=ax, color=[colors[0], colors[1]], rot=0)
            ax.set_title(f"{title}: absolute counts")
            ax.set_ylabel("count")
            for c in ax.containers:
                ax.bar_label(c, fontsize=8)

            # proportions (avoid divide-by-zero for empty splits)
            ax = axes[row, 1]
            prop = df.div(df.sum(axis=1).replace(0, float("nan")), axis=0)
            prop.plot.bar(ax=ax, stacked=True, color=[colors[0], colors[1]], rot=0)
            ax.set_title(f"{title}: class proportion")
            ax.set_ylabel("fraction")
            ax.set_ylim(0, 1)
            ax.axhline(0.5, color="k", ls="--", lw=0.8)

        fig.suptitle(f"Class balance per split {model}".strip())
        fig.tight_layout()
        fig.savefig(OUT_FOLDER / f"class_balance_{model}.png", dpi=200)


    # Plot the different
    models = list(tile_counter)
    counts = [tile_counter[m] for m in models]
    ref = max(counts)
    pct = [(c - ref) / ref * 100 for c in counts]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # raw counts (from zero, so the bars aren't misleading)
    bars = axes[0].bar(models, counts, color=plt.cm.tab10.colors[:len(models)])
    axes[0].bar_label(bars, fmt="{:,.0f}", fontsize=8, padding=2)
    axes[0].set_title("Total tiles per model")
    axes[0].set_ylabel("tiles")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].margins(y=0.1)

    # difference to the model with the most tiles
    bars = axes[1].bar(models, pct, color=plt.cm.tab10.colors[:len(models)])
    axes[1].bar_label(bars, fmt="%.2f%%", fontsize=8, padding=2)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_title("Difference vs. model with most tiles")
    axes[1].set_ylabel("difference (%)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].margins(y=0.15)

    fig.tight_layout()

    fig.savefig(OUT_FOLDER/ "tile_counts_per_model.png", dpi=200)
