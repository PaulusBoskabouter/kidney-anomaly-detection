import pandas as pd
import torch
from pathlib import Path
import numpy as np

class SlideLoader(torch.utils.data.Dataset):
    def __init__(self, files, labels, method:str|None=None):
        aggregation = {
            "mean":    lambda x: x.mean(dim=0),
            "max":     lambda x: x.max(dim=0).values,
            "min":     lambda x: x.min(dim=0).values,
            "std":     lambda x: x.std(dim=0, unbiased=False),  # unbiased=False avoids NaN for N=1
            None:      lambda x: x
        }
        assert method in aggregation.keys(), f"{method} doesn't aggregation method doesn't exist: | None | 'max' | 'min' | 'std' | 'mean' |"
        self.aggregation_method = aggregation[method]
        self.files, self.labels = files, labels

    def _load(self, paths) -> torch.Tensor:
        if isinstance(paths, (str, Path)):
            paths = [paths]                                   # a single file still works
        xs = []
        for path in paths:
            x = torch.as_tensor(torch.load(path, map_location="cpu")).float()
            xs.append(x.unsqueeze(0) if x.ndim == 1 else x)   # guard against a single (D,) vector
        return torch.cat(xs, dim=0)                           # all tiles of the animal in one (N_total, D) matrix

    def __getitem__(self, idx):
        x = self.aggregation_method(self._load(self.files[idx]))
        return x, self.labels[idx]

    def __len__(self):
        return len(self.files)



def get_split(model, embedding_dir:Path, tuning_split_pct:float=0.2):
    SPLIT = {}
    EMBEDDINGS = sorted(list((embedding_dir / model / 'tile_embeddings').rglob("*.pt")))
    SPLIT_DF = pd.read_csv(Path('classifiers')/ 'metadata' / "split.csv", dtype=str)
    METADATA = pd.read_csv(Path('classifiers')/ 'metadata' / "open_tggates_master_list.csv", usecols=['slide_id', 'findings', 'subject_organ_UID', 'subject_UID', 'abnormal'], dtype=str)

    for split_type in ['train', 'val', 'test']:
        for x in SPLIT_DF[split_type].unique():
            SPLIT[x] = split_type

    files = {
        'train': [],
        'tune_train': [],
        'val': [],
        'tune_val': [],
        'test': []
    }

    labels = {
        'train': [],
        'tune_train': [],
        'val': [],
        'tune_val': [],
        'test': []
    }



    kidney_metadata = METADATA[METADATA['subject_organ_UID'].str.endswith('_K')]
    meta = kidney_metadata.set_index('slide_id')

    # One sample = all slides of the same animal+organ (subject_organ_UID)
    by_uid = {}
    for file in EMBEDDINGS:
        by_uid.setdefault(meta.loc[file.stem, 'subject_organ_UID'], []).append(file)
    print(f"{len(EMBEDDINGS)} slides -> {len(by_uid)} samples")

    animal_splits = {}
    for uid, group in by_uid.items():
        group_labels = {int(meta.loc[f.stem, 'abnormal']) for f in group}
        assert len(group_labels) == 1, f"{uid}: slides of one animal disagree on the label {group_labels}"

        split_type = SPLIT[uid]
        files[split_type].append(group)
        labels[split_type].append(group_labels.pop())

        animal_splits.setdefault(meta.loc[group[0].stem, 'subject_UID'], set()).add(split_type)

    # no animal may appear in more than one split
    assert all(len(s) == 1 for s in animal_splits.values()), "an animal appears in more than one split"

    print("DONT FORGET DEBUG STATEMENT IN DATALOADER")
    files['tune_train'] += [files['train'][0] for _ in range (100)]
    files['tune_val'] += [files['train'][0] for _ in range (100)]
    labels['tune_train'] = list(np.random.random_integers(0, 1, len(files['tune_train'])))
    labels['tune_val'] = list(np.random.random_integers(0, 1, len(files['tune_val'])))
    files['train'] = files['tune_train']
    files['val'] = files['tune_train']
    files['test'] = files['tune_train']
    labels['train'] = labels['tune_train']
    labels['val'] = labels['tune_train']
    labels['test'] = labels['tune_train']

    # THIS IS THE ACUTAL PIECE OF CODE THAT'S REQUIRED!
    # portion_size = len(files['train']) * tuning_split_pct
    # files['tune_train'] = files['train'][:portion_size]
    # labels['tune_train'] = labels['train'][:portion_size]
    # files['tune_val'] = files['train'][portion_size:portion_size*2]
    # labels['tune_val'] = labels['train'][portion_size:portion_size*2]

    return files, labels
