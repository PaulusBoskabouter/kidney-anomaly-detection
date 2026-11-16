import torch
from pathlib import Path


class SlideLoader(torch.utils.data.Dataset):
    def __init__(self, files, labels, method=None):
        aggregation = {
            "mean":    lambda x: x.mean(dim=0),
            "max":     lambda x: x.max(dim=0).values,
            "min":     lambda x: x.min(dim=0).values,
            "std":     lambda x: x.std(dim=0, unbiased=False),  # unbiased=False avoids NaN for N=1
            None:    lambda x: x
        }
        assert method in aggregation.keys(), f"{method} doesn't aggregation method doesn't exist: | None | 'max' | 'min' | 'std' | 'mean' |"
        self.aggregation_method = aggregation[method] # None | 'max' | 'min' | 'std' | 'mean' | 'something more clever?'

        self.files = files
        self.labels = labels
        # Uncomment for testing
        # self.files = [files[0] for i in range(100)]
        # self.labels = [torch.randint(0, 2, ()).float() for i in range(100)]


    def _load(self, path: Path) -> torch.Tensor:
        obj = torch.load(path, map_location="cpu")
        x = torch.as_tensor(obj).float()
        return x.unsqueeze(0) if x.ndim == 1 else x  # guard against a single (D,) vector

    def __getitem__(self, idx):
        x = self.aggregation_method(self._load(self.files[idx]))

        # For testing#
        #print("FAKE DATA!")
        #return torch.rand_like(x), torch.randint(0, 2, ()).float()
        ###############

        return x, self.labels[idx]

    def __len__(self):
            return len(self.files)
