import json
import time
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import matplotlib

from sklearn.metrics import roc_auc_score, average_precision_score
from classifiers.models.dataloader import SlideLoader
from classifiers.utils import slide_metrics
from pathlib import Path
from torch.utils.data import DataLoader

matplotlib.use("Agg") # no display needed (headless)



class LinNetwork(nn.Module):
    def __init__(self, model_name: str, input_dim: int, results_dir: Path,
                    epochs: int = 250, batch_size:int=32, lr:float=1e-3, weight_decay:float=1e-4,
                    patience:int=5, min_delta:float=1e-4, num_workers:int=0) -> None:
        """
        Init function of the LinNetwork class.

        Parameters
        ----------
        model_name : str
            Name of this run.

        input_dim : int
            This had to be variable to account for different embeddings dimensions of the FMs

        Rest : ...
            The other parameters are self-explanatory and not noteworthy, they pertain to various (hyper)parameters.
        """
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Training related
        self.epochs, self.batch_size = epochs, batch_size
        self.lr, self.weight_decay = lr, weight_decay
        self.patience, self.min_delta = patience, min_delta
        self.num_workers = num_workers
        self.optim = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

        # Stats
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        self.best_epoch = None
        self.stopped_epoch = None

        # Device setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        # Output directories
        self.model_name = model_name
        self.results_dir = Path(results_dir) / model_name
        self.results_dir.mkdir(parents=True, exist_ok=True)


    def train_model(self, train_set:SlideLoader, val_set:SlideLoader, on_epoch_end=None) -> float:
        """
        Training loop of the model, requires a train and validation set as input.
        Everything (best model, history.json, training plot) is saved in results_dir / model_name.

        Parameters
        ----------
        train_set : SlideLoader
            SlideLoader class for getting the features of slides for training.

        val_set : SlideLoader
            SlideLoader class for getting the features of slides for validation.
        """


        print("Starting training on:", self.device)

        pos_frac = float(torch.as_tensor(list(train_set.labels)).float().mean())
        pos_weight = (1 - pos_frac) / pos_frac
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=self.device))

        pin = self.device.type == "cuda"
        train_loader = DataLoader(train_set, batch_size=self.batch_size, shuffle=True,
                                    num_workers=self.num_workers, pin_memory=pin)
        val_loader = DataLoader(val_set, batch_size=self.batch_size, shuffle=False,
                                num_workers=self.num_workers, pin_memory=pin)

        best_val, bad_epochs = float("inf"), 0
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = self._run_epoch(train_loader, criterion, True)
            va_loss, va_acc = self._run_epoch(val_loader, criterion, False)

            for key, value in zip(self.history, (tr_loss, va_loss, tr_acc, va_acc)):
                self.history[key].append(value)

            if on_epoch_end is not None:
                on_epoch_end(epoch, va_loss)

            improved = va_loss < best_val - self.min_delta
            if improved:
                best_val, self.best_epoch, bad_epochs = va_loss, epoch, 0
                self.save(self.results_dir, "best")
            else:
                bad_epochs += 1

            print(f"[{self.model_name}] epoch {epoch}/{self.epochs} | "
                    f"train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
                    f"val loss {va_loss:.4f} acc {va_acc:.3f} | {time.time() - t0:.0f}s"
                    f"{' | saved best' if improved else ''}")

            if bad_epochs >= self.patience:
                self.stopped_epoch = epoch
                print(f"Early stopping at epoch {epoch}, best epoch was {self.best_epoch}", flush=True)
                break

        self.load(self.results_dir, "best", load_history=False)
        config = dict(model_name=self.model_name, lr=self.lr, weight_decay=self.weight_decay,
                      batch_size=self.batch_size, patience=self.patience, min_delta=self.min_delta,
                      epochs=self.epochs, pos_weight=pos_weight)
        (self.results_dir / "history.json").write_text(json.dumps(
            {"config": config, **self.history, "best_epoch": self.best_epoch,
             "stopped_epoch": self.stopped_epoch, "best_val_loss": best_val}, indent=2))
        self.plot()
        return best_val

    def forward(self, x) -> torch.Tensor:
        """
        Forward pass of the model, x goes in y goes out, I'm not going to bother clarifying.
        """
        return self.net(x).squeeze(-1)         # [B, 1] -> [B]

    @torch.no_grad()
    def predict_proba(self, x) -> torch.Tensor:   # keep as is, batch-level
        return torch.sigmoid(self(x))

    @torch.no_grad()
    def predict_dataset(self, dataset):
        """Probabilities of the abnormal class and true labels for a whole dataset."""
        self.eval()
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                            num_workers=self.num_workers)
        probs, labels = [], []
        for x, y in loader:
            probs.append(self.predict_proba(x.to(self.device)).cpu())
            labels.append(y)
        return torch.cat(probs).numpy(), torch.cat(labels).numpy()

    @torch.no_grad()
    def evaluate(self, dataset, threshold=0.5):
        probs, labels = self.predict_dataset(dataset)

        return {
            "auroc": roc_auc_score(labels, probs),
            "auprc": average_precision_score(labels, probs),
            "accuracy": ((probs > threshold) == (labels > 0.5)).mean(),
        }


    def save(self, folder:Path, filestem:str) -> None:
        """
        Save the model state dictionary to a file.
        Parameters
        ----------
        folder : Path
            Directory to save the model.
        filestem : str
            Name of the file (without extension) to save the model.
        """
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), folder / f"{filestem}.pt")

    def load(self, folder: Path, filestem: str = 'best', load_history: bool = True) -> None:
        """
        Load the model weights, and optionally the training history, from a folder.
        Parameters
        ----------
        folder : Path
            Directory containing the saved model (and history.json).
        filestem : str
            Name of the weights file (without extension) to load.
        load_history : bool
            Also restore history, best_epoch and stopped_epoch from history.json.
        """
        folder = Path(folder)
        self.load_state_dict(torch.load(folder / f"{filestem}.pt", weights_only=True, map_location=self.device))

        # Loads the json
        history_path = folder / "history.json"
        if load_history and history_path.exists():
            data = json.loads(history_path.read_text())
            for key in self.history:
                self.history[key] = data[key]
            self.best_epoch = data.get("best_epoch")
            self.stopped_epoch = data.get("stopped_epoch")

    def test_metrics(self, dataset) -> dict:
        probs, labels = self.predict_dataset(dataset)
        return slide_metrics(labels, probs, thr=0.5)
    def plot(self) -> None:
        """
        Plot train/val loss and accuracy per epoch and save it in results_dir.
        Red dashed line = epoch of the saved best model, grey dotted line = epoch where early stopping triggered.
        """
        epochs = range(1, len(self.history["train_loss"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, metric, label in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
            ax.plot(epochs, self.history[f"train_{metric}"], label="train")
            ax.plot(epochs, self.history[f"val_{metric}"], label="validation")
            if self.best_epoch is not None:
                ax.axvline(self.best_epoch, color="red", linestyle="--", label=f"best (epoch {self.best_epoch})")
            if self.stopped_epoch is not None:
                ax.axvline(self.stopped_epoch, color="grey", linestyle=":", label=f"stopped (epoch {self.stopped_epoch})")
            ax.set_xlabel("epoch")
            ax.set_ylabel(label)
            ax.legend()
        fig.tight_layout()
        fig.savefig(self.results_dir / "training_curves.png", dpi=150)
        plt.close(fig)

    def _run_epoch(self, loader, criterion, train: bool) -> tuple[float, float]:
        """
        One pass over a loader. Returns (mean loss, accuracy) over the slides seen.

        Parameters
        ----------
        loader: torch.DataLoader
            Contains the SlideLoader torch.dataset class which is used for batching.
        cirterion: nn.BCEWithLogitsLoss
            Loss function.
        train: bool
            Boolean on wether the model is training or validating.
        """
        self.train(train)
        total_loss = torch.zeros((), device=self.device)
        total_correct = torch.zeros((), device=self.device)
        total_n = 0

        with torch.set_grad_enabled(train):
            for x, y in loader:
                x = x.to(self.device, non_blocking=True)
                y = y.float().to(self.device, non_blocking=True)

                logits = self.forward(x)
                loss = criterion(logits, y)
                if train:
                    self.optim.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optim.step()

                n = len(y)
                total_loss += loss.detach() * n                # weight by batch size (last batch is smaller)
                total_correct += ((logits.detach() > 0) == (y > 0.5)).sum()
                total_n += n

        return total_loss.item() / total_n, total_correct.item() / total_n
