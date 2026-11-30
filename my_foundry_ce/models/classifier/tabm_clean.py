import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tabm import TabM

from neuralk_foundry_ce.models.classifier.base import ClassifierModel
from neuralk_foundry_ce.utils.splitting import with_masked_split
from neuralk_foundry_ce.config import global_config


class TabMClassifier(ClassifierModel):
    """
    Train a TabM classifier on tabular data.

    Inputs
    ------
    - X : Feature matrix for training or prediction.
    - y : Target labels (for training only).
    - splits : Optional train/val/test split masks.

    Outputs
    -------
    - y_pred : Predicted class labels.
    - y_score : Class probabilities (if available and requested).

    Notes
    -----
    Requires `tabm` to be installed with `pip install tabm`.
    """
    name = "my-tabm-classifier"

    def __init__(self):
        super().__init__()
        self.n_ensemble = 50

    def init_model(self, config):
        self.config = config

    def _prep_X(self, X):
        """Convert X to float32 numpy, clean non-finite values (NaN/inf)."""
        X_arr = np.asarray(X, dtype=np.float32)
        # Replace non-finite values (rare on tabular, common on text embeddings edge cases).
        if not np.isfinite(X_arr).all():
            X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        return X_arr

    @with_masked_split
    def train(self, X, y):
        # Prep + fit input standardization (train-time mean/std). TabM has no internal
        # scaling and blows up on unscaled high-dim inputs (e.g. fasttext embeddings).
        X_arr = self._prep_X(X)
        self.x_mean_ = X_arr.mean(axis=0)
        self.x_std_ = X_arr.std(axis=0)
        self.x_std_[self.x_std_ < 1e-6] = 1.0  # avoid divide-by-zero on constant columns
        X_arr = (X_arr - self.x_mean_) / self.x_std_

        n_num_features = X_arr.shape[1]
        d_out = len(np.unique(y))
        self.n_classes = d_out

        self.model = TabM.make(
            n_num_features=n_num_features,
            d_out=d_out,
            ).to(global_config.device)

        #defining training parameters
        n_epochs = 10
        batch_size = 16
        criterion = nn.CrossEntropyLoss()

        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"]
        )

        #training loop
        X_t = torch.tensor(X_arr, dtype=torch.float32, device=global_config.device)
        y_t = torch.tensor(np.asarray(y), device=global_config.device)

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True
        )

        self.model.train()
        for _ in range(n_epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.model(xb)  # (B, K, d_out)
                k = logits.shape[1]
                logits_flat = logits.reshape(-1, logits.shape[-1])  # (B*K, d_out)
                yb_flat = yb.unsqueeze(1).expand(-1, k).reshape(-1)  # (B*K,)
                loss = criterion(logits_flat, yb_flat.long())
                # Skip pathological batches that produced NaN loss rather than
                # letting bad updates poison the weights.
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                # Gradient clipping: another safety net for high-dim inputs.
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()


    @with_masked_split
    def forward(self, X):
        X_arr = self._prep_X(X)
        X_arr = (X_arr - self.x_mean_) / self.x_std_
        X_t = torch.tensor(X_arr, dtype=torch.float32, device=global_config.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_t)  # (B, K, d_out)
            # Average logits across ensemble, then softmax. Clamp before softmax
            # to prevent overflow when a divergent training run left large logits.
            logits_mean = logits.mean(dim=1).clamp(min=-50.0, max=50.0)
            y_score = torch.softmax(logits_mean, dim=1)

        y_score = y_score.cpu().numpy()
        # Final safety net: if any prediction row is still non-finite, fall back
        # to a uniform prior for that row so downstream metrics don't crash.
        bad = ~np.isfinite(y_score).all(axis=1)
        if bad.any():
            y_score[bad] = 1.0 / self.n_classes
        self.extras["y_score"] = y_score

        return np.argmax(y_score, axis=1)

    def get_fixed_params(self, inputs):
        return {}

    def get_model_params(self, trial, inputs):
        return {
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        }
