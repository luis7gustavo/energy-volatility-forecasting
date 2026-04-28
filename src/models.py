"""
models.py
---------
PyTorch model definitions and training utilities.

Architecture : EnergyRNN
    - Unified LSTM / GRU backbone, selected at construction time.
    - BatchNorm on the last hidden state.
    - MLP head  →  [Linear(64→32) → ReLU → Dropout → Linear(32→1)]

Training
    - Optimiser : AdamW with weight decay 1e-4
    - Scheduler : CosineAnnealingLR (warm restarts disabled for simplicity)
    - Early stopping: patience-based, restores best weights automatically.
"""

import numpy as np
import os
import tempfile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ── Device helper ───────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(arr: np.ndarray, device: torch.device = DEVICE) -> torch.Tensor:
    """Convert a numpy float32 array to a PyTorch tensor on *device*."""
    return torch.tensor(arr, dtype=torch.float32).to(device)


# ── Loss functions ──────────────────────────────────────────────────────────────

class HuberLoss(nn.Module):
    """
    Smooth L1 / Huber loss.
    Quadratic for |error| ≤ delta, linear beyond → robust to outliers.
    """
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = (pred - target).abs()
        loss = torch.where(
            diff <= self.delta,
            0.5 * diff ** 2,
            self.delta * (diff - 0.5 * self.delta),
        )
        return loss.mean()


LOSS_FNS: dict[str, nn.Module] = {
    "MSE":   nn.MSELoss(),
    "MAE":   nn.L1Loss(),
    "Huber": HuberLoss(delta=1.0),
}


# ── Model architecture ──────────────────────────────────────────────────────────

class EnergyRNN(nn.Module):
    """
    Recurrent neural network for energy-sector price forecasting.

    Supports both LSTM and GRU backbones via the *rnn_type* argument.

    Design decisions
    ----------------
    - BatchNorm on the last hidden state stabilises training across very
      different volatility regimes (pre vs post pandemic).
    - Dropout in the MLP head mitigates overfitting on short financial
      time series (≈ 750 trading days per regime).
    - A single linear output (no activation) for regression.

    Parameters
    ----------
    rnn_type    : "LSTM" or "GRU"
    input_size  : number of features (= number of tickers)
    hidden_size : number of hidden units in each RNN layer
    num_layers  : stacked RNN depth
    dropout     : applied between RNN layers AND in the MLP head
    """

    def __init__(
        self,
        rnn_type:    str = "LSTM",
        input_size:  int = 5,
        hidden_size: int = 64,
        num_layers:  int = 2,
        dropout:     float = 0.2,
    ):
        super().__init__()
        self.rnn_type = rnn_type

        rnn_cls = nn.LSTM if rnn_type == "LSTM" else nn.GRU
        # dropout is only applied between layers (not after last)
        self.rnn = rnn_cls(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.bn   = nn.BatchNorm1d(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)          # (batch, seq, hidden)
        last    = out[:, -1, :]       # take final time step
        return self.head(self.bn(last))

    def n_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Early stopping ──────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Monitor validation loss and stop training when no improvement is observed
    for *patience* consecutive epochs. Best weights are saved to disk and
    restored automatically.
    """

    def __init__(self, patience: int = 15, path: str = "/tmp/_es.pt"):
        self.patience = patience
        self.path     = path
        self.best     = np.inf
        self.counter  = 0
        self.best_ep  = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """Return True if training should stop."""
        if val_loss < self.best - 1e-7:
            self.best    = val_loss
            self.counter = 0
            self.best_ep = epoch
            torch.save(model.state_dict(), self.path)
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore(self, model: nn.Module) -> nn.Module:
        """Load the best checkpoint into *model* and return it."""
        model.load_state_dict(
            torch.load(self.path, map_location=DEVICE, weights_only=True)
        )
        return model


# ── Training loop ───────────────────────────────────────────────────────────────

def train_model(
    model:      EnergyRNN,
    X_tr:       np.ndarray,
    y_tr:       np.ndarray,
    X_va:       np.ndarray,
    y_va:       np.ndarray,
    loss_name:  str   = "MSE",
    lr:         float = 1e-3,
    epochs:     int   = 150,
    batch_size: int   = 32,
    patience:   int   = 15,
    name:       str   = "model",
    device:     torch.device = DEVICE,
) -> tuple[EnergyRNN, dict, int]:
    """
    Train *model* with early stopping and cosine LR annealing.

    Parameters
    ----------
    model      : EnergyRNN instance (already moved to *device*)
    X_tr, y_tr : training tensors (torch.Tensor or np.ndarray float32)
    X_va, y_va : validation tensors
    loss_name  : "MSE" | "MAE" | "Huber"
    lr         : initial learning rate
    epochs     : maximum epochs
    batch_size : mini-batch size
    patience   : early-stopping patience
    name       : unique identifier used for the checkpoint filename
    device     : torch device

    Returns
    -------
    model    : best model (weights restored from checkpoint)
    history  : {"train": [...], "val": [...]}  per-epoch losses
    best_ep  : epoch where validation loss was minimised
    """
    # Convert numpy arrays to tensors if necessary
    def _t(a):
        if isinstance(a, np.ndarray):
            return torch.tensor(a, dtype=torch.float32).to(device)
        return a.to(device)

    X_tr, y_tr, X_va, y_va = _t(X_tr), _t(y_tr), _t(X_va), _t(y_va)

    criterion = LOSS_FNS[loss_name]
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=epochs, eta_min=lr / 50
    )
    os.makedirs(tempfile.gettempdir(), exist_ok=True)
    es = EarlyStopping(
        patience=patience,
        path=os.path.join(tempfile.gettempdir(), f"{name}.pt"),
    )

    loader  = DataLoader(
        TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=False
    )
    history = {"train": [], "val": []}

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────
        model.train()
        batch_losses = []
        for Xb, yb in loader:
            optimiser.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            batch_losses.append(loss.item())
        train_loss = float(np.mean(batch_losses))

        # ── Validate ────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_va), y_va).item()

        history["train"].append(train_loss)
        history["val"].append(val_loss)
        scheduler.step()

        if es.step(val_loss, model, epoch):
            break

    model = es.restore(model)
    return model, history, es.best_ep
