"""Neural network predicting squat, bench and deadlift jointly as a probability distribution.

The network outputs, per example, the means of the three lifts and a 3x3 covariance (via
its Cholesky factor), as a multivariate normal or Student-t. The total is the sum of the
lifts, so its distribution follows from the same parameters. Optionally, a GRU encodes the
lifter's recent meets (see sequences.py) and its summary joins the MLP input.
"""

import torch
from pyro.distributions import MultivariateStudentT
from scipy import stats
from torch import nn
from torch.distributions import MultivariateNormal, Normal, StudentT

DISTRIBUTIONS = ("normal", "studentt")
MIN_SCALE = 1e-3  # keeps the covariance positive definite (in standardised units)


class LiftModel(nn.Module):
    target_mean: torch.Tensor  # registered buffers, declared for type checkers
    target_std: torch.Tensor

    def __init__(
        self,
        n_numeric: int,
        cardinalities: list[int],
        target_mean: torch.Tensor,
        target_std: torch.Tensor,
        dist: str = "normal",
        hidden: int = 256,
        n_layers: int = 3,
        dropout: float = 0.1,
        n_step_features: int = 0,
        history_dim: int = 64,
    ):
        super().__init__()
        if dist not in DISTRIBUTIONS:
            raise ValueError(f"dist must be one of {DISTRIBUTIONS}, got {dist!r}")
        self.dist = dist
        dims = [min(16, (size + 1) // 2) for size in cardinalities]
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, dim) for size, dim in zip(cardinalities, dims, strict=True)
        )
        width = 2 * n_numeric + sum(dims)
        self.history = None
        if n_step_features:  # sequence version: GRU over the lifter's recent meets
            self.history = nn.GRU(n_step_features, history_dim, batch_first=True)
            width += history_dim
        layers = []
        for _ in range(n_layers):
            layers += [nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, 9)  # 3 means, 3 log-scales, 3 correlations
        self.register_buffer("target_mean", torch.as_tensor(target_mean, dtype=torch.float32))
        self.register_buffer("target_std", torch.as_tensor(target_std, dtype=torch.float32))
        if dist == "studentt":
            self.raw_df = nn.Parameter(torch.tensor(1.0))  # learned, shared by all examples

    def df(self) -> torch.Tensor:
        """Student-t degrees of freedom, kept above 2 so the variance exists."""
        return 2 + nn.functional.softplus(self.raw_df)

    def encode_history(self, seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Last GRU state per row; zeros for rows without history (length 0)."""
        assert self.history is not None
        packed = nn.utils.rnn.pack_padded_sequence(
            seq, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, last = self.history(packed)
        return last[0] * (lengths > 0).unsqueeze(1).to(last.dtype)

    def forward(
        self,
        num: torch.Tensor,
        missing: torch.Tensor,
        cat: torch.Tensor,
        seq: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ):
        embedded = [emb(cat[:, i]) for i, emb in enumerate(self.embeddings)]
        inputs = [num, missing, *embedded]
        if self.history is not None:
            assert seq is not None and lengths is not None, "sequence model needs seq and lengths"
            inputs.append(self.encode_history(seq, lengths))
        out = self.head(self.body(torch.cat(inputs, dim=1)))

        # The network works in standardised units; convert to kg here.
        loc = self.target_mean + self.target_std * out[:, :3]
        tril = torch.zeros(len(out), 3, 3, device=out.device)
        tril[:, [0, 1, 2], [0, 1, 2]] = nn.functional.softplus(out[:, 3:6]) + MIN_SCALE
        tril[:, [1, 2, 2], [0, 0, 1]] = out[:, 6:9]
        tril = self.target_std[:, None] * tril

        if self.dist == "normal":
            return MultivariateNormal(loc, scale_tril=tril)
        return MultivariateStudentT(self.df(), loc, tril)


def total_distribution(dist):
    """Distribution of squat + bench + deadlift."""
    loc = dist.loc.sum(-1)
    scale = dist.scale_tril.sum(-2).square().sum(-1).sqrt()  # sqrt(1' L L' 1)
    if isinstance(dist, MultivariateNormal):
        return Normal(loc, scale)
    return StudentT(dist.df, loc, scale)


def nll(dist, lifts: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood. Rows without a full lift breakdown use the total only."""
    known = ~lifts.isnan().any(dim=1)
    # NaN inputs would poison the gradients even in unselected rows, so fill them first.
    log_prob = torch.where(
        known,
        dist.log_prob(lifts.nan_to_num()),
        total_distribution(dist).log_prob(total),
    )
    return -log_prob.mean()


def predict(dist, level: float = 0.8) -> dict[str, torch.Tensor]:
    """Mean and central `level` interval for squat, bench, deadlift and total (columns, kg)."""
    lifts_scale = dist.scale_tril.square().sum(-1).sqrt()  # sqrt of the covariance diagonal
    total = total_distribution(dist)
    mean = torch.cat([dist.loc, total.loc[:, None]], dim=1)
    scale = torch.cat([lifts_scale, total.scale[:, None]], dim=1)
    q = (1 + level) / 2
    if isinstance(dist, MultivariateNormal):
        z = float(stats.norm.ppf(q))
    else:
        z = float(
            stats.t.ppf(q, dist.df.flatten()[0].detach().item())
        )  # df is shared, broadcast per row
    return {"mean": mean, "low": mean - z * scale, "high": mean + z * scale}
