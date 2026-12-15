"""Neural networks, FedAvg, and the two federated detectors (direct and distilled)."""
from __future__ import annotations

import copy
import logging
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score

LOG = logging.getLogger(__name__)


def get_device(cfg: dict) -> torch.device:
    want = cfg["runtime"]["device"]
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


class MLP(nn.Module):
    def __init__(self, sizes: list[int]):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        h = x
        for i, layer in enumerate(self.layers):
            h_prev = h
            h = layer(h)
            if i < len(self.layers) - 1:
                h = torch.relu(h)
        if return_hidden:
            return h, h_prev
        return h


def to_t(X: np.ndarray, device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)


# --------------------------------------------------------------------------------- FedAvg
def fedavg(global_net: nn.Module, n_clients: int, client_sizes: list[int],
           local_update: Callable[[nn.Module, int, int], None], rounds: int,
           server_hook: Callable[[nn.Module, int], None] | None = None) -> nn.Module:
    """Generic FedAvg (McMahan et al., 2017): weighted average of client models after local updates."""
    local = copy.deepcopy(global_net)
    w = np.asarray(client_sizes, float)
    w = w / w.sum()
    for r in range(rounds):
        acc = None
        gstate = copy.deepcopy(global_net.state_dict())
        for k in range(n_clients):
            if client_sizes[k] == 0:
                continue
            local.load_state_dict(gstate)
            local_update(local, k, r)
            st = local.state_dict()
            if acc is None:
                acc = {n: w[k] * p.detach().clone() for n, p in st.items()}
            else:
                for n, p in st.items():
                    acc[n] += w[k] * p.detach()
        global_net.load_state_dict(acc)
        if server_hook is not None:
            server_hook(global_net, r)
    return global_net


# --------------------------------------------------------------------------------- detector
class Detector:
    """Deployed detector f: logits -> softmax over categories; h = standardised penultimate layer."""

    def __init__(self, net: MLP, device, n_classes: int):
        self.net = net.eval()
        self.device = device
        self.n_classes = n_classes
        self.mu_h = None
        self.sd_h = None

    @torch.no_grad()
    def proba_t(self, X: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(X), dim=-1)

    @torch.no_grad()
    def proba(self, X: np.ndarray, batch: int = 65536) -> np.ndarray:
        out = [self.proba_t(to_t(X[i:i + batch], self.device)).cpu().numpy() for i in range(0, len(X), batch)]
        return np.vstack(out).astype(np.float64) if out else np.zeros((0, self.n_classes))

    @torch.no_grad()
    def h_raw(self, X: np.ndarray, batch: int = 65536) -> np.ndarray:
        out = []
        for i in range(0, len(X), batch):
            _, h = self.net(to_t(X[i:i + batch], self.device), return_hidden=True)
            out.append(h.cpu().numpy())
        return np.vstack(out).astype(np.float64)

    def h(self, X: np.ndarray) -> np.ndarray:
        return (self.h_raw(X) - self.mu_h) / self.sd_h

    def fit_h_standardiser(self, client_X: list[np.ndarray]) -> None:
        """Federated per-unit mean/sd of penultimate activations (clients send sums and squares)."""
        n, s1, s2 = 0, 0.0, 0.0
        for X in client_X:
            H = self.h_raw(X)
            n += len(H); s1 = s1 + H.sum(0); s2 = s2 + (H ** 2).sum(0)
        self.mu_h = s1 / n
        self.sd_h = np.sqrt(np.clip(s2 / n - self.mu_h ** 2, 0, None)) + 1e-6

    def export_numpy(self) -> dict:
        return {f"W{i}": l.weight.detach().cpu().numpy().T for i, l in enumerate(self.net.layers)} | \
               {f"b{i}": l.bias.detach().cpu().numpy() for i, l in enumerate(self.net.layers)}


class GBDTDetector(Detector):
    """Non-neural detector: the federated histogram GBDT used as the distillation teacher, deployed directly.

    f is queried as a black box (no gradients, no hidden layer). The representation h used by the open-loop
    baselines (FedLENS-h/-lite, routing) is the vector of per-iteration tree outputs (n_iter x n_trees_per_iter),
    standardised with federated per-unit statistics exactly as for the MLP.
    """

    def __init__(self, model, device, n_classes: int):
        self.model, self.device, self.n_classes = model, device, n_classes
        self.mu_h = None
        self.sd_h = None
        self.net = None

    def _proba_np(self, X: np.ndarray) -> np.ndarray:
        P = np.zeros((len(X), self.n_classes))
        if len(X):
            P[:, self.model.classes_] = self.model.predict_proba(X)
        return P

    @torch.no_grad()
    def proba_t(self, X: torch.Tensor) -> torch.Tensor:
        P = self._proba_np(X.detach().cpu().numpy())
        return torch.as_tensor(P, dtype=torch.float32, device=X.device)

    def proba(self, X: np.ndarray, batch: int = 200_000) -> np.ndarray:
        out = [self._proba_np(X[i:i + batch]) for i in range(0, len(X), batch)]
        return np.vstack(out) if out else np.zeros((0, self.n_classes))

    def h_raw(self, X: np.ndarray, batch: int = 20_000) -> np.ndarray:
        out = []
        for i in range(0, len(X), batch):
            stages = [np.asarray(s, float).reshape(len(X[i:i + batch]), -1)
                      for s in self.model.staged_decision_function(X[i:i + batch])]
            S = np.stack(stages, 1)                                     # (n, n_iter, k)
            inc = np.diff(S, axis=1, prepend=np.zeros_like(S[:, :1]))   # per-iteration tree outputs
            out.append(inc.reshape(len(S), -1))
        return np.vstack(out)

    def export_numpy(self) -> dict:
        return {}

    def n_params(self) -> int:
        return int(sum(p.get_n_leaf_nodes() * 2 - 1 for it in self.model._predictors for p in it))


def _local_sgd(net, X, Y, loss_fn, sample_w, epochs, batch, lr, gen, wd=0.0):
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    n = len(X)
    p = sample_w / sample_w.sum() if sample_w is not None else None
    for _ in range(epochs):
        idx = torch.multinomial(p, n, replacement=True, generator=gen) if p is not None else \
            torch.randperm(n, generator=gen, device=X.device)
        for s in range(0, n, batch):
            bi = idx[s:s + batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(X[bi]), Y[bi])
            loss.backward()
            opt.step()


def train_detector(kind: str, clients: list[tuple[np.ndarray, np.ndarray]], n_classes: int, cfg: dict,
                   device, seed: int, Xval: np.ndarray | None = None, yval: np.ndarray | None = None
                   ) -> tuple[Detector, dict]:
    """Train the federated detector.

    gbdt      : the histogram GBDT teacher below, deployed as the detector (non-neural, black box).
    direct    : FedAvg on cross-entropy with class-balanced resampling; lr chosen on validation runs.
    distilled : (FedLENS) federated histogram GBDT teacher (trained on the union of training clients,
                which is lossless for histogram GBDT under horizontal federation), MLP regressing the
                teacher's centred log-probabilities by FedAvg, plus FedDF-style server distillation on
                synthetic windows drawn from per-category Gaussians built from client sufficient statistics.
    """
    dc = cfg["detector"]
    D = clients[0][0].shape[1]
    sizes = [len(X) for X, _ in clients]
    counts = np.bincount(np.concatenate([y for _, y in clients]), minlength=n_classes).astype(float)
    cls_w = 1.0 / np.maximum(counts, 1)
    gen = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    info: dict = {}
    Xs = [torch.as_tensor(X, dtype=torch.float32, device=device) for X, _ in clients]
    Ws = [torch.as_tensor(cls_w[y], dtype=torch.float32, device=device) for _, y in clients]

    if kind == "direct":
        Ys = [torch.as_tensor(y, dtype=torch.long, device=device) for _, y in clients]
        ce = nn.CrossEntropyLoss()
        best = None
        for lr in dc["lr_grid"]:
            torch.manual_seed(seed)
            net = MLP([D] + dc["hidden"] + [n_classes]).to(device)
            upd = lambda m, k, r, lr=lr: _local_sgd(m.train(), Xs[k], Ys[k], ce, Ws[k], dc["local_epochs"],
                                                    dc["batch_size"], lr, gen, dc["weight_decay"])
            fedavg(net, len(clients), sizes, upd, dc["rounds"])
            det = Detector(net, device, n_classes)
            score = balanced_accuracy_score(yval, det.proba(Xval).argmax(1)) if Xval is not None and len(Xval) else 0.0
            info.setdefault("lr_scores", {})[str(lr)] = score
            if best is None or score > best[0]:
                best = (score, det, lr)
        info["lr"] = best[2]
        return best[1], info

    # ---- distilled (and gbdt: the teacher itself is the deployed detector)
    allX = np.vstack([X for X, _ in clients]); ally = np.concatenate([y for _, y in clients])
    teacher = HistGradientBoostingClassifier(max_iter=dc["teacher_max_iter"], class_weight="balanced",
                                             random_state=seed % (2**31 - 1))
    teacher.fit(allX, ally)
    if kind == "gbdt":
        info["n_iter"] = int(teacher.n_iter_)
        if Xval is not None and len(Xval):
            info["teacher_bal_acc_val"] = float(balanced_accuracy_score(yval, teacher.predict(Xval)))
        return GBDTDetector(teacher, device, n_classes), info

    def teacher_targets(X):
        P = np.zeros((len(X), n_classes))
        P[:, teacher.classes_] = teacher.predict_proba(X)
        L = np.log(np.clip(P, np.exp(dc["logprob_clip"]), 1.0))
        return L - L.mean(1, keepdims=True)

    Ys = [torch.as_tensor(teacher_targets(X), dtype=torch.float32, device=device) for X, _ in clients]
    mse = nn.MSELoss()
    # FedDF server set: per-category Gaussians from client sufficient statistics
    rng = np.random.default_rng(seed)
    synth = []
    for c in range(n_classes):
        Xc = [X[y == c] for X, y in clients if (y == c).any()]
        n_c = sum(len(x) for x in Xc)
        if n_c < 2:
            continue
        mu = sum(x.sum(0) for x in Xc) / n_c
        cov = sum(x.T @ x for x in Xc) / n_c - np.outer(mu, mu) + dc["feddf_cov_reg"] * np.eye(D)
        synth.append(rng.multivariate_normal(mu, cov, size=dc["feddf_samples_per_category"], method="cholesky"))
    S = np.vstack(synth)
    S_t = torch.as_tensor(S, dtype=torch.float32, device=device)
    S_y = torch.as_tensor(teacher_targets(S), dtype=torch.float32, device=device)
    lr = dc["lr_grid"][0]

    def server_hook(net, r):
        _local_sgd(net.train(), S_t, S_y, mse, None, dc["feddf_passes"], dc["batch_size"], lr, gen)

    net = MLP([D] + dc["hidden"] + [n_classes]).to(device)
    upd = lambda m, k, r: _local_sgd(m.train(), Xs[k], Ys[k], mse, Ws[k], dc["local_epochs"],
                                     dc["batch_size"], lr, gen, dc["weight_decay"])
    fedavg(net, len(clients), sizes, upd, dc["rounds"], server_hook)
    info["lr"] = lr
    if Xval is not None and len(Xval):
        info["teacher_bal_acc_val"] = float(balanced_accuracy_score(yval, teacher.predict(Xval)))
    return Detector(net, device, n_classes), info
