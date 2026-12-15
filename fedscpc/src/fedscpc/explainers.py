"""Amortised Shapley explainers: the federated explainer g (FedLENS), its fine-tuning, and FastSHAP++."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from .models import MLP, Detector, fedavg
from .shapley import GameEvaluator, shapley_kernel_masks


def eff_project(Phi: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {phi: 1'phi = delta} (FastSHAP's additive efficient normalisation)."""
    return Phi + ((delta - Phi.sum(1)) / Phi.shape[1])[:, None]


class Explainer:
    """g([x, f(x)]) -> R^D, trained on scaled Shapley targets."""

    def __init__(self, net: MLP, device, scale: float):
        self.net, self.device, self.scale = net.eval(), device, scale

    @torch.no_grad()
    def raw(self, Xin: np.ndarray) -> np.ndarray:
        out = self.net(torch.as_tensor(Xin, dtype=torch.float32, device=self.device))
        return out.double().cpu().numpy() / self.scale

    def explain(self, Xin: np.ndarray, delta: np.ndarray) -> np.ndarray:
        return eff_project(self.raw(Xin), delta)

    @torch.no_grad()
    def hidden(self, Xin: np.ndarray) -> np.ndarray:
        """Last hidden layer of the explainer (the PACE uncertainty space 'g')."""
        _, h = self.net(torch.as_tensor(Xin, dtype=torch.float32, device=self.device), return_hidden=True)
        return h.double().cpu().numpy()

    def copy(self) -> "Explainer":
        return Explainer(copy.deepcopy(self.net), self.device, self.scale)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())


def explainer_input(det: Detector, X: np.ndarray, P: np.ndarray | None = None) -> np.ndarray:
    return np.hstack([X, det.proba(X) if P is None else P])


def train_explainer(clients: list[tuple[np.ndarray, np.ndarray]], cfg: dict, device, seed: int) -> Explainer:
    """(FedLENS) FedAvg on squared error to scaled 16-permutation Shapley targets."""
    ec = cfg["explainer"]
    din, D = clients[0][0].shape[1], clients[0][1].shape[1]
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    net = MLP([din] + ec["hidden"] + [D]).to(device)
    Xs = [torch.as_tensor(X, dtype=torch.float32, device=device) for X, _ in clients]
    Ts = [torch.as_tensor(T * ec["target_scale"], dtype=torch.float32, device=device) for _, T in clients]
    mse = nn.MSELoss()

    def upd(m, k, r):
        m.train()
        opt = torch.optim.Adam(m.parameters(), lr=ec["lr"])
        n = len(Xs[k])
        for _ in range(ec["local_steps"]):
            bi = torch.randint(0, n, (min(ec["batch_size"], n),), generator=gen, device=device)
            opt.zero_grad(set_to_none=True)
            mse(m(Xs[k][bi]), Ts[k][bi]).backward()
            opt.step()

    fedavg(net, len(clients), [len(X) for X, _ in clients], upd, ec["rounds"])
    return Explainer(net, device, ec["target_scale"])


def fine_tune(g: Explainer, Xin: np.ndarray, T: np.ndarray, weights: np.ndarray, lr: float, steps: int,
              clip: float) -> Explainer:
    """(FedLENS) Full-batch SGD on the weighted squared error, global gradient-norm clipping."""
    h = g.copy()
    h.net.train()
    X = torch.as_tensor(Xin, dtype=torch.float32, device=g.device)
    Y = torch.as_tensor(T * g.scale, dtype=torch.float32, device=g.device)
    w = torch.as_tensor(weights / weights.sum(), dtype=torch.float32, device=g.device)
    opt = torch.optim.SGD(h.net.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = (w * ((h.net(X) - Y) ** 2).mean(1)).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(h.net.parameters(), clip)
        opt.step()
    h.net.eval()
    return h


def fedlens_weights(K: int, M: int, beta: float) -> np.ndarray:
    """(FedLENS) Loss weights: support 1/K each, synthetic beta/M each, all divided by (1 + beta)."""
    w = np.concatenate([np.full(K, 1.0 / K), np.full(M, beta / max(M, 1))])
    return w / (1.0 + beta)


# --------------------------------------------------------------------------- FastSHAP++ (baseline)
def _fastshap_loss(net, Xin_t, X_np, t_np, ev: GameEvaluator, n_coal: int, rng, scale):
    D = X_np.shape[1]
    masks = np.stack([np.vstack([np.zeros(D, bool), np.ones(D, bool), shapley_kernel_masks(D, n_coal, rng)])
                      for _ in range(len(X_np))])
    V = torch.as_tensor(ev.values(X_np, t_np, masks), dtype=torch.float32, device=Xin_t.device)
    Z = torch.as_tensor(masks[:, 2:], dtype=torch.float32, device=Xin_t.device)
    phi = net(Xin_t) / scale
    delta = V[:, 1] - V[:, 0]
    phi = phi + ((delta - phi.sum(1)) / D)[:, None]                    # additive efficient normalisation
    pred = torch.einsum("nkd,nd->nk", Z, phi)
    return ((V[:, 2:] - V[:, :1] - pred) ** 2).mean()


def train_fastshap(clients_X: list[np.ndarray], det: Detector, ev: GameEvaluator, cfg: dict, device,
                   seed: int) -> Explainer:
    """FastSHAP++ (Bonsignori et al., IJCNN 2025), re-implemented, non-private variant: FastSHAP's
    weighted-least-squares objective (Jethani et al., 2022) trained by FedAvg, with the value function
    matched to the reference (same background). Documented as a re-implementation."""
    bc, ec = cfg["baselines"], cfg["explainer"]
    D = clients_X[0].shape[1]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    P = [det.proba(X) for X in clients_X]
    Xin = [torch.as_tensor(np.hstack([X, p]), dtype=torch.float32, device=device) for X, p in zip(clients_X, P)]
    ts = [p.argmax(1) for p in P]
    net = MLP([D + P[0].shape[1]] + ec["hidden"] + [D]).to(device)

    def upd(m, k, r):
        m.train()
        opt = torch.optim.Adam(m.parameters(), lr=bc["fastshap_lr"])
        n = len(clients_X[k])
        for _ in range(bc["fastshap_local_steps"]):
            bi = rng.choice(n, min(32, n), replace=False)
            opt.zero_grad(set_to_none=True)
            _fastshap_loss(m, Xin[k][bi], clients_X[k][bi], ts[k][bi], ev, bc["fastshap_coalitions"], rng,
                           ec["target_scale"]).backward()
            opt.step()

    fedavg(net, len(clients_X), [len(X) for X in clients_X], upd, bc["fastshap_rounds"])
    return Explainer(net, device, ec["target_scale"])


def fine_tune_fastshap(g: Explainer, X: np.ndarray, det: Detector, ev: GameEvaluator, steps: int, lr: float,
                       n_coal: int, seed: int) -> Explainer:
    h = g.copy()
    h.net.train()
    rng = np.random.default_rng(seed)
    P = det.proba(X)
    Xin = torch.as_tensor(np.hstack([X, P]), dtype=torch.float32, device=g.device)
    opt = torch.optim.Adam(h.net.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _fastshap_loss(h.net, Xin, X, P.argmax(1), ev, n_coal, rng, g.scale).backward()
        opt.step()
    h.net.eval()
    return h
