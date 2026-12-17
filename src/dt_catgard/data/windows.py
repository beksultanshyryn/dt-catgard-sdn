"""Windows W_t, time-ordered split, normalisation, SMOTE and batches.

Window W_t = {G_(t−T+1), ..., G_t} (2.1) with T = 20; the forecast target is
G_(t+τ), τ = 3. A window never crosses a run boundary.

Split (table 2.3): 70/10/20 by time. Everything that is fitted (scaling,
SMOTE) is fitted on the training part only; the temperature and ε on the
validation part; the test part is used once. ASSUMPTION (purge): a window
belongs to a part only if all its ticks and its target tick lie in that part,
so no window near a boundary sees ticks of the neighbouring part.

Window label: label of its last tick t (ASSUMPTION; the text does not say).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np
import torch

from ..schema import EDGE_HEAVY_TAILED, N_CLASSES, NODE_HEAVY_TAILED, NORMAL
from .store import TickDataset


# ---------------------------------------------------------------- split
@dataclass
class Split:
    train: np.ndarray   # window end indices (global tick index)
    val: np.ndarray
    test: np.ndarray
    window: int
    horizon: int

    def digest(self) -> str:
        h = hashlib.sha256()
        for a in (self.train, self.val, self.test):
            h.update(np.asarray(a, dtype=np.int64).tobytes())
        h.update(f"{self.window},{self.horizon}".encode())
        return h.hexdigest()

    def save(self, path: str) -> None:
        """Written atomically (parallel trainings of one data set write the same file)."""
        import os
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = "%s.tmp%d.npz" % (path, os.getpid())
        np.savez(tmp, train=self.train, val=self.val, test=self.test, window=self.window, horizon=self.horizon)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "Split":
        z = np.load(path)
        return cls(z["train"], z["val"], z["test"], int(z["window"]), int(z["horizon"]))

    def part_ticks(self, part: str) -> np.ndarray:
        """All ticks touched by the windows (and targets) of a part."""
        ends = getattr(self, part)
        offs = np.arange(-self.window + 1, self.horizon + 1)
        return np.unique((ends[:, None] + offs[None, :]).ravel())


def time_split(ds: TickDataset, window: int, horizon: int, fractions=(0.7, 0.1, 0.2),
               purge: bool = True) -> Split:
    n = ds.n_ticks
    run = ds.run_id
    idx = np.arange(n)
    # same run for every tick of [t-T+1, t+τ]
    lo, hi = idx - window + 1, idx + horizon
    ok = (lo >= 0) & (hi < n)
    lo_c, hi_c = np.clip(lo, 0, n - 1), np.clip(hi, 0, n - 1)
    ok &= (run[lo_c] == run) & (run[hi_c] == run)
    b1 = int(round(fractions[0] * n))
    b2 = int(round((fractions[0] + fractions[1]) * n))
    part = np.where(idx < b1, 0, np.where(idx < b2, 1, 2))
    if purge:
        same = (part[lo_c] == part) & (part[hi_c] == part)
        ok &= same
    ends = [idx[ok & (part == k)] for k in range(3)]
    return Split(ends[0], ends[1], ends[2], window, horizon)


def run_split(ds: TickDataset, window: int, horizon: int, test_run, val_fraction: float = 0.125,
              purge: bool = True) -> Split:
    """Split by runs: the windows of run number `test_run` (0-based in the order of the runs in the
    data set; or a list of such numbers) are the test part (leave-one-run-out, or a hold-out of
    several runs); of the other runs, in time order, the last `val_fraction` of the ticks is
    validation and the rest training. As in time_split, a window and its target lie inside one run
    and (purge) inside one part."""
    n = ds.n_ticks
    run = ds.run_id
    runs = list(dict.fromkeys(run.tolist()))          # run ids in order of appearance
    wanted = [int(test_run)] if np.isscalar(test_run) else [int(k) for k in test_run]
    if not wanted:
        raise ValueError("no test run")
    for k in wanted:
        if not 0 <= k < len(runs):
            raise ValueError(f"test_run {k} outside 0..{len(runs) - 1}")
    if len(set(wanted)) >= len(runs):
        raise ValueError("every run is a test run: nothing left to train on")
    idx = np.arange(n)
    lo, hi = idx - window + 1, idx + horizon
    ok = (lo >= 0) & (hi < n)
    lo_c, hi_c = np.clip(lo, 0, n - 1), np.clip(hi, 0, n - 1)
    ok &= (run[lo_c] == run) & (run[hi_c] == run)
    is_test = np.isin(run, [runs[k] for k in wanted])
    rank = np.cumsum(~is_test) - 1                     # position among the ticks of the other runs
    n_rest = int((~is_test).sum())
    cut = int(round((1.0 - val_fraction) * n_rest))
    part = np.where(is_test, 2, np.where(rank < cut, 0, 1))
    if purge:
        ok &= (part[lo_c] == part) & (part[hi_c] == part)
    ends = [idx[ok & (part == k)] for k in range(3)]
    return Split(ends[0], ends[1], ends[2], window, horizon)


def class_indices(names) -> list:
    """Class indices of a list of class names or of a comma-separated string (schema.CLASSES)."""
    from ..schema import CLASSES
    if names is None:
        return []
    if isinstance(names, str):
        names = [n for n in names.replace(";", ",").split(",")]
    out = []
    for n in names:
        n = str(n).strip()
        if not n:
            continue
        if n not in CLASSES:
            raise ValueError(f"unknown class {n!r}; classes: {', '.join(CLASSES)}")
        if CLASSES.index(n) == NORMAL:
            raise ValueError("the normal class cannot be left out")
        out.append(CLASSES.index(n))
    return sorted(set(out))


def variant_indices(names) -> list:
    """Indices into schema.VARIANTS of a list of "Class:kind" names or of a comma-separated string."""
    from ..schema import VARIANTS
    if names is None:
        return []
    if isinstance(names, str):
        names = names.replace(";", ",").split(",")
    out = []
    for n in names:
        n = str(n).strip()
        if not n:
            continue
        if n not in VARIANTS or n == VARIANTS[0]:
            raise ValueError(f"unknown attack kind {n!r}; kinds: {', '.join(VARIANTS[1:])}")
        out.append(VARIANTS.index(n))
    return sorted(set(out))


def exclude_variants(split: Split, ds: TickDataset, variants) -> tuple:
    """exclude_classes for attack kinds: windows touching a tick of one of the kinds are dropped from
    training and validation."""
    if ds.variant is None:
        raise ValueError("the data set has no attack kinds per tick (built before 15.10.2026?); rebuild it")
    return _exclude(split, np.isin(ds.variant, np.asarray(list(variants), dtype=np.int16)))


def valid_ends(ds: TickDataset, window: int, horizon: int) -> np.ndarray:
    """Every window end whose window and forecast target lie inside one run (any part, no purge)."""
    n = ds.n_ticks
    run = ds.run_id
    idx = np.arange(n)
    lo, hi = idx - window + 1, idx + horizon
    ok = (lo >= 0) & (hi < n)
    lo_c, hi_c = np.clip(lo, 0, n - 1), np.clip(hi, 0, n - 1)
    ok &= (run[lo_c] == run) & (run[hi_c] == run)
    return idx[ok]


def random_split(ds: TickDataset, window: int, horizon: int, fractions=(0.7, 0.1, 0.2), seed: int = 0) -> Split:
    """Control split (data.split.mode = "random"), not the protocol of the method: every valid window end
    (valid_ends) shuffled with `seed` and cut by `fractions`, with no gap between the parts. Neighbouring
    windows share T - 1 ticks, so almost every test window has near copies in the training part -- the
    leakage of evaluations that shuffle records; comparing with time_split shows how much of a score
    comes from the split. Each part is returned in time order."""
    ends = valid_ends(ds, window, horizon)
    perm = np.random.default_rng(seed).permutation(len(ends))
    b1 = int(round(fractions[0] * len(ends)))
    b2 = int(round((fractions[0] + fractions[1]) * len(ends)))
    return Split(np.sort(ends[perm[:b1]]), np.sort(ends[perm[b1:b2]]), np.sort(ends[perm[b2:]]), window, horizon)


def heldout_ends(ds: TickDataset, window: int, horizon: int, classes=(), variants=()) -> np.ndarray:
    """Windows of the left-out classes or kinds anywhere in the data set: every valid window whose last
    tick (its label) is of such a class or kind, in the training and validation periods as well as in the
    test part. exclude_classes / exclude_variants drop every training and validation window that touches
    such a tick, so the model has seen none of these windows; evaluating on all of them gives every
    episode of the series instead of the few of the test part."""
    ends = valid_ends(ds, window, horizon)
    sel = np.zeros(len(ends), dtype=bool)
    if classes:
        sel |= np.isin(ds.labels[ends], np.asarray(list(classes), dtype=np.int64))
    if variants and ds.variant is not None:
        sel |= np.isin(ds.variant[ends], np.asarray(list(variants), dtype=np.int16))
    return ends[sel]


def episode_segments(ends: np.ndarray, run_id: np.ndarray) -> np.ndarray:
    """Segment number of every window end: consecutive ends (t, t + 1) of one run form a segment, so the
    windows of one attack episode get one number. ends must be sorted."""
    ends = np.asarray(ends)
    if len(ends) == 0:
        return np.zeros(0, dtype=np.int64)
    new = np.ones(len(ends), dtype=bool)
    new[1:] = (np.diff(ends) != 1) | (run_id[ends[1:]] != run_id[ends[:-1]])
    return np.cumsum(new) - 1


def exclude_classes(split: Split, ds: TickDataset, classes) -> tuple:
    """(split, dropped) with every training and validation window removed whose ticks
    [t - T + 1, t + τ] (input and forecast target) contain a tick of one of the class indices
    `classes`; the test part is unchanged. dropped = {"train": n, "val": n}."""
    return _exclude(split, np.isin(ds.labels, np.asarray(list(classes), dtype=np.int64)))


def _exclude(split: Split, bad: np.ndarray) -> tuple:
    cs = np.concatenate([[0], np.cumsum(bad)])
    dropped = {}
    parts = {}
    for part in ("train", "val"):
        ends = np.asarray(getattr(split, part))
        touch = (cs[ends + split.horizon + 1] - cs[ends - split.window + 1]) > 0
        dropped[part] = int(touch.sum())
        parts[part] = ends[~touch]
    return Split(parts["train"], parts["val"], split.test, split.window, split.horizon), dropped


def _natural(name: str):
    m = re.match(r"^(.*?)(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, -1)


def runs_from(ds: TickDataset, first: str) -> list:
    """Indices (data set run order) of the runs whose directory name sorts at or after `first`
    (natural order: r9 < r10). Uses meta run_dirs of a data set built from a series."""
    import os
    dirs = ds.meta.get("run_dirs") or []
    if not dirs:
        raise ValueError("the data set has no run_dirs in its meta (build it from a series of runs)")
    names = [os.path.basename(str(d).rstrip("/")) for d in dirs]
    key = _natural(str(first))
    return [i for i, nm in enumerate(names) if _natural(nm) >= key]


# -------------------------------------------------------------- scaling
@dataclass
class Scaler:
    """z = (f(x) − μ) / σ per feature column, fitted on training ticks where mask = 1.

    f is the identity, or sign(x)·log1p(|x|) for heavy-tailed features when
    signed_log is on (ASSUMPTION, see config). Masked cells are set to 0; a cell whose value
    is not finite (NaN or ±inf with mask = 1) is treated as masked.
    """
    node_mu: np.ndarray
    node_sd: np.ndarray
    edge_mu: np.ndarray
    edge_sd: np.ndarray
    signed_log: bool = True
    clip: Optional[float] = None

    @staticmethod
    def _f(x: np.ndarray, heavy: np.ndarray, on: bool) -> np.ndarray:
        if not on:
            return x
        y = x.copy()
        y[..., heavy] = np.sign(x[..., heavy]) * np.log1p(np.abs(x[..., heavy]))
        return y

    @classmethod
    def fit(cls, ds: TickDataset, ticks: np.ndarray, signed_log: bool = True, clip: Optional[float] = None) -> "Scaler":
        def stats(x, m, heavy):
            x = cls._f(x[ticks].astype(np.float64), heavy, signed_log)
            m = m[ticks] & np.isfinite(x)
            cnt = m.sum(axis=(0, 1))
            s1 = np.where(m, x, 0.0).sum(axis=(0, 1))
            mu = np.where(cnt > 0, s1 / np.maximum(cnt, 1), 0.0)
            s2 = np.where(m, (x - mu) ** 2, 0.0).sum(axis=(0, 1))
            sd = np.sqrt(np.where(cnt > 1, s2 / np.maximum(cnt - 1, 1), 1.0))
            sd = np.where(sd < 1e-8, 1.0, sd)
            return mu.astype(np.float32), sd.astype(np.float32)
        nmu, nsd = stats(ds.node_x, ds.node_mask, NODE_HEAVY_TAILED)
        emu, esd = stats(ds.edge_x, ds.edge_mask, EDGE_HEAVY_TAILED)
        return cls(nmu, nsd, emu, esd, signed_log, clip)

    def transform(self, ds: TickDataset, with_masks: bool = False):
        """Normalised node and edge arrays; with_masks=True also returns the masks actually used
        (the data set's masks without the cells whose value is not finite)."""
        def tr(x, m, mu, sd, heavy):
            with np.errstate(invalid="ignore", over="ignore"):
                z = (self._f(x.astype(np.float32), heavy, self.signed_log) - mu) / sd
            ok = m & np.isfinite(z)
            if self.clip:
                z = np.clip(z, -self.clip, self.clip)
            return np.where(ok, z, 0.0).astype(np.float32), ok
        zn, mn = tr(ds.node_x, ds.node_mask, self.node_mu, self.node_sd, NODE_HEAVY_TAILED)
        ze, me = tr(ds.edge_x, ds.edge_mask, self.edge_mu, self.edge_sd, EDGE_HEAVY_TAILED)
        return (zn, ze, mn, me) if with_masks else (zn, ze)

    def to_dict(self) -> Dict:
        return dict(node_mu=self.node_mu.tolist(), node_sd=self.node_sd.tolist(), edge_mu=self.edge_mu.tolist(),
                    edge_sd=self.edge_sd.tolist(), signed_log=self.signed_log, clip=self.clip)

    @classmethod
    def from_dict(cls, d: Dict) -> "Scaler":
        return cls(np.array(d["node_mu"], np.float32), np.array(d["node_sd"], np.float32),
                   np.array(d["edge_mu"], np.float32), np.array(d["edge_sd"], np.float32),
                   d.get("signed_log", True), d.get("clip"))

    def save(self, path: str) -> None:
        from ..utils.repro import atomic_write_text
        atomic_write_text(path, json.dumps(self.to_dict()))


# ------------------------------------------------------------- tensors
class WindowData:
    """Normalised arrays of the whole data set as torch tensors + window gather.

    The tensors are built on the CPU; to(device) gives a copy whose window tensors live on the
    training GPU, so that gather and gather_smote assemble every batch there."""

    def __init__(self, ds: TickDataset, scaler: Scaler, window: int, horizon: int):
        zn, ze, mn, me = scaler.transform(ds, with_masks=True)
        # cells present in the data set but not finite: counted, then treated as masked
        self.n_nonfinite = int((ds.node_mask & ~mn).sum() + (ds.edge_mask & ~me).sum())
        self.node = torch.from_numpy(np.concatenate([zn, mn.astype(np.float32)], axis=-1))
        self.edge = torch.from_numpy(np.concatenate([ze, me.astype(np.float32)], axis=-1))
        self.node_z = torch.from_numpy(zn)
        self.edge_z = torch.from_numpy(ze)
        self.node_m = torch.from_numpy(mn.astype(np.float32))
        self.edge_m = torch.from_numpy(me.astype(np.float32))
        fresh = ds.freshness.astype(np.float32)
        self.fresh = torch.from_numpy(np.where(np.isfinite(fresh), fresh, 0.0).astype(np.float32))
        self.labels = torch.from_numpy(ds.labels.astype(np.int64))
        self.edge_index = torch.from_numpy(ds.edge_index.astype(np.int64))
        self.window = window
        self.horizon = horizon
        lab = ds.labels
        # windows whose ticks and target are all normal: used for the forecast loss (2.8)
        n = len(lab)
        normal = (lab == NORMAL).astype(np.int64)
        csum = np.concatenate([[0], np.cumsum(normal)])
        idx = np.arange(n)
        lo = np.clip(idx - window + 1, 0, n)
        hi = np.clip(idx + horizon + 1, 0, n)
        self.clean_normal = torch.from_numpy(((csum[hi] - csum[lo]) == (hi - lo)) & (idx - window + 1 >= 0)
                                             & (idx + horizon < n))
        self.device = torch.device("cpu")
        self._labels, self._clean = self.labels, self.clean_normal    # the copies gather reads
        self._cpu = None

    def to(self, device) -> "WindowData":
        """The same windows with their tensors on `device` (e.g. the training GPU): gather and
        gather_smote then build every batch there, instead of the CPU assembling each batch of a
        small model while the GPU waits. Gathering is indexing and SMOTE is elementwise arithmetic
        with every operation rounded on its own, as on the CPU, so the batches are the same bit for
        bit. Only the node and edge arrays are copied (node_z, node_m, edge_z, edge_m are views of
        them); labels, clean_normal and edge_index stay CPU tensors for the callers that turn them
        into numpy arrays. to("cpu") gives the CPU version."""
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device == self.device:
            return self
        src = self.cpu()
        if device.type == "cpu":
            return src
        out = copy.copy(src)
        nf, ef = src.node_z.shape[-1], src.edge_z.shape[-1]
        out.node, out.edge = src.node.to(device), src.edge.to(device)
        out.node_z, out.node_m = out.node[..., :nf], out.node[..., nf:]
        out.edge_z, out.edge_m = out.edge[..., :ef], out.edge[..., ef:]
        out.fresh = src.fresh.to(device)
        out._labels, out._clean = src.labels.to(device), src.clean_normal.to(device)
        out.device, out._cpu = device, src
        return out

    def cpu(self) -> "WindowData":
        """The CPU version: self, or the WindowData this copy was made from."""
        return self if self._cpu is None else self._cpu

    def gather(self, ends: torch.Tensor) -> Dict[str, torch.Tensor]:
        ends = ends.to(self.device)
        offs = torch.arange(-self.window + 1, 1, device=self.device)
        ticks = ends[:, None] + offs[None, :]
        tgt = ends + self.horizon
        return dict(
            node=self.node[ticks], edge=self.edge[ticks], fresh=self.fresh[ticks],
            y=self._labels[ends], ids=ends,
            tgt_node=self.node_z[tgt], tgt_node_mask=self.node_m[tgt],
            tgt_edge=self.edge_z[tgt], tgt_edge_mask=self.edge_m[tgt],
            fc_weight=self._clean[ends].float(),
        )

    def gather_smote(self, i1: torch.Tensor, i2: torch.Tensor, lam: torch.Tensor, y: torch.Tensor) -> Dict[str, torch.Tensor]:
        """SMOTE windows: interpolation of two same-class training windows (classification only)."""
        a, b = self.gather(i1), self.gather(i2)
        lam, y = lam.to(self.device), y.to(self.device)
        l4 = lam[:, None, None, None]
        nf = self.node_z.shape[-1]
        ef = self.edge_z.shape[-1]
        node_m = a["node"][..., nf:] * b["node"][..., nf:]
        edge_m = a["edge"][..., ef:] * b["edge"][..., ef:]
        node = ((1 - l4) * a["node"][..., :nf] + l4 * b["node"][..., :nf]) * node_m
        edge = ((1 - l4) * a["edge"][..., :ef] + l4 * b["edge"][..., :ef]) * edge_m
        fresh = (1 - lam[:, None]) * a["fresh"] + lam[:, None] * b["fresh"]
        out = dict(a)
        out.update(node=torch.cat([node, node_m], -1), edge=torch.cat([edge, edge_m], -1), fresh=fresh, y=y,
                   ids=torch.full_like(a["ids"], -1), fc_weight=torch.zeros(len(i1), device=self.device))
        return out


# ---------------------------------------------------------------- SMOTE
@dataclass
class SmotePlan:
    i1: np.ndarray
    i2: np.ndarray
    lam: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


def smote_plan(data: WindowData, train_ends: np.ndarray, ratio: float, k: int, seed: int) -> SmotePlan:
    """Plan synthetic windows for attack classes on the training part (section 2.6).

    Each attack class is brought to `ratio` × (number of normal windows). The
    k nearest neighbours are searched in a reduced representation (time-mean of
    the normalised node and edge features of the window); interpolation is done
    on the full windows. The plan is computed on the CPU version of `data` in every case (the
    time-mean is a reduction, and its rounding would differ on a GPU), so it does not depend on
    where the batches are built.
    """
    from sklearn.neighbors import NearestNeighbors

    data = data.cpu()
    rng = np.random.default_rng(seed)
    y = data.labels[train_ends].numpy()
    n_norm = int((y == NORMAL).sum())
    i1s, i2s, lams, ys = [], [], [], []
    for c in range(1, N_CLASSES):
        ends_c = train_ends[y == c]
        need = int(ratio * n_norm) - len(ends_c)
        if need <= 0 or len(ends_c) < 2:
            continue
        feats = []
        for chunk in np.array_split(ends_c, max(1, len(ends_c) // 2048)):
            g = data.gather(torch.from_numpy(chunk))
            feats.append(torch.cat([g["node"].mean(1).flatten(1), g["edge"].mean(1).flatten(1)], 1).numpy())
        f = np.concatenate(feats)
        kk = min(k + 1, len(ends_c))
        nn = NearestNeighbors(n_neighbors=kk).fit(f)
        _, nbr = nn.kneighbors(f)
        base = rng.integers(0, len(ends_c), need)
        pick = nbr[base, rng.integers(1, kk, need)] if kk > 1 else base
        i1s.append(ends_c[base])
        i2s.append(ends_c[pick])
        lams.append(rng.random(need).astype(np.float32))
        ys.append(np.full(need, c))
    if not ys:
        e = np.zeros(0, dtype=np.int64)
        return SmotePlan(e, e, np.zeros(0, np.float32), e)
    return SmotePlan(np.concatenate(i1s), np.concatenate(i2s), np.concatenate(lams), np.concatenate(ys))


# -------------------------------------------------------------- batches
def iterate_batches(data: WindowData, ends: np.ndarray, batch_size: int, shuffle: bool = False,
                    seed: int = 0, smote: Optional[SmotePlan] = None) -> Iterator[Dict[str, torch.Tensor]]:
    """Batches of real windows (and, for training, SMOTE windows mixed in)."""
    n_real = len(ends)
    n_syn = len(smote) if smote is not None else 0
    order = np.arange(n_real + n_syn)
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    ends_t = torch.from_numpy(np.asarray(ends, dtype=np.int64))
    for s in range(0, len(order), batch_size):
        sel = order[s:s + batch_size]
        real = sel[sel < n_real]
        syn = sel[sel >= n_real] - n_real
        parts = []
        if len(real):
            parts.append(data.gather(ends_t[torch.from_numpy(real)]))
        if len(syn):
            parts.append(data.gather_smote(torch.from_numpy(smote.i1[syn]), torch.from_numpy(smote.i2[syn]),
                                           torch.from_numpy(smote.lam[syn]), torch.from_numpy(smote.y[syn])))
        if len(parts) == 1:
            yield parts[0]
        else:
            yield {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def class_weights(labels: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """w_k ∝ 1 / n_k, normalised to mean 1 (weights of (2.7) against class imbalance)."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    return (w / w[counts > 0].mean()).astype(np.float32)
