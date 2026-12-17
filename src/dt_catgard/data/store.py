"""Tick-level data set: the sequence of twin states G_t with labels.

One record per tick (Δ = 100 ms), as the collector forms it (section 2.6):
node_x (T, N, 16), edge_x (T, E, 9), masks of the same shape, freshness (T,),
label (T,), run id and tick within the run. Windows W_t are views over this
array (see windows.py). Values are raw (twin output); normalisation is fitted
later on the training part only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..schema import CLASSES, EDGE_FEATURE_NAMES, NODE_FEATURE_NAMES, SCHEMA_VERSION, VARIANTS


@dataclass
class TickDataset:
    node_x: np.ndarray        # (T, N, 16) float32
    node_mask: np.ndarray     # (T, N, 16) bool
    edge_x: np.ndarray        # (T, E, 9) float32
    edge_mask: np.ndarray     # (T, E, 9) bool
    freshness: np.ndarray     # (T,) float32
    labels: np.ndarray        # (T,) int64, index into schema.CLASSES
    run_id: np.ndarray        # (T,) int32
    tick: np.ndarray          # (T,) int32, tick within the run
    edge_index: np.ndarray    # (2, E) int64
    meta: Dict[str, Any] = field(default_factory=dict)
    # attack kind of each tick (index into VARIANTS, 0 = no attack), when the scenario logs name it
    # (attack set v2 and DDoS / policy violation of v1); None for data sets without it
    variant: Optional[np.ndarray] = None

    @property
    def n_ticks(self) -> int:
        return int(self.labels.shape[0])

    @property
    def n_nodes(self) -> int:
        return int(self.node_x.shape[1])

    @property
    def n_edges(self) -> int:
        return int(self.edge_x.shape[1])

    def class_counts(self) -> Dict[str, int]:
        counts = np.bincount(self.labels, minlength=len(CLASSES))
        return {c: int(n) for c, n in zip(CLASSES, counts)}

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for arr in (self.node_x, self.edge_x, self.labels, self.run_id, self.tick):
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()

    # ------------------------------------------------------------------ io
    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        extra = {} if self.variant is None else {"variant": self.variant}
        np.savez_compressed(
            p / "ticks.npz", node_x=self.node_x, node_mask=self.node_mask, edge_x=self.edge_x,
            edge_mask=self.edge_mask, freshness=self.freshness, labels=self.labels, run_id=self.run_id,
            tick=self.tick, edge_index=self.edge_index, **extra)
        meta = dict(self.meta)
        meta.update(schema_version=SCHEMA_VERSION, node_features=list(NODE_FEATURE_NAMES),
                    edge_features=list(EDGE_FEATURE_NAMES), classes=list(CLASSES),
                    n_ticks=self.n_ticks, class_counts=self.class_counts(), fingerprint=self.fingerprint())
        if self.variant is not None:
            names = VARIANTS
            meta.update(variants=list(names), variant_counts={names[k]: int(n) for k, n in
                                                              enumerate(np.bincount(self.variant, minlength=len(names)))
                                                              if n})
        (p / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=_json_default))

    @classmethod
    def load(cls, path: str) -> "TickDataset":
        p = Path(path)
        z = np.load(p / "ticks.npz")
        meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else {}
        if meta.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
            raise ValueError(f"data set schema {meta.get('schema_version')} != {SCHEMA_VERSION}")
        return cls(node_x=z["node_x"], node_mask=z["node_mask"], edge_x=z["edge_x"], edge_mask=z["edge_mask"],
                   freshness=z["freshness"], labels=z["labels"], run_id=z["run_id"], tick=z["tick"],
                   edge_index=z["edge_index"], meta=meta,
                   variant=z["variant"] if "variant" in z.files else None)

    @classmethod
    def from_records(cls, records, labels: np.ndarray, run_id: int, edge_index: np.ndarray,
                     start: int = 0, meta: Optional[dict] = None, variant: Optional[np.ndarray] = None) -> "TickDataset":
        recs = records[start:]
        return cls(
            node_x=np.stack([r.node_x for r in recs]).astype(np.float32),
            node_mask=np.stack([r.node_mask for r in recs]).astype(bool),
            edge_x=np.stack([r.edge_x for r in recs]).astype(np.float32),
            edge_mask=np.stack([r.edge_mask for r in recs]).astype(bool),
            freshness=np.array([r.freshness for r in recs], dtype=np.float32),
            labels=np.asarray(labels[start:], dtype=np.int64),
            run_id=np.full(len(recs), run_id, dtype=np.int32),
            tick=np.array([r.tick for r in recs], dtype=np.int32),
            edge_index=edge_index,
            meta=dict(meta or {}),
            variant=None if variant is None else np.asarray(variant[start:], dtype=np.int16),
        )

    @classmethod
    def concat(cls, parts) -> "TickDataset":
        parts = list(parts)
        meta = dict(parts[0].meta)
        meta["runs"] = [p.meta for p in parts]
        return cls(
            node_x=np.concatenate([p.node_x for p in parts]),
            node_mask=np.concatenate([p.node_mask for p in parts]),
            edge_x=np.concatenate([p.edge_x for p in parts]),
            edge_mask=np.concatenate([p.edge_mask for p in parts]),
            freshness=np.concatenate([p.freshness for p in parts]),
            labels=np.concatenate([p.labels for p in parts]),
            run_id=np.concatenate([p.run_id for p in parts]),
            tick=np.concatenate([p.tick for p in parts]),
            edge_index=parts[0].edge_index,
            meta=meta,
            variant=(np.concatenate([p.variant if p.variant is not None else np.zeros(p.n_ticks, dtype=np.int16)
                                     for p in parts]) if any(p.variant is not None for p in parts) else None),
        )


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
