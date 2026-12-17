"""Are the differences between models larger than the uncertainty of the test part and of training?

Reviewer question 10.4: the table differences (e.g. full model against the model without the twin) need
an interval and a test. A difference between two models has two sources of chance: the training (seed)
and the test part, which is one recording of a few dozen attack episodes whose windows overlap (19 of
20 ticks). Here both are resampled together (hierarchical bootstrap):

  * blocks: consecutive test windows of one run with the same label -- an attack episode, or a normal
    stretch between two episodes. The block, not the window, is the unit of resampling. Blocks are drawn
    with replacement within each class, so that the class composition of the test part is kept;
  * seeds: drawn with replacement among the seeds the compared models share; the value of a model in a
    replicate is the mean over the drawn seeds of its metric on the resampled windows.

A comparison A − B is paired: the same blocks and the same seed numbers in every replicate. The 95 %
interval is the 2.5 and 97.5 percentile of the replicate differences; the p-value is twice the smaller
share of replicate differences on either side of 0 (at least 1 / replicates). Holm's step-down
correction is applied within each family of comparisons and metric. With six or more shared seeds the
exact Wilcoxon signed-rank test over the per-seed differences on the whole test part is added (it sees
only the seeds, not the test part).

Metrics (from the saved predictions.csv of every seed): macro-F1 of the argmax decision over the five
classes (as metrics.json), FPR (normal windows called an attack), detection (attack windows called an
attack; for DT-CATGARD also when the forecasting branch is above ε, the `anomaly` column) and ECE of the
calibrated probabilities (15 bins).

    dtcg significance --config configs/stand_offline.yaml --set data.dataset=stand_v2_fig3_1

writes results/<data set>/significance.md and significance.json.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import Config
from ..schema import N_CLASSES, NORMAL
from ..utils.repro import write_json

METRICS = ("macro_f1", "fpr", "detection", "ece")
METRIC_NAMES = {"macro_f1": "Macro-F1", "fpr": "FPR", "detection": "обнаружение атак", "ece": "ECE"}
ECE_BINS = 15


# ------------------------------------------------------------------ loading
def load_predictions(root: Path, model: str) -> Dict[int, pd.DataFrame]:
    """seed -> predictions.csv of runs/<data set>/<model>/seed_XX, sorted by window id."""
    out = {}
    for p in sorted((root / model).glob("seed_*/predictions.csv")):
        try:
            seed = int(p.parent.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        out[seed] = pd.read_csv(p).sort_values("id", kind="stable").reset_index(drop=True)
    return out


def blocks_of(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """(block number of every row, label of every block): consecutive ids of one run with one label."""
    ids, run, y = df["id"].to_numpy(), df["run"].to_numpy(), df["y_true"].to_numpy()
    new = np.ones(len(df), dtype=bool)
    new[1:] = (np.diff(ids) != 1) | (run[1:] != run[:-1]) | (y[1:] != y[:-1])
    b = np.cumsum(new) - 1
    return b, y[new]


# ------------------------------------------------------------ per-block counts
def block_stats(df: pd.DataFrame, block: np.ndarray, n_blocks: int) -> Dict[str, np.ndarray]:
    """Additive counts per block, so that any resampling of blocks is a weighted sum:
    conf (n_blocks, 25) confusion counts y_true * 5 + y_pred; det (n_blocks, 2) detected attack windows
    and attack windows; ece (n_blocks, bins, 3) windows, sum of confidence, sum of correct per bin."""
    y = df["y_true"].to_numpy().astype(int)
    pred = df["y_pred"].to_numpy().astype(int)
    conf = np.zeros((n_blocks, N_CLASSES * N_CLASSES))
    np.add.at(conf, (block, y * N_CLASSES + pred), 1.0)
    attack = y != NORMAL
    called = pred != NORMAL
    if "anomaly" in df:
        called = called | df["anomaly"].to_numpy().astype(bool)
    det = np.zeros((n_blocks, 2))
    np.add.at(det, (block, 0), (attack & called).astype(float))
    np.add.at(det, (block, 1), attack.astype(float))
    pcols = [f"p_{k}" for k in range(N_CLASSES)]
    ece = np.zeros((n_blocks, ECE_BINS, 3))
    if all(c in df for c in pcols):
        p = df[pcols].to_numpy()
        c = p.max(axis=1)
        correct = (p.argmax(axis=1) == y).astype(float)
        b = np.clip(np.ceil(c * ECE_BINS).astype(int) - 1, 0, ECE_BINS - 1)
        np.add.at(ece, (block, b, 0), 1.0)
        np.add.at(ece, (block, b, 1), c)
        np.add.at(ece, (block, b, 2), correct)
    else:
        ece[:] = np.nan
    return dict(conf=conf, det=det, ece=ece)


def metrics_from(st: Dict[str, np.ndarray], w: np.ndarray) -> Dict[str, np.ndarray]:
    """Metrics of block weights w (R, n_blocks) -> (R,) per metric."""
    cm = (w @ st["conf"]).reshape(-1, N_CLASSES, N_CLASSES)
    tp = np.einsum("rkk->rk", cm)
    fp = cm.sum(axis=1) - tp
    fn = cm.sum(axis=2) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    normal = cm[:, NORMAL, :].sum(axis=1)
    fpr = np.where(normal > 0, (normal - cm[:, NORMAL, NORMAL]) / np.maximum(normal, 1e-12), np.nan)
    d = w @ st["det"]
    detection = np.where(d[:, 1] > 0, d[:, 0] / np.maximum(d[:, 1], 1e-12), np.nan)
    e = np.tensordot(w, st["ece"], axes=(1, 0))            # (R, bins, 3)
    n = e[:, :, 0].sum(axis=1)
    ece = np.abs(e[:, :, 1] - e[:, :, 2]).sum(axis=1) / np.maximum(n, 1e-12)
    return dict(macro_f1=f1.mean(axis=1), fpr=fpr, detection=detection, ece=ece)


def stratified_weights(block_label: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_blocks) multiplicities: blocks drawn with replacement within each label."""
    w = np.zeros((n_boot, len(block_label)))
    for c in np.unique(block_label):
        idx = np.flatnonzero(block_label == c)
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=n_boot)
    return w


# ------------------------------------------------------------------ tests
def holm(p: Sequence[float]) -> List[float]:
    """Holm's step-down adjusted p-values (same order as p)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def wilcoxon_exact(d: Sequence[float]) -> Optional[float]:
    d = np.asarray([x for x in d if np.isfinite(x)], dtype=float)
    if len(d) < 6 or np.allclose(d, 0):
        return None
    from scipy.stats import wilcoxon
    try:
        return float(wilcoxon(d, alternative="two-sided", method="exact").pvalue)
    except (ValueError, TypeError):
        return float(wilcoxon(d, alternative="two-sided").pvalue)


class Comparator:
    """Replicates of every model's metrics on one shared set of block and seed draws."""

    def __init__(self, models: Dict[str, Dict[int, pd.DataFrame]], n_boot: int = 2000, seed: int = 0):
        self.models = {m: s for m, s in models.items() if s}
        if not self.models:
            raise ValueError("no predictions")
        ref = next(iter(next(iter(self.models.values())).values()))
        self.ids = ref["id"].to_numpy()
        for m, seeds in self.models.items():
            for s, df in seeds.items():
                if len(df) != len(self.ids) or not np.array_equal(df["id"].to_numpy(), self.ids):
                    raise ValueError(f"{m} seed {s}: other test windows than {next(iter(self.models))} "
                                     "(another split or data set)")
        self.block, self.block_label = blocks_of(ref)
        self.n_blocks = len(self.block_label)
        self.n_boot = n_boot
        rng = np.random.default_rng(seed)
        self.w = stratified_weights(self.block_label, n_boot, rng)
        self.full = np.ones((1, self.n_blocks))
        self.rng = rng
        self.rep: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
        self.point: Dict[str, Dict[int, Dict[str, float]]] = {}
        for m, seeds in self.models.items():
            self.rep[m], self.point[m] = {}, {}
            for s, df in seeds.items():
                st = block_stats(df, self.block, self.n_blocks)
                self.rep[m][s] = metrics_from(st, self.w)
                self.point[m][s] = {k: float(v[0]) for k, v in metrics_from(st, self.full).items()}
        self._seed_draws: Dict[Tuple[int, ...], np.ndarray] = {}

    def seed_draws(self, seeds: Tuple[int, ...]) -> np.ndarray:
        """(n_boot, len(seeds)) positions into seeds, drawn with replacement (one draw per seed set)."""
        if seeds not in self._seed_draws:
            self._seed_draws[seeds] = self.rng.integers(0, len(seeds), size=(self.n_boot, len(seeds)))
        return self._seed_draws[seeds]

    def value(self, model: str, metric: str, seeds: Tuple[int, ...]) -> Tuple[float, np.ndarray]:
        """(point estimate: mean over seeds on the whole test part, replicates (n_boot,))."""
        pts = [self.point[model][s][metric] for s in seeds]
        mat = np.stack([self.rep[model][s][metric] for s in seeds])          # (n_seeds, n_boot)
        draw = self.seed_draws(seeds)
        reps = mat[draw.T, np.arange(self.n_boot)[None, :]].mean(axis=0)
        return float(np.nanmean(pts)), reps

    def summary(self, model: str, metric: str) -> Dict:
        seeds = tuple(sorted(self.models[model]))
        pt, reps = self.value(model, metric, seeds)
        return dict(model=model, metric=metric, seeds=len(seeds), value=pt,
                    lo=float(np.nanpercentile(reps, 2.5)), hi=float(np.nanpercentile(reps, 97.5)))

    def compare(self, a: str, b: str, metric: str) -> Optional[Dict]:
        seeds = tuple(sorted(set(self.models.get(a, {})) & set(self.models.get(b, {}))))
        if not seeds:
            return None
        pa, ra = self.value(a, metric, seeds)
        pb, rb = self.value(b, metric, seeds)
        d = ra - rb
        d = d[np.isfinite(d)]
        if not len(d):
            return None
        p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
        per_seed = [self.point[a][s][metric] - self.point[b][s][metric] for s in seeds]
        return dict(a=a, b=b, metric=metric, seeds=len(seeds), a_value=pa, b_value=pb, diff=pa - pb,
                    lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                    p=float(min(1.0, max(p, 1.0 / len(d)))), per_seed=per_seed,
                    same_sign_seeds=int(max(sum(x > 0 for x in per_seed), sum(x < 0 for x in per_seed))),
                    wilcoxon_p=wilcoxon_exact(per_seed))


# ------------------------------------------------------------------ report
def _families() -> List[Tuple[str, str, List[Tuple[str, str]]]]:
    from .report import ABLATION, MAIN_MODELS, REMOVAL, TWIN_MODELS
    base = [("dtcatgard", m) for m in MAIN_MODELS if m != "dtcatgard"]
    rem = [("dtcatgard", m) for m, _ in REMOVAL if m != "dtcatgard"]
    ladder = [(ABLATION[i + 1][0], ABLATION[i][0]) for i in range(len(ABLATION) - 1)]
    twin = [("dtcatgard", m) for m in TWIN_MODELS]
    gain = [(m, m[: -len("_twin")]) for m in TWIN_MODELS]
    return [("baselines", "DT-CATGARD против базовых моделей", base),
            ("twin_inputs", "DT-CATGARD против базовых моделей на входах DT-CATGARD", twin),
            ("twin_gain", "Базовая модель на входах DT-CATGARD против той же модели на признаках трафика", gain),
            ("removal", "Абляция исключением компонента: полная модель против варианта без компонента", rem),
            ("ladder", "Пошаговая абляция: следующая ступень против предыдущей", ladder)]


def run_significance(cfg: Config, log: Callable[[str], None] = print, n_boot: int = 2000,
                     metrics: Sequence[str] = METRICS) -> Dict:
    from ..models.baselines import BASELINE_DISPLAY
    from .report import ABLATION, REMOVAL
    root = Path(cfg.paths.runs_dir) / cfg.data.dataset
    res = Path(cfg.paths.results_dir) / cfg.data.dataset
    res.mkdir(parents=True, exist_ok=True)
    fams = _families()
    names = sorted({m for _, _, pairs in fams for p in pairs for m in p})
    loaded = {m: load_predictions(root, m) for m in names}
    loaded = {m: v for m, v in loaded.items() if v}
    if "dtcatgard" not in loaded:
        raise SystemExit(f"no predictions of dtcatgard under {root}")
    comp = Comparator(loaded, n_boot=n_boot, seed=0)
    label = dict(BASELINE_DISPLAY)
    label.update({m: lab for m, lab in ABLATION})
    label.update({m: lab for m, lab in REMOVAL})
    label["dtcatgard"] = "DT-CATGARD"
    n_lab = np.bincount(comp.block_label, minlength=N_CLASSES)
    out: Dict = dict(dataset=cfg.data.dataset, n_boot=n_boot, test_windows=int(len(comp.ids)),
                     blocks=int(comp.n_blocks), blocks_by_class=n_lab.tolist(), models={}, families={})
    L = [f"# Значимость различий: {cfg.data.dataset}", "",
         f"Тестовая часть: {len(comp.ids)} окон в {comp.n_blocks} блоках (блок — эпизод атаки или участок нормы между "
         f"эпизодами; по классам {', '.join(str(int(x)) for x in n_lab)}). Иерархический бутстреп, {n_boot} повторов: "
         "блоки с возвращением внутри каждого класса и seed с возвращением; сравнение парное (те же блоки и те же "
         "номера seed). Интервал — 95 % (2,5 и 97,5 перцентили); p — двусторонний бутстреп; p_Holm — с поправкой "
         "Холма внутри семейства сравнений и показателя. Значения в процентах.", "",
         "## Модели", "", "| Модель | seed | " + " | ".join(METRIC_NAMES[m] for m in metrics) + " |",
         "|---|---|" + "---|" * len(metrics)]
    for m in loaded:
        row = {k: comp.summary(m, k) for k in metrics}
        out["models"][m] = row
        L.append("| %s | %d | %s |" % (label.get(m, m), len(loaded[m]), " | ".join(
            "%.2f [%.2f; %.2f]" % (100 * r["value"], 100 * r["lo"], 100 * r["hi"]) if np.isfinite(r["value"]) else "—"
            for r in row.values())))
    L.append("")
    for fam, title, pairs in fams:
        pairs = [(a, b) for a, b in pairs if a in loaded and b in loaded]
        if not pairs:
            continue
        L += [f"## {title}", "", "| Сравнение | показатель | seed | A | B | A − B [95 %] | p | p_Holm | seed с тем же знаком "
              "| Уилкоксон по seed |", "|---|---|---|---|---|---|---|---|---|---|"]
        out["families"][fam] = []
        for metric in metrics:
            rows = [r for r in (comp.compare(a, b, metric) for a, b in pairs) if r]
            if not rows:
                continue
            for r, ph in zip(rows, holm([r["p"] for r in rows])):
                r["p_holm"] = ph
                out["families"][fam].append(r)
                L.append("| %s − %s | %s | %d | %.2f | %.2f | %+.2f [%+.2f; %+.2f] | %.4f | %.4f | %d из %d | %s |" % (
                    label.get(r["a"], r["a"]), label.get(r["b"], r["b"]), METRIC_NAMES[metric], r["seeds"],
                    100 * r["a_value"], 100 * r["b_value"], 100 * r["diff"], 100 * r["lo"], 100 * r["hi"], r["p"],
                    ph, r["same_sign_seeds"], r["seeds"],
                    "—" if r["wilcoxon_p"] is None else "%.4f" % r["wilcoxon_p"]))
        L.append("")
    n_seeds = max(len(s) for s in loaded.values())
    p_min = ("%.4f" % (2.0 / 2 ** n_seeds)).replace(".", ",")
    if n_seeds < 6:
        wil = (f"При {n_seeds} seed точный критерий Уилкоксона по seed не применяется (наименьшее возможное "
               f"двустороннее p = 2/2^{n_seeds} = {p_min}); ")
    else:
        wil = (f"Уилкоксон — точный двусторонний критерий по разностям средних по seed ({n_seeds} seed, наименьшее "
               f"возможное p = {p_min}); ")
    L += [wil + "неопределённость обучения входит в бутстреп через выбор seed, неопределённость теста — через "
          "выбор блоков.", ""]
    text = "\n".join(L)
    (res / "significance.md").write_text(text, encoding="utf-8")
    write_json(str(res / "significance.json"), out)
    log(f"saved {res / 'significance.md'}")
    return out
