"""Configuration of DT-CATGARD.

Values that are given in the dissertation carry a reference to the section,
table or formula. Values that the text does not give are marked ASSUMPTION and
are listed in ASSUMPTIONS below (and in the README): they are defaults of this
implementation, not results or parameters of the dissertation.
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class PathsCfg:
    data_dir: str = "data"
    runs_dir: str = "runs"
    results_dir: str = "results"


@dataclass
class TelemetryCfg:
    tick_ms: float = 100.0     # Δ = 100 ms (section 2.2, table 2.1; TELEMETRY_MS = 100)
    window: int = 20           # T = 20 ticks = 2 s (WINDOW_SIZE = 20)
    horizon: int = 3           # τ = 3 ticks = 300 ms (PREDICTION_HORIZON = 3)


@dataclass
class TwinCfg:
    alpha: float = 0.6             # ASSUMPTION: α of (2.2) is not given
    kappa_s: float = 0.5           # ASSUMPTION: κ of (2.3) is not given
    max_skew_ms: float = 1.0       # section 2.2: PTP deviation > 1 ms -> quarantine
    max_fill_ticks: int = 2        # section 2.2: last value at most two ticks, then mask
    freshness_min: float = 0.6     # ASSUMPTION: operational limit; with κ = 0.5 s a 300 ms lag gives 0.55 < 0.6 -> automation blocked (table 3.7)
    deadline_ms: float = 50.0      # ASSUMPTION: message of tick t must arrive within 50 ms after the tick ends


@dataclass
class GeneratorCfg:
    topology: str = "fig3_1"
    n_runs: int = 6
    ticks_per_run: int = 12000             # 20 min per run at 100 ms
    warmup_s: float = 30.0                 # ASSUMPTION: warm-up length is not given (section 3.1)
    flows_per_s: List[float] = field(default_factory=lambda: [50.0, 100.0])        # table 2.4, smallest scale
    mean_flow_duration_s: List[float] = field(default_factory=lambda: [5.0, 30.0])  # table 2.4
    normal_gap_s: List[float] = field(default_factory=lambda: [30.0, 90.0])         # ASSUMPTION
    attack_duration_s: List[float] = field(default_factory=lambda: [20.0, 60.0])    # ASSUMPTION
    tcam_capacity: int = 20000             # ASSUMPTION: flow-table limit per switch (OVS flow_limit)
    controller_capacity_msgs: float = 2500.0  # ASSUMPTION: Packet-In the controller can process per s
    idle_timeout_s: float = 10.0           # ASSUMPTION: idle timeout of reactive rules
    measurement_noise: float = 0.05        # ASSUMPTION: multiplicative noise of measurements
    loss_prob: float = 0.005               # ASSUMPTION: telemetry message loss
    skew_prob: float = 0.001               # ASSUMPTION: messages with PTP skew > 1 ms


@dataclass
class SplitCfg:
    train: float = 0.7     # table 2.3: 70/10/20 by time
    val: float = 0.1
    test: float = 0.2
    purge: bool = True     # gap of T-1+τ ticks between parts so that no window or target crosses a boundary
    # leave-one-run-out: index (0-based, in the data set's run order) of the run that is the test
    # part; the other runs give training and validation (validation = the last val / (train + val)
    # of them by time). None = the split by time above.
    test_run: Optional[int] = None
    # hold-out of later recordings: every run whose directory name sorts at or after this name
    # (natural order, e.g. "r17": r17, r18, ...) is the test part; the earlier runs give training
    # and validation as with test_run. Needs a data set built from a series (meta run_dirs).
    test_from: Optional[str] = None
    # leave-one-attack-class-out: attack classes (names of schema.CLASSES, a list or a comma-separated
    # string) left out of training and validation -- every window with a tick of such a class in its
    # input or in its forecast target is dropped there, so neither branch nor the encoder sees the
    # class; the test part keeps all windows. None / [] = all classes.
    exclude_classes: Optional[List[str]] = None
    # leave-one-variant-out: attack kinds ("Class:kind" of schema.VARIANTS, e.g. "DDoS:http_flood") left
    # out of training and validation in the same way; the class itself stays (its other kinds are
    # trained), so the test asks whether an unseen kind of a known family is recognised. Needs a data
    # set with the kind of every tick (TickDataset.variant).
    exclude_variants: Optional[List[str]] = None
    # control experiment for the reviewers (17.10.2026): "random" shuffles every valid window (window and
    # target inside one run) with random_seed and cuts it train/val/test with no gap, as evaluations that
    # shuffle records do, so neighbouring windows (T - 1 ticks in common) fall into training and test
    # alike. Not the protocol of the method ("time", the split above); write its runs elsewhere
    # (paths.runs_dir, paths.results_dir).
    mode: str = "time"
    random_seed: int = 0


@dataclass
class ScalingCfg:
    signed_log: bool = True     # ASSUMPTION: sign(x)·log1p(|x|) on heavy-tailed features before z-scoring
    clip: Optional[float] = None


@dataclass
class SmoteCfg:
    enabled: bool = True   # section 2.6: SMOTE on the training part, supervised branch only
    ratio: float = 0.5     # ASSUMPTION: each attack class brought to 50 % of the normal class
    k: int = 5             # ASSUMPTION: neighbours


@dataclass
class DataCfg:
    dataset: str = "synthetic_fig3_1"
    # "synthetic": a missing data set is generated; "stand": it must be built from testbed
    # recordings first (dtcg build-dataset --runs-dir ...), nothing is generated
    source: str = "synthetic"
    generator: GeneratorCfg = field(default_factory=GeneratorCfg)
    split: SplitCfg = field(default_factory=SplitCfg)
    scaling: ScalingCfg = field(default_factory=ScalingCfg)
    smote: SmoteCfg = field(default_factory=SmoteCfg)


@dataclass
class ModelCfg:
    hidden_dim: int = 128        # fig. 3.3
    num_heads: int = 4           # fig. 3.3
    gat_layers: int = 2          # section 2.3: two graph-attention layers
    gat_dropout: float = 0.1     # fig. 3.3 ("gcn_dropout")
    readout: str = "meanmax"     # ASSUMPTION: node embeddings -> tick vector is not described
    tcn_channels: int = 128      # fig. 3.3
    tcn_kernel_size: int = 3     # fig. 3.3
    tcn_dilations: List[int] = field(default_factory=lambda: [1, 2, 4])  # ASSUMPTION
    bilstm_hidden: int = 128     # fig. 3.3
    bilstm_layers: int = 1       # ASSUMPTION
    attn_dim: int = 128          # fig. 3.3
    dropout: float = 0.1         # ASSUMPTION
    forecast_hidden: int = 128   # ASSUMPTION
    # switches used by the ablation (table 3.3)
    use_twin_state: bool = True
    use_graph: bool = True
    use_attention: bool = True


@dataclass
class TrainCfg:
    lr: float = 1e-3             # fig. 3.3 (AdamW)
    weight_decay: float = 1e-4   # fig. 3.3
    epochs: int = 30             # section 3.1
    batch_size: int = 128        # ASSUMPTION
    grad_clip: float = 1.0       # ASSUMPTION
    focal_gamma: float = 2.0     # ASSUMPTION (2.7)
    lambda_f: float = 0.5        # ASSUMPTION (2.7) weight of the focal term
    lambda_g: float = 1e-6       # ASSUMPTION (2.7) L2 weight
    lambda_z: float = 0.5        # ASSUMPTION (2.8) weight of the L1 twin-state term
    forecast_weight: float = 1.0 # ASSUMPTION: weight of (2.8) in the joint loss
    fpr_limit: float = 0.01      # model selection: macro-F1 subject to FPR <= 1 %
    seeds: int = 30              # section 2.6: 30 runs with fixed seeds
    num_threads: int = 0         # 0 = torch default
    device: str = "auto"         # "auto" = CUDA if available (the stand has an RTX-class GPU), else CPU
    batches_on_device: bool = True  # window tensors on that device, batches built there (the same bit for bit)
    early_stop_patience: int = 0 # 0 = off
    # inputs of the baselines: "flow" = flow-only features (table 3.1); "full" = every input of DT-CATGARD
    # (control for the reviewers, saved as <model>_twin)
    baseline_inputs: str = "flow"
    # article protocol (docs/article_protocol.md): also save the baseline and ablation models (model.pt or
    # model.pkl, sha256 in record.json), so that they can be frozen and applied to the fresh test later
    save_models: bool = False


@dataclass
class CalibrationCfg:
    ece_bins: int = 15           # ASSUMPTION: number of bins of (2.21)
    eps_percentile: float = 99.0 # (2.10): 99th percentile of normal validation residuals


@dataclass
class EnsembleCfg:
    size: int = 5                # ASSUMPTION: ensemble size for u_t


@dataclass
class RiskCfg:
    # ASSUMPTION: I_k and C_asset are not given; values from the illustrative example of the note on risk
    impact: Dict[str, float] = field(default_factory=lambda: {
        "DDoS": 0.8, "FlowTableSaturation": 0.7, "ControlPlaneFlood": 1.0, "PolicyViolation": 0.6})
    asset_by_role: Dict[str, float] = field(default_factory=lambda: {"controller": 1.0, "switch": 0.8, "host": 0.5})
    asset_overrides: Dict[str, float] = field(default_factory=lambda: {"h5": 1.0, "h6": 1.0})
    theta_r: float = 0.4         # ASSUMPTION
    theta_high: float = 0.7      # ASSUMPTION
    # rule of (2.12)-(2.13) and of the automatic action (the author's decision of 17.10.2026, risk/risk.py):
    # "lower_bound" -- R = max_k p_k·I_k·C_asset and its lower bound over the ensemble R⁻; the level of an
    # automatic action follows R⁻, R⁻ < θ_R <= R alerts the operator, Freshness only admits an action;
    # "product" -- the earlier rule R = max_k p_k·I_k·C_asset·(1 + u)·Freshness with levels by R
    rule: str = "lower_bound"


@dataclass
class ResponseCfg:
    population: int = 60         # section 3.5
    generations: int = 20        # section 3.5
    crossover: float = 0.9       # section 3.5
    mutation: str = "1/m"        # section 3.5: 1/m per bit
    rho: float = 0.85            # (2.16)
    replay_margin: float = 0.05  # section 2.5: candidates within 5 % of a constraint bound are replayed
    lambda_c: float = 0.1        # ASSUMPTION (2.17)
    min_legit_fraction: float = 0.8  # ASSUMPTION: minimum legitimate throughput (share of demand)
    dwell_s: float = 2.0         # (2.18): hold time >= 2 s
    hysteresis_sigma: float = 2.0  # (2.18): θ_on − θ_off >= 2σ_R
    max_changes_per_min: int = 6 # ASSUMPTION: rate limit of policy changes
    template_timeout_s: float = 10.0  # ASSUMPTION: hold timer of level-1 templates
    # rule of the level-2 selection on the final front: "knee" -- (2.17); "knee_recovery" -- the knee among the
    # admissible policies the twin predicts to recover (attack_left <= recovery_eps - recovery_margin), else the knee
    # (2.17'); "recovery_first" -- among the admissible
    # policies predicted to leave at most recovery_eps - recovery_margin of the targeted traffic, the one with the
    # most legitimate throughput (then TCAM, latency, rules); none -> the least targeted traffic left (2.17')
    selection: str = "knee"
    recovery_eps: float = 0.10       # the recovery criterion of (2.22): attack traffic at or below 10 %
    recovery_margin: float = 0.0     # margin for the twin's prediction error (a decision of the author, before use)
    prefer_deterministic: bool = True  # among recovering policies, those with a meter close to the threshold go last
    max_candidates: int = 40         # cap of the candidate list (candidates.MAX_CANDIDATES); raised for many sources (v2x)


@dataclass
class Config:
    seed: int = 0
    paths: PathsCfg = field(default_factory=PathsCfg)
    telemetry: TelemetryCfg = field(default_factory=TelemetryCfg)
    twin: TwinCfg = field(default_factory=TwinCfg)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    calibration: CalibrationCfg = field(default_factory=CalibrationCfg)
    ensemble: EnsembleCfg = field(default_factory=EnsembleCfg)
    risk: RiskCfg = field(default_factory=RiskCfg)
    response: ResponseCfg = field(default_factory=ResponseCfg)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def replace(self, **overrides) -> "Config":
        """Copy with dotted overrides, e.g. replace(**{"model.use_graph": False})."""
        new = copy.deepcopy(self)
        for key, value in overrides.items():
            _set_dotted(new, key, value)
        return new


def _set_dotted(obj: Any, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    for p in parts[:-1]:
        obj = getattr(obj, p)
    if not hasattr(obj, parts[-1]):
        raise KeyError(f"unknown config key: {dotted}")
    setattr(obj, parts[-1], value)


def _merge(dc: Any, values: Dict[str, Any], prefix: str = "") -> None:
    for key, value in values.items():
        if not hasattr(dc, key):
            raise KeyError(f"unknown config key: {prefix}{key}")
        current = getattr(dc, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge(current, value, prefix=f"{prefix}{key}.")
        else:
            setattr(dc, key, value)


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Config:
    cfg = Config()
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            values = yaml.safe_load(fh) or {}
        base = values.pop("extends", None)
        if base:
            cfg = load_config(str(Path(path).parent / base))
        _merge(cfg, values)
    for key, value in (overrides or {}).items():
        _set_dotted(cfg, key, value)
    return cfg


# Parameters that the dissertation does not give, with the value used here.
ASSUMPTIONS = {
    "twin.alpha": "α in (2.2) — вес нового наблюдения",
    "twin.kappa_s": "κ in (2.3) — постоянная устаревания, с",
    "twin.freshness_min": "эксплуатационный предел актуальности; выбран так, чтобы при отставании 300 мс автоматизация блокировалась (табл. 3.7)",
    "twin.deadline_ms": "срок прихода сообщения такта",
    "data.generator.*": "параметры синтетического генератора (длительность прогрева, ёмкость TCAM, производительность контроллера, шум, потери)",
    "data.scaling.signed_log": "sign(x)·log1p(|x|) для признаков с тяжёлыми хвостами перед z-нормировкой (в тексте — только z-нормировка)",
    "data.smote.ratio": "доля, до которой SMOTE дополняет классы атак",
    "model.readout": "свёртка вложений узлов в вектор такта (в тексте не описана)",
    "model.tcn_dilations": "число слоёв и дилатации TCN",
    "model.bilstm_layers": "число слоёв BiLSTM",
    "model.dropout": "dropout вне графовых слоёв",
    "model.forecast_hidden": "ширина головы прогноза",
    "train.batch_size": "размер пакета",
    "train.grad_clip": "ограничение нормы градиента",
    "train.focal_gamma, lambda_f, lambda_g": "параметры (2.7)",
    "train.lambda_z": "λ_z в (2.8)",
    "train.forecast_weight": "вес (2.8) в общей функции потерь",
    "calibration.ece_bins": "число корзин ECE (2.21)",
    "ensemble.size": "размер ансамбля для u_t",
    "risk.impact": "I_k (2.12)",
    "risk.asset_*": "C_asset (2.12)",
    "risk.theta_r, theta_high": "пороги θ_R и θ_high (алгоритм 1)",
    "response.lambda_c": "λ_c в (2.17)",
    "response.min_legit_fraction": "минимум пропускной способности для легитимного трафика",
    "response.max_changes_per_min": "ограничение частоты смены политик (2.18)",
    "response.template_timeout_s": "таймер удержания шаблонов уровня 1",
    "response.selection, recovery_eps, recovery_margin": "правило выбора на фронте: knee (2.17) или knee_recovery (2.17′) "
                                                         "с порогом прогноза восстановления (исследование параметров 18.10.2026)",
    "response.max_candidates": "предел списка кандидатов (40; выше — для многих источников, серия v2x)",
}
