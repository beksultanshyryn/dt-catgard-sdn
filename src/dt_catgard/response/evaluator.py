"""Evaluation of response policies in the digital twin (section 2.5, (2.14)-(2.16)).

A policy π is a binary vector over m candidate rules. Every policy is scored
analytically from the twin state held in a ResponseContext; the real network is
never touched. All four objectives are minimised:

    f1 = Σ_k R_k·(1 − m_k(π))                         (2.14) residual attack risk
    f2 = L_base + ΔL(π)                                (2.14) latency of legitimate traffic, ms
    f3 = max_s (O_s + rules_s(π)) / C_s^TCAM           (2.15) TCAM fill of the most loaded switch
    f4 = −T_legit(π)                                   (2.15) legitimate throughput, bit/s (negated)

subject to (2.16) g_s = O_s + rules_s(π) − ρ·C_s^TCAM ≤ 0 for every switch, no
hard conflict with installed rules (or between the selected rules), and
T_legit(π) ≥ min_legit_fraction · legit_demand_bps.

Traffic model (the dissertation does not specify one; every piece is marked
ASSUMPTION): an aggregate f carries the threat weight w_f = s_f·pkt_rate_f and
the legitimate part (1 − s_f)·bps_f, where s_f is the suspicion estimated by the
detector. It is processed along its path; at the first switch where a selected
rule matches it, the highest-priority matching rule acts.

Evaluation is vectorised over the population: the flow × rule match tensor,
per-switch rule counts and conflict matrices are computed once per context.
Policies within `replay_margin` of a constraint bound are re-evaluated by
sampled packet replay (section 2.5), which simulates meters as token buckets on
Poisson packet arrivals instead of the fluid approximation min(1, L/λ).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..config import ResponseCfg
from .context import ResponseContext, Rule
from .rules import RESTORE_POLICY, hard_conflict, match_flow, physical_source, soft_conflict

# ASSUMPTION: constants of the analytic latency / replay model (not given in the text)
QUEUE_CAP_PKTS = 1000.0     # queue length cap (packets), the same cap as the synthetic generator
METER_DELAY_MS = 0.05       # per-packet processing delay added by a meter
REDIRECT_EXTRA_LINKS = 2    # a redirect detours the flow over two extra links (to an inspection point and back)
DEFAULT_PKT_BYTES = 500.0   # packet size used for links that carry no known aggregate
REPLAY_PACKETS = 2000       # packets sampled per replayed policy
METER_BURST_S = 0.05        # token-bucket depth of a meter: 50 ms of traffic at the metered rate
# ASSUMPTION: resolution of the twin per objective, used as the floor of the knee normalisation (2.17):
# 1 % of the total risk, 0.1 ms, 1 % TCAM fill, 1 % of the legitimate demand
RESOLUTION_RISK_SHARE = 0.01
RESOLUTION_LATENCY_MS = 0.1
RESOLUTION_TCAM_FILL = 0.01
RESOLUTION_DEMAND_SHARE = 0.01
_EPS = 1e-12


@dataclass
class Evaluation:
    """Objectives and constraints of a batch of policies (one row per policy)."""
    F: np.ndarray               # (P, 4) f1..f4, all minimised
    violation: np.ndarray       # (P,) total normalised constraint violation, 0 = feasible
    feasible: np.ndarray        # (P,) bool
    hard_conflicts: np.ndarray  # (P,) hard conflicts (must be 0)
    soft_conflicts: np.ndarray  # (P,) Conflicts(π) of (2.17)
    tcam_fill: np.ndarray       # (P, S) (O_s + rules_s(π)) / C_s
    legit_bps: np.ndarray       # (P,) T_legit(π)
    mitigation: np.ndarray      # (P,) m(π), share of the threat removed
    link_load: np.ndarray       # (P, E) predicted load of ctx.links after the policy, bit/s
    replayed: np.ndarray        # (P,) bool: objectives come from packet replay
    attack_left: np.ndarray = None   # (P,) predicted share of the targeted (suspect) traffic left after the policy:
                                     # the twin's counterpart of the recovery criterion of response_eval / (2.22)

    def __len__(self) -> int:
        return int(self.F.shape[0])

    def take(self, idx) -> "Evaluation":
        idx = np.asarray(idx)
        return Evaluation(*(getattr(self, k)[idx] for k in self.__dataclass_fields__))

    @staticmethod
    def concat(parts: Sequence["Evaluation"]) -> "Evaluation":
        return Evaluation(*(np.concatenate([getattr(p, k) for p in parts]) for k in Evaluation.__dataclass_fields__))

    def objectives(self, i: int) -> Dict[str, float]:
        return {f"f{k + 1}": float(self.F[i, k]) for k in range(4)}


@dataclass
class _Action:
    """Which rule acts on which aggregate, for a batch of policies."""
    winner: np.ndarray          # (P, F) index of the acting candidate, -1 = none
    pos: np.ndarray             # (P, F) path position (node index) from which the flow is reduced
    removed: np.ndarray         # (P, F) removed share of the aggregate, 0..1
    inst_removed: np.ndarray    # (P, I) installed rules removed by restore_policy


class PolicyEvaluator:
    """Twin-side evaluator of policies over a fixed list of candidate rules.

    With ``ground_truth=True`` the simulation labels (FlowAggregate.is_attack)
    replace the suspicion; this is used only to score experiments.
    """

    def __init__(self, ctx: ResponseContext, candidates: Sequence[Rule], cfg: ResponseCfg,
                 seed: int = 0, ground_truth: bool = False):
        self.ctx, self.cfg = ctx, cfg
        self.rules: List[Rule] = list(candidates)
        self.rng = np.random.default_rng(seed)
        self._replay_cache: Dict[bytes, np.ndarray] = {}
        self._build_traffic(ground_truth)
        self._build_network()
        self._build_paths()
        self._build_rules()

    # ------------------------------------------------------------ precompute
    @property
    def m(self) -> int:
        return len(self.rules)

    def _build_traffic(self, ground_truth: bool) -> None:
        flows = self.ctx.flows
        if ground_truth:
            if any(f.is_attack is None for f in flows):
                raise ValueError("ground-truth evaluation needs FlowAggregate.is_attack for every aggregate")
            s = np.array([1.0 if f.is_attack else 0.0 for f in flows])
        else:
            s = np.clip(np.array([f.suspicion for f in flows], dtype=float), 0.0, 1.0)
        self.s = s.reshape(-1)
        self.pkt = np.array([max(0.0, f.pkt_rate) for f in flows], dtype=float).reshape(-1)
        self.bps = np.array([max(0.0, f.bps) for f in flows], dtype=float).reshape(-1)
        self.w_threat = self.s * self.pkt                 # threat weight of an aggregate
        # the targets of the response (as candidates._suspect_flows): suspicion >= 0.5, else the aggregates of the
        # named suspects, else the single most suspicious one; attack_left is their traffic left after a policy
        tgt = self.s >= 0.5
        if not tgt.any() and getattr(self.ctx, "suspects", None):
            names = set(self.ctx.suspects)
            tgt = np.array([(physical_source(f) in names) or (f.src in names) for f in self.ctx.flows], dtype=bool)
        if not tgt.any() and len(self.s):
            tgt = np.zeros(len(self.s), dtype=bool)
            tgt[int(np.argmax(self.s))] = True
        self.target = tgt
        self.legit = (1.0 - self.s) * self.bps            # legitimate part, bit/s
        self.entries = np.array([max(0, f.flow_entries) for f in flows], dtype=float).reshape(-1)
        self.risk_sum = float(sum(self.ctx.risks.values()))

    def _build_network(self) -> None:
        ctx = self.ctx
        order = [s for s in ctx.topology.switches if s in ctx.switches]
        order += [s for s in ctx.switches if s not in order]
        self.sw_names = order
        self.sidx = {s: i for i, s in enumerate(order)}
        self.C = np.array([max(1, ctx.switches[s].tcam_capacity) for s in order], dtype=float)
        self.O = np.array([ctx.switches[s].tcam_used for s in order], dtype=float)
        self.lidx = {(l.u, l.v): i for i, l in enumerate(ctx.links)}
        self.cap = np.array([max(l.capacity_bps, 1.0) for l in ctx.links], dtype=float)
        self.load = np.array([max(l.load_bps, 0.0) for l in ctx.links], dtype=float)
        self.delay = np.array([l.base_delay_ms for l in ctx.links], dtype=float)
        # ASSUMPTION: a redirect detour costs REDIRECT_EXTRA_LINKS traversals at the mean data-link delay
        self.redirect_ms = REDIRECT_EXTRA_LINKS * (float(self.delay.mean()) if len(self.delay) else 0.0)

    def _build_paths(self) -> None:
        flows, F = self.ctx.flows, len(self.ctx.flows)
        edges: List[List[int]] = []
        hops: List[List[Tuple[int, int, str]]] = []      # (node position, switch index, in_port)
        for f in flows:
            path = list(f.path)
            e_idx = []
            for a, b in zip(path[:-1], path[1:]):
                if (a, b) not in self.lidx:
                    raise KeyError(f"aggregate {f.src}->{f.dst}: link {a}->{b} is not in ResponseContext.links")
                e_idx.append(self.lidx[(a, b)])
            edges.append(e_idx)
            hops.append([(i, self.sidx[n], path[i - 1]) for i, n in enumerate(path) if i > 0 and n in self.sidx])
        L = max([len(e) for e in edges] + [1])
        K = max([len(h) for h in hops] + [1])
        self.edge_idx = np.zeros((F, L), dtype=np.int64)
        self.edge_valid = np.zeros((F, L), dtype=bool)
        self.hop_pos = np.zeros((F, K), dtype=np.int64)
        self.hop_sw = np.zeros((F, K), dtype=np.int64)
        self.hop_valid = np.zeros((F, K), dtype=bool)
        for fi in range(F):
            self.edge_idx[fi, :len(edges[fi])] = edges[fi]
            self.edge_valid[fi, :len(edges[fi])] = True
            for k, (pos, si, _) in enumerate(hops[fi]):
                self.hop_pos[fi, k], self.hop_sw[fi, k], self.hop_valid[fi, k] = pos, si, True
        self._hops = hops
        self.edge_rank = np.arange(L)[None, None, :]
        # mean packet size per link from the aggregates it carries (service time of the queue model)
        byte_rate = np.zeros(len(self.ctx.links))
        pkt_rate = np.zeros(len(self.ctx.links))
        for fi, f in enumerate(flows):
            np.add.at(byte_rate, edges[fi], f.byte_rate)
            np.add.at(pkt_rate, edges[fi], f.pkt_rate)
        size = np.where(pkt_rate > 0, byte_rate / np.maximum(pkt_rate, _EPS), DEFAULT_PKT_BYTES)
        self.service_ms = size * 8.0 / self.cap * 1000.0

    def _build_rules(self) -> None:
        rules, inst, flows = self.rules, self.ctx.installed_rules, self.ctx.flows
        m, I, F, S = len(rules), len(inst), len(flows), len(self.sw_names)
        for r in rules:
            if r.switch not in self.sidx:
                raise KeyError(f"candidate rule placed at unknown switch {r.switch!r}")
            if r.action == "meter" and not (r.rate_limit_pps and r.rate_limit_pps > 0):
                raise ValueError("a meter rule needs rate_limit_pps > 0")
        act = [r.action for r in rules]
        self.is_drop = np.array([a == "drop" for a in act], dtype=bool)
        self.is_meter = np.array([a == "meter" for a in act], dtype=bool)
        self.is_redirect = np.array([a == "redirect" for a in act], dtype=bool)
        self.is_restore = np.array([a == RESTORE_POLICY for a in act], dtype=bool)
        self.meter_rate = np.array([r.rate_limit_pps if r.action == "meter" else np.inf for r in rules], dtype=float)
        self.CS = np.zeros((m, S))                           # TCAM entries added per switch
        for j, r in enumerate(rules):
            if not self.is_restore[j]:
                self.CS[j, self.sidx[r.switch]] = 1.0
        # match tensor: rank (> 0) of candidate j if it sees aggregate f at its k-th switch hop
        rank = np.zeros(m)
        for pos, j in enumerate(sorted(range(m), key=lambda j: (rules[j].priority, -j))):
            rank[j] = pos + 1
        shadowing = [r for r in inst if r.action != RESTORE_POLICY]
        K = self.hop_pos.shape[1]
        self.match_rank = np.zeros((K, F, m), dtype=np.float32)
        by_switch: Dict[str, List[int]] = {}
        for j, r in enumerate(rules):
            if not self.is_restore[j]:
                by_switch.setdefault(r.switch, []).append(j)
        for fi, f in enumerate(flows):
            for k, (_, si, in_port) in enumerate(self._hops[fi]):
                sw = self.sw_names[si]
                cand = by_switch.get(sw, [])
                if not cand:
                    continue
                # an installed rule with a higher priority that matches the aggregate shadows the candidate
                shadow = max([r.priority for r in shadowing if r.switch == sw and match_flow(r, f, in_port)],
                             default=None)
                for j in cand:
                    if (shadow is None or rules[j].priority > shadow) and match_flow(rules[j], f, in_port):
                        self.match_rank[k, fi, j] = rank[j]
        # installed rules: removal by restore_policy, aggregates that exist because of a rule, conflicts
        self.unauth = np.array([not r.authorised for r in inst], dtype=bool)
        self.inst_sw = np.zeros((I, S))
        for i, r in enumerate(inst):
            if r.switch in self.sidx:
                self.inst_sw[i, self.sidx[r.switch]] = 1.0
        self.restore_removes = np.zeros((m, I))
        for j in np.flatnonzero(self.is_restore):
            for i, r in enumerate(inst):
                if self.unauth[i] and r.switch == rules[j].switch:
                    self.restore_removes[j, i] = 1.0
        self.via = np.zeros((F, I))
        for fi, f in enumerate(flows):
            if f.via_rule is not None:
                for i, r in enumerate(inst):
                    if r.cookie == f.via_rule:
                        self.via[fi, i] = 1.0
        self.hard_ci = np.array([[hard_conflict(c, r) for r in inst] for c in rules], dtype=float).reshape(m, I)
        self.soft_ci = np.array([[soft_conflict(c, r) for r in inst] for c in rules], dtype=float).reshape(m, I)
        self.hard_cc = np.array([[a is not b and hard_conflict(a, b) for b in rules] for a in rules],
                                dtype=float).reshape(m, m)

    def resolution(self) -> np.ndarray:
        """Resolution of f1..f4 in their units (floor of the knee normalisation, see knee_point)."""
        return np.array([RESOLUTION_RISK_SHARE * max(self.risk_sum, _EPS), RESOLUTION_LATENCY_MS,
                         RESOLUTION_TCAM_FILL, RESOLUTION_DEMAND_SHARE * max(self.ctx.legit_demand_bps, 1.0)])

    # ------------------------------------------------------------- evaluate
    def evaluate(self, X: np.ndarray, replay: bool = True, physical_only: bool = False) -> Evaluation:
        """Score a batch of policies X (P, m) of 0/1.

        ``replay`` re-evaluates policies within replay_margin of a constraint bound by
        packet replay. ``physical_only`` replaces ρ·C_s by the physical capacity C_s and
        drops the throughput constraint (used by the greedy baseline; hard conflicts stay).
        """
        X = np.atleast_2d(np.asarray(X, dtype=bool))
        if X.shape[1] != self.m:
            raise ValueError(f"policy length {X.shape[1]} != number of candidates {self.m}")
        act = self._act(X)
        ev = self._score(X, act, physical_only)
        if replay and not physical_only:
            rows = np.flatnonzero(self._borderline(ev))
            if rows.size:
                removed = np.array([self._replay(X[r], act.winner[r], act.removed[r]) for r in rows])
                sub = _Action(act.winner[rows], act.pos[rows], removed, act.inst_removed[rows])
                ev_r = self._score(X[rows], sub, physical_only)
                ev_r.replayed[:] = True
                for name in Evaluation.__dataclass_fields__:
                    getattr(ev, name)[rows] = getattr(ev_r, name)
        return ev

    def _act(self, X: np.ndarray) -> _Action:
        P, F, m = X.shape[0], len(self.ctx.flows), self.m
        Xf = X.astype(np.float32)
        winner = np.full((P, F), -1, dtype=np.int64)
        pos = np.zeros((P, F), dtype=np.int64)
        for k in range(self.match_rank.shape[0] if m else 0):     # switches in path order
            score = Xf[:, None, :] * self.match_rank[k][None, :, :]          # (P, F, m)
            new = (winner < 0) & (score.max(axis=2) > 0)
            winner[new] = score.argmax(axis=2)[new]
            pos[new] = np.broadcast_to(self.hop_pos[None, :, k], (P, F))[new]
        # aggregates that exist only because of an unauthorised rule removed by restore_policy vanish
        # from the whole path; no other rule acts on them
        inst_removed = (Xf @ self.restore_removes.astype(np.float32)) > 0                # (P, I)
        gone = (inst_removed.astype(float) @ self.via.T) > 0                               # (P, F)
        winner[gone] = -1
        pos[gone] = 0
        has = winner >= 0
        wj = np.where(has, winner, 0)
        removed = np.where(gone | (has & self.is_drop[wj]), 1.0, 0.0) if m else gone.astype(float)
        metered = has & self.is_meter[wj] if m else np.zeros_like(has)
        if metered.any():
            # a meter is shared: all aggregates it acts on share the rate L in proportion to their rates
            prow = np.broadcast_to(np.arange(P)[:, None], (P, F))
            pkt = np.broadcast_to(self.pkt[None, :], (P, F))
            total = np.bincount((prow * m + wj)[metered], weights=pkt[metered], minlength=P * m).reshape(P, m)
            through = np.take_along_axis(total, wj, axis=1)
            passed = np.minimum(1.0, self.meter_rate[wj] / np.maximum(through, _EPS))
            removed = np.where(metered, 1.0 - passed, removed)
        return _Action(winner, pos, removed, inst_removed)

    def _score(self, X: np.ndarray, act: _Action, physical_only: bool) -> Evaluation:
        cfg, P = self.cfg, X.shape[0]
        Xf = X.astype(float)
        removed, E, S = act.removed, len(self.ctx.links), len(self.sw_names)
        # f1 (2.14): ASSUMPTION m_k(π) = m(π) for every class (evidence is not class-separated per aggregate)
        w_total = self.w_threat.sum()
        mit = removed @ self.w_threat / w_total if w_total > 0 else np.ones(P)
        f1 = self.risk_sum * (1.0 - mit)
        tp = self.pkt * self.target
        attack_left = ((1.0 - removed) @ tp) / tp.sum() if tp.sum() > 0 else np.zeros(P)
        # link loads after the policy: an aggregate is reduced from its acting position onwards
        emask = self.edge_valid[None] & (self.edge_rank >= act.pos[:, :, None])  # (P, F, L)
        red = (removed * self.bps[None, :])[:, :, None] * emask
        rows = np.broadcast_to(np.arange(P)[:, None, None], emask.shape)
        idx = rows * E + self.edge_idx[None, :, :]
        reduction = np.bincount(idx[emask], weights=red[emask], minlength=P * E).reshape(P, E)
        post = np.maximum(self.load[None, :] - reduction, 0.0)
        # T_legit (2.15): delivered legitimate traffic, scaled by the bottleneck of its path
        ratio = np.where(post > self.cap, self.cap / np.maximum(post, _EPS), 1.0)
        path_ratio = np.where(self.edge_valid[None], ratio[:, self.edge_idx], 1.0).min(axis=2)
        delivered = self.legit[None, :] * (1.0 - removed) * path_ratio
        T = delivered.sum(axis=1)
        # ΔL (2.14): ASSUMPTION M/M/1-style queueing delay at the post-policy loads plus rule overheads,
        # averaged with the offered legitimate traffic as weights
        rho = post / self.cap
        qlen = np.minimum(np.where(rho < 0.999, rho / np.maximum(1.0 - rho, 1e-3), QUEUE_CAP_PKTS), QUEUE_CAP_PKTS)
        dq = qlen * self.service_ms[None, :]
        lat = np.where(self.edge_valid[None], dq[:, self.edge_idx], 0.0).sum(axis=2)
        if self.m:
            has = act.winner >= 0
            wj = np.where(has, act.winner, 0)
            lat = lat + np.where(has & self.is_meter[wj], METER_DELAY_MS, 0.0) \
                + np.where(has & self.is_redirect[wj], self.redirect_ms, 0.0)
        weights = self.legit if self.legit.sum() > 0 else np.ones_like(self.legit)
        dL = lat @ weights / weights.sum() if len(weights) else np.zeros(P)
        f2 = self.ctx.base_latency_ms + dL
        # f3 (2.15): TCAM after the policy; rules of the policy, minus removed unauthorised rules, minus
        # reactive entries no longer created by reduced aggregates (from the acting switch onwards)
        added = Xf @ self.CS - act.inst_removed.astype(float) @ self.inst_sw
        # ASSUMPTION: f3 is the steady state of the policy: reactive entries of removed micro-flows
        # expire (idle timeout) at every switch from the acting one onwards, in proportion to the
        # removed share
        hmask = self.hop_valid[None] & (self.hop_pos[None] >= act.pos[:, :, None])  # (P, F, K)
        if self.entries.any() and hmask.any():
            fr = (removed * self.entries[None, :])[:, :, None] * hmask
            hrows = np.broadcast_to(np.arange(P)[:, None, None], hmask.shape)
            hidx = hrows * S + self.hop_sw[None, :, :]
            added = added - np.bincount(hidx[hmask], weights=fr[hmask], minlength=P * S).reshape(P, S)
        occupancy = np.maximum(self.O[None, :] + added, 0.0)
        fill = occupancy / self.C[None, :]
        f3 = fill.max(axis=1) if S else np.zeros(P)
        F_ = np.stack([f1, f2, f3, -T], axis=1)
        # constraints (2.16)
        alive = ~act.inst_removed
        hard = ((Xf @ self.hard_ci) * alive).sum(axis=1) + ((Xf @ self.hard_cc) * Xf).sum(axis=1) / 2.0
        soft = ((Xf @ self.soft_ci) * alive).sum(axis=1)
        if physical_only:
            # greedy baseline: physical capacity only (fill <= 100 %); ASSUMPTION: it still refuses
            # hard conflicts, whose behaviour is undefined in OpenFlow
            viol = (np.maximum(occupancy - self.C[None, :], 0.0) / self.C[None, :]).sum(axis=1) + hard
        else:
            g = occupancy - cfg.rho * self.C[None, :]
            t_min = cfg.min_legit_fraction * self.ctx.legit_demand_bps
            viol = (np.maximum(g, 0.0) / self.C[None, :]).sum(axis=1) + hard \
                + np.maximum(t_min - T, 0.0) / max(t_min, 1.0)
        return Evaluation(F=F_, violation=viol, feasible=viol <= 0.0, hard_conflicts=hard, soft_conflicts=soft,
                          tcam_fill=fill, legit_bps=T, mitigation=mit, link_load=post,
                          replayed=np.zeros(P, dtype=bool), attack_left=attack_left)

    def active_mask(self, bits: np.ndarray) -> np.ndarray:
        """Selected rules that act in the twin: the acting rule of some aggregate, or a
        restore_policy that removes an installed rule.

        Dropping the other selected rules changes no aggregate's acting rule, so the
        pruned policy has the same f1, f2, f4 and no more TCAM entries or conflicts:
        it weakly dominates the original. ASSUMPTION: the selected policy is pruned
        this way before installation (f3 is a maximum over switches, so rules that never
        act are not removed by the optimisation itself).
        """
        x = np.asarray(bits, dtype=bool).reshape(1, -1)
        winner = self._act(x).winner[0]
        used = np.zeros(self.m, dtype=bool)
        used[winner[winner >= 0]] = True
        used |= self.is_restore & (self.restore_removes.sum(axis=1) > 0)
        return used & x[0]

    # ---------------------------------------------------------------- replay
    def _borderline(self, ev: Evaluation) -> np.ndarray:
        """Policies within replay_margin (relative) of a constraint bound (section 2.5)."""
        margin = self.cfg.replay_margin
        bound = self.cfg.rho * self.C[None, :]
        near_tcam = (np.abs(ev.tcam_fill * self.C[None, :] - bound) <= margin * bound).any(axis=1)
        t_min = self.cfg.min_legit_fraction * self.ctx.legit_demand_bps
        near_legit = np.abs(ev.legit_bps - t_min) <= margin * max(t_min, 1.0)
        return near_tcam | near_legit

    def _replay(self, x: np.ndarray, winner: np.ndarray, removed: np.ndarray) -> np.ndarray:
        """Removed shares estimated by sampled packet replay for one policy (section 2.5).

        Drops and restore_policy act deterministically on every sampled packet, so they keep
        their analytic value. ASSUMPTION: packets of the aggregates that hit a meter arrive as
        independent Poisson processes; the meter is a token bucket of rate L and depth
        D = max(1, L·METER_BURST_S), simulated in refill slots of D/L seconds (at most D
        packets pass per slot). About REPLAY_PACKETS packets are sampled, split over the
        meters in proportion to their offered rates. Unlike the fluid value 1 − min(1, L/λ),
        the replay sees the losses caused by Poisson bursts near the metered rate.
        """
        key = np.packbits(x).tobytes()
        if key in self._replay_cache:
            return self._replay_cache[key]
        out = removed.copy()
        meters = [j for j in np.unique(winner[winner >= 0]) if self.is_meter[j]]
        lam_all = sum(float(self.pkt[winner == j].sum()) for j in meters)
        for j in meters:
            fl = np.flatnonzero(winner == j)
            lam_f = self.pkt[fl]
            lam = float(lam_f.sum())
            if lam <= 0:
                continue
            rate = float(self.meter_rate[j])
            depth = max(1.0, rate * METER_BURST_S)
            slot = depth / rate
            n_pkts = max(50.0, REPLAY_PACKETS * lam / lam_all)
            n_slots = int(min(20000, max(1, np.ceil(n_pkts / (lam * slot)))))
            arrivals = self.rng.poisson(lam_f[None, :] * slot, size=(n_slots, len(fl))).astype(float)
            total = arrivals.sum(axis=1)
            share = np.where(total > 0, np.minimum(1.0, depth / np.maximum(total, 1.0)), 1.0)
            passed = (arrivals * share[:, None]).sum(axis=0)
            got = arrivals.sum(axis=0)
            out[fl] = np.where(got > 0, 1.0 - passed / np.maximum(got, 1.0), removed[fl])
        self._replay_cache[key] = out
        return out


def policy_rules(bits: np.ndarray, candidates: Sequence[Rule]) -> List[Rule]:
    """Rules selected by a policy vector."""
    return [r for r, b in zip(candidates, np.asarray(bits, dtype=bool)) if b]


def evaluate_ground_truth(policy: Sequence[Rule], ctx: ResponseContext, cfg: ResponseCfg,
                          synthesis_ms: float = float("nan")) -> Dict[str, float]:
    """Score a policy (list of rules) with the simulation ground truth (is_attack instead of suspicion).

    residual_risk_pct = 100·Σ_k R_k(1 − m_k^true)/Σ_k R_k (with m_k^true = m^true, as in f1),
    added_latency_ms = f2 − L_base, tcam_pct = 100·f3, legit_gbps = T_legit^true / 1e9.
    """
    ev = PolicyEvaluator(ctx, list(policy), cfg, ground_truth=True)
    res = ev.evaluate(np.ones((1, ev.m), dtype=bool), replay=False)
    return {
        "residual_risk_pct": float(100.0 * (1.0 - res.mitigation[0])),
        "added_latency_ms": float(res.F[0, 1] - ctx.base_latency_ms),
        "tcam_pct": float(100.0 * res.F[0, 2]),
        "legit_gbps": float(res.legit_bps[0] / 1e9),
        "synthesis_ms": float(synthesis_ms),
    }
