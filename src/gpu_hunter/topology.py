"""GPU interconnect topology model, hard/soft constraints, and subset selection."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Sequence

__all__ = [
    "HARD_TOPOLOGIES",
    "LinkInfo",
    "LinkTier",
    "NEEDS_NVML_TOPOLOGY",
    "TOPOLOGY_MODES",
    "Topology",
    "TopologyError",
    "feasible_candidates",
    "is_feasible",
    "pair_satisfies",
    "parse_topology",
    "probe_topology",
    "select_gpus",
    "subset_satisfies",
]


class TopologyError(ValueError):
    """Raised when a topology policy is invalid or cannot be satisfied."""


class LinkTier(IntEnum):
    """Pairwise GPU interconnect distance (lower = tighter / faster)."""

    SELF = 0
    NVLINK = 1
    PIX = 2     # single PCIe bridge/switch (NVML_TOPOLOGY_INTERNAL / SINGLE)
    PXB = 3     # multiple PCIe bridges without host bridge (NVML_TOPOLOGY_MULTIPLE)
    PHB = 4     # same PCIe host bridge (NVML_TOPOLOGY_HOSTBRIDGE)
    NODE = 5    # same NUMA node (NVML_TOPOLOGY_NODE)
    SYS = 6     # across NUMA nodes (NVML_TOPOLOGY_SYSTEM)
    UNKNOWN = 7


_TIER_LABELS = {
    LinkTier.SELF: "X",
    LinkTier.NVLINK: "NV",
    LinkTier.PIX: "PIX",
    LinkTier.PXB: "PXB",
    LinkTier.PHB: "PHB",
    LinkTier.NODE: "NODE",
    LinkTier.SYS: "SYS",
    LinkTier.UNKNOWN: "?",
}

TOPOLOGY_MODES = (
    "any",
    "best",
    "nvlink",
    "p2p",
    "pix",
    "pxb",
    "phb",
    "numa",
    "contiguous",
)
_ALIASES = {"node": "numa"}
HARD_TOPOLOGIES = frozenset({"nvlink", "p2p", "pix", "pxb", "phb", "numa", "contiguous"})
NEEDS_NVML_TOPOLOGY = frozenset({"nvlink", "p2p", "pix", "pxb", "phb", "numa"})

_POLICY_MAX_TIER = {
    "nvlink": LinkTier.NVLINK,
    "pix": LinkTier.PIX,
    "pxb": LinkTier.PXB,
    "phb": LinkTier.PHB,
    "numa": LinkTier.NODE,
}

# Exact subset enumeration is instantaneous up to ~16 GPUs; above this threshold
# fall back to a greedy clique builder so pathological inputs cannot stall.
_EXACT_COMB_LIMIT = 20_000


def parse_topology(value: str | None) -> str:
    """Validate and normalize a topology policy name."""
    if value is None:
        return "any"
    if not isinstance(value, str):
        raise TopologyError(f"topology must be a string, got {value!r}")
    norm = value.strip().lower()
    norm = _ALIASES.get(norm, norm)
    if norm not in TOPOLOGY_MODES:
        allowed = ", ".join(TOPOLOGY_MODES)
        raise TopologyError(f"unknown topology {value!r}; expected one of: {allowed}")
    return norm


@dataclass(frozen=True)
class LinkInfo:
    tier: LinkTier
    p2p: bool = False
    nvlink_count: int = 0

    @property
    def label(self) -> str:
        if self.tier == LinkTier.NVLINK:
            return f"NV{self.nvlink_count}" if self.nvlink_count > 0 else "NV"
        return _TIER_LABELS.get(self.tier, "?")


class Topology:
    """Static pairwise interconnect graph for the GPUs on a machine."""

    def __init__(
        self,
        gpus: Iterable[int],
        links: dict[tuple[int, int], LinkInfo] | None = None,
    ) -> None:
        self.gpus: tuple[int, ...] = tuple(sorted(set(gpus)))
        self._links: dict[tuple[int, int], LinkInfo] = {}
        if links:
            for (a, b), info in links.items():
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                self._links[key] = info

    def link(self, a: int, b: int) -> LinkInfo:
        if a == b:
            return LinkInfo(LinkTier.SELF, p2p=True)
        key = (a, b) if a < b else (b, a)
        return self._links.get(key, LinkInfo(LinkTier.UNKNOWN))

    def format_matrix(self) -> str:
        if not self.gpus:
            return "(no GPUs)"
        headers = [f"GPU{g}" for g in self.gpus]
        rows = [
            [self.link(a, b).label for b in self.gpus]
            for a in self.gpus
        ]
        col_w = [
            max(len(headers[j]), max(len(row[j]) for row in rows))
            for j in range(len(self.gpus))
        ]
        row_label_w = max(len(h) for h in headers)
        lines = [
            " " * row_label_w
            + "  "
            + "  ".join(h.ljust(col_w[j]) for j, h in enumerate(headers))
        ]
        for i, h in enumerate(headers):
            cells = "  ".join(rows[i][j].ljust(col_w[j]) for j in range(len(self.gpus)))
            lines.append(f"{h.ljust(row_label_w)}  {cells}")

        p2p_pairs = [
            f"{a}-{b}"
            for idx, a in enumerate(self.gpus)
            for b in self.gpus[idx + 1 :]
            if self.link(a, b).p2p
        ]
        lines.append("")
        lines.append(
            "Legend: NV#=NVLink, PIX=single PCIe switch, PXB=PCIe bridges, "
            "PHB=host bridge, NODE=same NUMA, SYS=cross-NUMA"
        )
        if p2p_pairs:
            lines.append(f"P2P pairs: {', '.join(p2p_pairs)}")
        else:
            lines.append("P2P pairs: none")
        return "\n".join(lines)


def probe_topology(probe) -> Topology | None:
    """Safely ask a probe for its static Topology (None when unsupported)."""
    fn = getattr(probe, "topology", None)
    if fn is None:
        return None
    try:
        return fn()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# predicates
# ---------------------------------------------------------------------------

def pair_satisfies(topo: Topology | None, a: int, b: int, policy: str) -> bool:
    """Return True if the pair (a, b) satisfies the given topology policy."""
    if a == b or policy in ("any", "best"):
        return True
    if policy == "contiguous":
        return True  # evaluated at the subset level
    if topo is None:
        return False
    info = topo.link(a, b)
    if policy == "p2p":
        return info.p2p or info.tier <= LinkTier.NVLINK
    max_tier = _POLICY_MAX_TIER.get(policy)
    if max_tier is None:
        raise TopologyError(f"unknown topology policy: {policy!r}")
    return info.tier <= max_tier


def subset_satisfies(
    subset: Sequence[int],
    policy: str,
    topo: Topology | None,
) -> bool:
    """Return True if every pair in *subset* satisfies *policy*."""
    ids = tuple(subset)
    if len(ids) <= 1 or policy in ("any", "best"):
        return True
    if policy == "contiguous":
        ordered = sorted(ids)
        return ordered[-1] - ordered[0] == len(ordered) - 1
    if topo is None:
        return False
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if not pair_satisfies(topo, a, b, policy):
                return False
    return True


# ---------------------------------------------------------------------------
# scoring & selection
# ---------------------------------------------------------------------------

def _rank_list(ids: Iterable[int], prefer: Sequence[int]) -> list[int]:
    order = {g: i for i, g in enumerate(prefer)}
    return sorted(set(ids), key=lambda g: (order.get(g, len(order)), g))


def _prefer_score(pick: Sequence[int], order: dict[int, int]) -> tuple[int, ...]:
    fallback = len(order)
    return tuple(sorted(order.get(g, fallback) for g in pick))


def _topo_score(full: Sequence[int], topo: Topology | None) -> tuple[int, int, int, int]:
    """Lower is better: (worst_tier, sum_tier, -sum_nvlink, -sum_p2p)."""
    if topo is None or len(full) <= 1:
        return (0, 0, 0, 0)
    worst = 0
    total_tier = 0
    total_nvlink = 0
    total_p2p = 0
    for i, a in enumerate(full):
        for b in full[i + 1 :]:
            info = topo.link(a, b)
            t = int(info.tier)
            if t > worst:
                worst = t
            total_tier += t
            total_nvlink += info.nvlink_count
            if info.p2p or info.tier <= LinkTier.NVLINK:
                total_p2p += 1
    return (worst, total_tier, -total_nvlink, -total_p2p)


def _greedy_select(
    cands: list[int],
    need: int,
    *,
    prefer: Sequence[int],
    policy: str,
    topo: Topology | None,
    anchor: tuple[int, ...],
) -> list[int]:
    """Heuristic fallback when C(len(cands), need) is very large."""
    order = {g: i for i, g in enumerate(prefer)}
    best_pick: tuple[int, ...] | None = None
    best_key = None

    for seed in cands:
        if not subset_satisfies((*anchor, seed), policy, topo):
            continue
        chosen = [seed]
        while len(chosen) < need:
            next_best = None
            next_key = None
            for g in cands:
                if g in chosen:
                    continue
                trial = (*anchor, *chosen, g)
                if not subset_satisfies(trial, policy, topo):
                    continue
                ts = _topo_score(trial, topo)
                ps = _prefer_score((*chosen, g), order)
                key = (ts, ps, g) if policy == "best" else (ps, ts, g)
                if next_key is None or key < next_key:
                    next_key = key
                    next_best = g
            if next_best is None:
                break
            chosen.append(next_best)
        if len(chosen) == need:
            pick = tuple(chosen)
            full = (*anchor, *pick)
            ts = _topo_score(full, topo)
            ps = _prefer_score(pick, order)
            key = (ts, ps, tuple(sorted(pick))) if policy == "best" else (ps, ts, tuple(sorted(pick)))
            if best_key is None or key < best_key:
                best_key = key
                best_pick = pick
    return _rank_list(best_pick, prefer) if best_pick is not None else []


def select_gpus(
    candidates: Iterable[int],
    need: int,
    *,
    prefer: Sequence[int] = (),
    policy: str = "any",
    topo: Topology | None = None,
    anchor: Iterable[int] = (),
) -> list[int]:
    """Pick *need* GPUs from *candidates* satisfying *policy* together with *anchor*.

    Returns the chosen GPU ids ordered by *prefer* then ascending id, or ``[]``
    when no valid subset exists.
    """
    policy = parse_topology(policy)
    anchor_t = tuple(sorted(set(anchor)))
    anchor_set = set(anchor_t)
    cands = sorted(set(candidates) - anchor_set)
    if need <= 0:
        return []
    if len(cands) < need:
        return []

    if policy == "any":
        return _rank_list(cands, prefer)[:need]

    if policy == "contiguous":
        total = len(anchor_t) + need
        avail = set(cands) | anchor_set
        sorted_avail = sorted(avail)
        valid_picks: list[tuple[int, ...]] = []
        for i in range(len(sorted_avail) - total + 1):
            window = sorted_avail[i : i + total]
            if window[-1] - window[0] != total - 1:
                continue
            if anchor_set.issubset(window):
                valid_picks.append(tuple(g for g in window if g not in anchor_set))
        if not valid_picks:
            return []
        order = {g: i for i, g in enumerate(prefer)}
        best = min(
            valid_picks,
            key=lambda pick: (
                _prefer_score(pick, order),
                _topo_score((*anchor_t, *pick), topo),
                pick,
            ),
        )
        return _rank_list(best, prefer)

    if policy in NEEDS_NVML_TOPOLOGY and topo is None:
        return []

    # Pre-filter candidates that cannot even pair with the existing anchor.
    if anchor_t and policy != "contiguous":
        cands = [
            g for g in cands
            if all(pair_satisfies(topo, a, g, policy) for a in anchor_t)
        ]
        if len(cands) < need:
            return []

    if math.comb(len(cands), need) > _EXACT_COMB_LIMIT:
        return _greedy_select(
            cands, need, prefer=prefer, policy=policy, topo=topo, anchor=anchor_t
        )

    order = {g: i for i, g in enumerate(prefer)}
    best_pick: tuple[int, ...] | None = None
    best_key = None

    for pick in itertools.combinations(cands, need):
        full = (*anchor_t, *pick)
        if not subset_satisfies(full, policy, topo):
            continue
        ts = _topo_score(full, topo)
        ps = _prefer_score(pick, order)
        if policy == "best":
            key = (ts, ps, pick)
        else:
            key = (ps, ts, pick)
        if best_key is None or key < best_key:
            best_key = key
            best_pick = pick

    return _rank_list(best_pick, prefer) if best_pick is not None else []


def is_feasible(
    pool: Iterable[int],
    need: int,
    *,
    policy: str = "any",
    topo: Topology | None = None,
    anchor: Iterable[int] = (),
) -> bool:
    """Return True if at least one *need*-GPU subset of *pool* satisfies *policy*."""
    return bool(select_gpus(pool, need, policy=policy, topo=topo, anchor=anchor))


def feasible_candidates(
    pool: Iterable[int],
    total_need: int,
    *,
    policy: str = "any",
    topo: Topology | None = None,
    anchor: Iterable[int] = (),
) -> set[int]:
    """Return GPUs in *pool* (outside *anchor*) that can extend *anchor* to a valid
    *total_need*-GPU group under *policy*.

    Used by eager reservation so a partial hold never grabs an isolated card
    that cannot be completed into a valid topology group.
    """
    policy = parse_topology(policy)
    anchor_t = tuple(sorted(set(anchor)))
    anchor_set = set(anchor_t)
    remaining_pool = sorted(set(pool) - anchor_set)
    still_need = total_need - len(anchor_t)
    if still_need <= 0:
        return set()
    if len(remaining_pool) < still_need:
        return set()
    if policy in ("any", "best"):
        return set(remaining_pool)
    if policy in NEEDS_NVML_TOPOLOGY and topo is None:
        return set()

    out: set[int] = set()
    for g in remaining_pool:
        new_anchor = (*anchor_t, g)
        if policy != "contiguous" and not subset_satisfies(new_anchor, policy, topo):
            continue
        if still_need == 1:
            if subset_satisfies(new_anchor, policy, topo):
                out.add(g)
        elif is_feasible(
            remaining_pool, still_need - 1, policy=policy, topo=topo, anchor=new_anchor
        ):
            out.add(g)
    return out
