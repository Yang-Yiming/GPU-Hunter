"""Polling state machine: sliding windows decide "stably idle" and rank GPUs.

AvailabilityTracker keeps the raw sample window per GPU; idle predicates
(strict or with a memory requirement) are applied on read, so the single-job
Hunter and the multi-job Scheduler share the same logic.
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from .probe import GpuInfo, Probe
from .topology import (
    HARD_TOPOLOGIES,
    NEEDS_NVML_TOPOLOGY,
    TopologyError,
    is_feasible,
    parse_topology,
    probe_topology,
    select_gpus,
)

__all__ = [
    "AvailabilityTracker",
    "HuntConfig",
    "Hunter",
    "Probe",
    "is_idle",
    "passes",
    "rank_candidates",
]


@dataclass
class HuntConfig:
    need: int = 1                        # how many GPUs must be free at the same time
    mem_per_gpu_mb: int | None = None    # free memory needed per GPU; None means fully idle
    prefer: tuple[int, ...] = ()         # preference order, e.g. (2, 3)
    allow: frozenset[int] | None = None  # only pick from these GPUs; None means all
    topology: str = "any"                # placement policy: any, best, nvlink, p2p, pix, pxb, phb, numa, contiguous
    anchor: tuple[int, ...] = ()         # already-held GPUs that the pick must connect with
    idle_mem_mb: int = 500               # used memory below this counts as idle
    idle_util: int = 5                   # utilization below this counts as idle
    interval_s: float = 5.0              # polling interval
    stable_rounds: int = 3               # consecutive idle rounds required for stability
    max_polls: int | None = None         # poll limit (for tests; None means unlimited)

    def __post_init__(self) -> None:
        self.topology = parse_topology(self.topology)
        self.anchor = tuple(sorted(set(self.anchor)))
        if self.need < 1:
            raise ValueError("need must be >= 1")
        if self.interval_s <= 0:
            raise ValueError("interval_s must be > 0")
        if self.stable_rounds < 1:
            raise ValueError("stable_rounds must be >= 1")
        if self.idle_mem_mb < 0:
            raise ValueError("idle_mem_mb must be >= 0")
        if self.idle_util < 0:
            raise ValueError("idle_util must be >= 0")
        if self.allow is not None and len(self.allow) < self.need:
            raise ValueError(
                f"allow list has {len(self.allow)} GPU(s) but {self.need} are required"
            )


def passes(
    info: GpuInfo,
    *,
    idle_mem_mb: int,
    idle_util: int,
    need_mb: int | None = None,
) -> bool:
    """Idle predicate for one sample: compute processes always mean busy, then util and memory."""
    # An unreadable process list is unknown, not empty: fail closed.
    if info.compute_pids is None or info.compute_pids:
        return False
    if info.util_percent >= 0 and info.util_percent > idle_util:
        return False
    if need_mb is not None:
        return info.mem_free_mb >= need_mb
    return info.mem_used_mb <= idle_mem_mb


def is_idle(info: GpuInfo, cfg: HuntConfig) -> bool:
    return passes(
        info,
        idle_mem_mb=cfg.idle_mem_mb,
        idle_util=cfg.idle_util,
        need_mb=cfg.mem_per_gpu_mb,
    )


def rank_candidates(ids: Iterable[int], prefer: Sequence[int]) -> list[int]:
    """GPUs in the preference list come first (in given order), the rest by ascending id."""
    order = {g: i for i, g in enumerate(prefer)}
    return sorted(set(ids), key=lambda g: (order.get(g, len(order)), g))


class AvailabilityTracker:
    """Keep a raw sliding window per GPU; occupied GPUs clear their history (must restabilize)."""

    def __init__(
        self,
        idle_mem_mb: int = 500,
        idle_util: int = 5,
        stable_rounds: int = 3,
    ) -> None:
        if stable_rounds < 1:
            raise ValueError("stable_rounds must be >= 1")
        self.idle_mem_mb = idle_mem_mb
        self.idle_util = idle_util
        self.stable_rounds = stable_rounds
        self.windows: dict[int, deque[GpuInfo]] = {}

    def _ok(self, info: GpuInfo, need_mb: int | None) -> bool:
        return passes(
            info,
            idle_mem_mb=self.idle_mem_mb,
            idle_util=self.idle_util,
            need_mb=need_mb,
        )

    def update(
        self,
        snap: dict[int, GpuInfo],
        occupied: Iterable[int] = (),
    ) -> None:
        occ = set(occupied)
        self.windows = {
            g: w for g, w in self.windows.items() if g in snap and g not in occ
        }
        for gid, info in snap.items():
            if gid in occ:
                continue
            w = self.windows.setdefault(gid, deque(maxlen=self.stable_rounds))
            w.append(info)

    def invalidate(self, gpus: Iterable[int]) -> None:
        """Drop history for GPUs whose state is no longer trustworthy (e.g. a lost claim)."""
        for g in gpus:
            self.windows.pop(g, None)

    def stable(self, mem_per_gpu_mb: int | None = None) -> set[int]:
        """GPUs that satisfied the idle conditions in all of the last stable_rounds rounds."""
        return {
            g
            for g, w in self.windows.items()
            if len(w) == self.stable_rounds
            and all(self._ok(s, mem_per_gpu_mb) for s in w)
        }


class Hunter:
    """Single-job hunt: block until enough stably idle GPUs are available."""

    def __init__(
        self,
        probe: Probe,
        cfg: HuntConfig,
        emit: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
        on_attempt: Callable[[bool, str], None] | None = None,
        tracker: AvailabilityTracker | None = None,
    ) -> None:
        self.probe = probe
        self.cfg = cfg
        self.emit = emit if emit is not None else print
        self.stop = stop_event if stop_event is not None else threading.Event()
        self.on_attempt = on_attempt
        # An explicit tracker lets callers hunt repeatedly without losing the
        # stability history between calls (used by eager, partial reservation).
        self.tracker = tracker

    def hunt(self) -> list[int] | None:
        """Block until enough stable idle GPUs are found and return their ids; None if aborted."""
        cfg = self.cfg
        tracker = self.tracker
        if tracker is None:
            tracker = AvailabilityTracker(cfg.idle_mem_mb, cfg.idle_util, cfg.stable_rounds)
        polls = 0
        last_status = ""
        err_streak = 0
        warned_refs = False
        checked_topo = False
        topo = probe_topology(self.probe)

        while not self.stop.is_set():
            try:
                snap = self.probe.snapshot()
                err_streak = 0
            except Exception as e:
                err_streak += 1
                if err_streak == 1 or err_streak % 12 == 0:
                    self.emit(f"warning: failed to read GPU state ({e}), retrying")
                if self.on_attempt is not None:
                    self.on_attempt(False, "")
                # Do not feed an empty snapshot into the tracker: a transient
                # NVML error must not reset every GPU's stability window.
                polls += 1
                if cfg.max_polls is not None and polls >= cfg.max_polls:
                    return None
                self.stop.wait(cfg.interval_s)
                continue

            tracker.update(snap)
            eligible = [g for g in sorted(snap) if cfg.allow is None or g in cfg.allow]

            if snap and not warned_refs:
                ghost = sorted((set(cfg.prefer) | set(cfg.allow or ())) - set(snap))
                if ghost:
                    self.emit(f"warning: configuration references nonexistent GPU ids {ghost}, ignored")
                warned_refs = True

            if snap and not checked_topo:
                if cfg.need + len(cfg.anchor) >= 2:
                    if cfg.topology in NEEDS_NVML_TOPOLOGY and topo is None:
                        raise TopologyError(
                            f"topology={cfg.topology!r} requested, but GPU topology "
                            "could not be queried via NVML"
                        )
                    if cfg.topology == "best" and topo is None:
                        self.emit(
                            "warning: GPU topology unavailable; falling back to "
                            "standard preference order"
                        )
                    if cfg.topology in HARD_TOPOLOGIES and not is_feasible(
                        eligible, cfg.need, policy=cfg.topology, topo=topo, anchor=cfg.anchor
                    ):
                        suffix = f" with held GPU(s) {list(cfg.anchor)}" if cfg.anchor else ""
                        raise TopologyError(
                            f"no {cfg.need} GPU(s) among {eligible} can satisfy "
                            f"topology={cfg.topology!r}{suffix}"
                        )
                checked_topo = True

            stable = tracker.stable(cfg.mem_per_gpu_mb)
            stable_eligible = [
                g for g in eligible if g in stable and g not in cfg.anchor
            ]
            chosen = select_gpus(
                stable_eligible,
                cfg.need,
                prefer=cfg.prefer,
                policy=cfg.topology,
                topo=topo,
                anchor=cfg.anchor,
            )
            if chosen:
                message = f"matched idle GPU(s) {chosen}"
                self.emit(message)
                if self.on_attempt is not None:
                    self.on_attempt(True, message)
                return chosen

            status = self._render(eligible, snap, tracker, cfg, stable_eligible)
            if status != last_status:
                self.emit(status)
                last_status = status

            if self.on_attempt is not None:
                self.on_attempt(False, "")

            polls += 1
            if cfg.max_polls is not None and polls >= cfg.max_polls:
                return None
            self.stop.wait(cfg.interval_s)
        return None

    @staticmethod
    def _render(
        eligible: Sequence[int],
        snap: dict[int, GpuInfo],
        tracker: AvailabilityTracker,
        cfg: HuntConfig,
        stable_eligible: Sequence[int] = (),
    ) -> str:
        segs = []
        for gid in eligible:
            w = tracker.windows.get(gid)
            streak = f"{sum(is_idle(s, cfg) for s in w)}/{len(w)}" if w else f"0/{cfg.stable_rounds}"
            state = "ok" if is_idle(snap[gid], cfg) else "--"
            info = snap[gid]
            segs.append(
                f"{gid}:{state}({streak},{info.mem_used_mb}MB,u{info.util_percent}%)"
            )
        body = " ".join(segs) if segs else "(no visible GPUs)"
        topo_note = ""
        if cfg.topology != "any":
            topo_note = f" topology={cfg.topology}"
        mismatch = ""
        if cfg.topology in HARD_TOPOLOGIES and len(stable_eligible) >= cfg.need:
            mismatch = (
                f" | {len(stable_eligible)} idle {list(stable_eligible)} "
                f"fail topology={cfg.topology}"
            )
        return (
            f"waiting | {body} | need {cfg.need} GPU(s){topo_note} "
            f"x {cfg.stable_rounds} stable rounds{mismatch}"
        )
