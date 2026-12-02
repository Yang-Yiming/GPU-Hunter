"""GPU state probing: talks to NVML directly (the library behind nvidia-smi), no text parsing."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from .topology import LinkInfo, LinkTier, Topology

try:
    import pynvml
except Exception:
    pynvml = None

log = logging.getLogger("gpu-hunter")


class ProbeError(RuntimeError):
    pass


class Probe(Protocol):
    def snapshot(self) -> dict[int, "GpuInfo"]: ...
    def topology(self) -> Topology | None: ...


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    mem_used_mb: int
    mem_total_mb: int
    util_percent: int
    # None means the process list could not be read; treat as "unknown/busy",
    # never as "no processes" (that would risk launching onto an occupied GPU).
    compute_pids: tuple[int, ...] | None

    @property
    def mem_free_mb(self) -> int:
        return self.mem_total_mb - self.mem_used_mb


def describe(info: GpuInfo) -> str:
    if info.compute_pids is None:
        pids = "?"
    else:
        pids = ",".join(str(p) for p in info.compute_pids) or "-"
    return (
        f"GPU{info.index}[{info.name}] "
        f"{info.mem_used_mb}/{info.mem_total_mb}MB util={info.util_percent}% pids={pids}"
    )


def _name_of(handle) -> str:
    try:
        n = pynvml.nvmlDeviceGetName(handle)
    except pynvml.NVMLError:
        return "unknown"
    return n.decode() if isinstance(n, bytes) else str(n)


def _compute_pids(handle) -> tuple[int, ...] | None:
    for attr in (
        "nvmlDeviceGetComputeRunningProcesses_v3",
        "nvmlDeviceGetComputeRunningProcesses_v2",
        "nvmlDeviceGetComputeRunningProcesses",
    ):
        fn = getattr(pynvml, attr, None)
        if fn is None:
            continue
        try:
            return tuple(int(p.pid) for p in fn(handle))
        except pynvml.NVMLError:
            continue
        except Exception:
            # A broken/old binding must not look like an idle card.
            continue
    return None


def _pci_bus_id(handle) -> str | None:
    try:
        info = pynvml.nvmlDeviceGetPciInfo(handle)
        raw = info.busId
        return (raw.decode() if isinstance(raw, bytes) else str(raw)).strip().lower()
    except Exception:
        return None


def _nvml_topo_tier(level: int) -> LinkTier:
    mapping = {
        getattr(pynvml, "NVML_TOPOLOGY_INTERNAL", 0): LinkTier.PIX,
        getattr(pynvml, "NVML_TOPOLOGY_SINGLE", 10): LinkTier.PIX,
        getattr(pynvml, "NVML_TOPOLOGY_MULTIPLE", 20): LinkTier.PXB,
        getattr(pynvml, "NVML_TOPOLOGY_HOSTBRIDGE", 30): LinkTier.PHB,
        getattr(pynvml, "NVML_TOPOLOGY_NODE", 40): LinkTier.NODE,
        getattr(pynvml, "NVML_TOPOLOGY_SYSTEM", 50): LinkTier.SYS,
    }
    return mapping.get(level, LinkTier.UNKNOWN)


def _probe_nvlinks(handles: list) -> dict[tuple[int, int], int]:
    """Return {(i, j): active_nvlink_count} for direct GPU-GPU and NVSwitch links."""
    counts: dict[tuple[int, int], int] = {}
    state_fn = getattr(pynvml, "nvmlDeviceGetNvLinkState", None)
    if state_fn is None:
        return counts
    remote_pci_fn = getattr(
        pynvml, "nvmlDeviceGetNvLinkRemotePciInfo_v2",
        getattr(pynvml, "nvmlDeviceGetNvLinkRemotePciInfo", None),
    )
    remote_type_fn = getattr(pynvml, "nvmlDeviceGetNvLinkRemoteDeviceType", None)
    switch_type = getattr(pynvml, "NVML_NVLINK_DEVICE_TYPE_SWITCH", None)
    active_val = getattr(pynvml, "NVML_FEATURE_ENABLED", 1)
    max_links = int(getattr(pynvml, "NVML_NVLINK_MAX_LINKS", 18))

    bus_to_idx: dict[str, int] = {}
    for i, h in enumerate(handles):
        bid = _pci_bus_id(h)
        if bid:
            bus_to_idx[bid] = i

    switch_links: dict[int, int] = {}
    directed: dict[tuple[int, int], int] = {}
    for i, h in enumerate(handles):
        for link in range(max_links):
            try:
                if state_fn(h, link) != active_val:
                    continue
            except Exception:
                break
            if remote_type_fn is not None and switch_type is not None:
                try:
                    if remote_type_fn(h, link) == switch_type:
                        switch_links[i] = switch_links.get(i, 0) + 1
                        continue
                except Exception:
                    pass
            if remote_pci_fn is not None:
                try:
                    rinfo = remote_pci_fn(h, link)
                    rbid = rinfo.busId
                    rbid = (rbid.decode() if isinstance(rbid, bytes) else str(rbid)).strip().lower()
                except Exception:
                    continue
                j = bus_to_idx.get(rbid)
                if j is not None and j != i:
                    directed[(i, j)] = directed.get((i, j), 0) + 1

    for (i, j), c in directed.items():
        key = (i, j) if i < j else (j, i)
        counts[key] = max(counts.get(key, 0), c)

    # GPUs attached to an NVSwitch are all-to-all NVLink-connected.
    sw_gpus = sorted(switch_links)
    for idx, i in enumerate(sw_gpus):
        for j in sw_gpus[idx + 1 :]:
            key = (i, j)
            counts[key] = max(counts.get(key, 0), min(switch_links[i], switch_links[j]))
    return counts


def _probe_p2p(h_a, h_b) -> bool:
    p2p_fn = getattr(pynvml, "nvmlDeviceGetP2PStatus", None)
    if p2p_fn is None:
        return False
    ok_val = getattr(pynvml, "NVML_P2P_STATUS_OK", 0)
    read_cap = getattr(pynvml, "NVML_P2P_CAPS_INDEX_READ", 0)
    write_cap = getattr(pynvml, "NVML_P2P_CAPS_INDEX_WRITE", 1)
    try:
        return (
            p2p_fn(h_a, h_b, read_cap) == ok_val
            and p2p_fn(h_a, h_b, write_cap) == ok_val
        )
    except Exception:
        return False


def _probe_topology(handles: list) -> Topology | None:
    """Query the static pairwise interconnect matrix once via NVML."""
    n = len(handles)
    if n == 0:
        return Topology(())
    if n == 1:
        return Topology((0,))
    ancestor_fn = getattr(pynvml, "nvmlDeviceGetTopologyCommonAncestor", None)
    nvlinks = _probe_nvlinks(handles)
    links: dict[tuple[int, int], LinkInfo] = {}
    known_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            nv_cnt = nvlinks.get((i, j), 0)
            tier = LinkTier.UNKNOWN
            if ancestor_fn is not None:
                try:
                    tier = _nvml_topo_tier(int(ancestor_fn(handles[i], handles[j])))
                except Exception:
                    tier = LinkTier.UNKNOWN
            if nv_cnt > 0:
                tier = LinkTier.NVLINK
            p2p = (nv_cnt > 0) or _probe_p2p(handles[i], handles[j])
            if tier != LinkTier.UNKNOWN or p2p:
                known_pairs += 1
            links[(i, j)] = LinkInfo(tier=tier, p2p=p2p, nvlink_count=nv_cnt)
    if known_pairs == 0:
        return None
    return Topology(range(n), links)


class NVMLProbe:
    """Each snapshot() call returns {gpu_index: GpuInfo}."""

    def __init__(self) -> None:
        if pynvml is None:
            raise ProbeError("missing dependency nvidia-ml-py: pip install nvidia-ml-py")
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as e:
            raise ProbeError(
                f"NVML initialization failed: {e} "
                "(driver not loaded or no NVIDIA device present?)"
            ) from e
        try:
            count = pynvml.nvmlDeviceGetCount()
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
        except pynvml.NVMLError as e:
            self.close()
            raise ProbeError(f"failed to enumerate GPUs: {e}") from e
        self._names = [_name_of(h) for h in self._handles]
        self._topology: Topology | None = _probe_topology(self._handles)
        self._warned: set[int] = set()

    def topology(self) -> Topology | None:
        return self._topology

    def snapshot(self) -> dict[int, GpuInfo]:
        out: dict[int, GpuInfo] = {}
        errors = 0
        for i, h in enumerate(self._handles):
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                used, total = int(mem.used), int(mem.total)
                try:
                    util = int(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
                except pynvml.NVMLError:
                    util = -1
            except pynvml.NVMLError as e:
                # Skip just this card instead of invalidating the whole machine.
                errors += 1
                if i not in self._warned:
                    self._warned.add(i)
                    log.warning("failed to read state of GPU%d: %s; skipping it", i, e)
                continue
            out[i] = GpuInfo(
                index=i,
                name=self._names[i],
                mem_used_mb=used // 1024**2,
                mem_total_mb=total // 1024**2,
                util_percent=util,
                compute_pids=_compute_pids(h),
            )
        if errors and not out:
            raise ProbeError("failed to read state of every GPU")
        return out

    def close(self) -> None:
        if pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass

    def __enter__(self) -> "NVMLProbe":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
