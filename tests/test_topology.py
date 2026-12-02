"""Tests for GPU topology model, subset selection, Hunter, Scheduler, Reserve, and CLI."""
import os
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import Collector, FakeProbe, cfg, gpu  # noqa: E402
from gpu_hunter.cli import build_parser, main as cli_main  # noqa: E402
from gpu_hunter.reserve import AcquireOptions, Supervisor, acquire, release  # noqa: E402
from gpu_hunter.scheduler import Scheduler  # noqa: E402
from gpu_hunter.spec import JobSpec, SpecError, WorkflowSpec, load_workflow  # noqa: E402
from gpu_hunter.topology import (  # noqa: E402
    LinkInfo,
    LinkTier,
    Topology,
    TopologyError,
    feasible_candidates,
    is_feasible,
    parse_topology,
    select_gpus,
    subset_satisfies,
)
from gpu_hunter.watcher import Hunter  # noqa: E402


def dual_socket_8gpu_topo(*, nvlink_pairs=(), p2p_pix=True) -> Topology:
    """Typical 8-GPU dual-socket PCIe server:
    - PIX pairs: (0,1), (2,3), (4,5), (6,7)
    - NUMA 0: {0,1,2,3} (PXB between 0-1 and 2-3)
    - NUMA 1: {4,5,6,7} (PXB between 4-5 and 6-7)
    - Cross-socket: SYS
    """
    nv = {tuple(sorted(p)) for p in nvlink_pairs}
    links = {}
    for i in range(8):
        for j in range(i + 1, 8):
            if (i, j) in nv:
                links[(i, j)] = LinkInfo(LinkTier.NVLINK, p2p=True, nvlink_count=4)
            elif i // 2 == j // 2:
                links[(i, j)] = LinkInfo(LinkTier.PIX, p2p=p2p_pix)
            elif i // 4 == j // 4:
                links[(i, j)] = LinkInfo(LinkTier.PXB, p2p=False)
            else:
                links[(i, j)] = LinkInfo(LinkTier.SYS, p2p=False)
    return Topology(range(8), links)


class TestTopologyCore(unittest.TestCase):
    def test_parse_topology(self):
        self.assertEqual(parse_topology(None), "any")
        self.assertEqual(parse_topology("PIX"), "pix")
        self.assertEqual(parse_topology("  node "), "numa")
        self.assertEqual(parse_topology("best"), "best")
        self.assertEqual(parse_topology("contiguous"), "contiguous")
        with self.assertRaises(TopologyError):
            parse_topology("infiniband")

    def test_format_matrix(self):
        topo = dual_socket_8gpu_topo(nvlink_pairs=[(0, 1)])
        text = topo.format_matrix()
        self.assertIn("GPU0", text)
        self.assertIn("NV4", text)
        self.assertIn("PIX", text)
        self.assertIn("SYS", text)
        self.assertIn("P2P pairs:", text)

    def test_pix_rejects_1_and_7_and_picks_pair(self):
        topo = dual_socket_8gpu_topo()
        self.assertEqual(select_gpus([1, 7], 2, policy="pix", topo=topo), [])
        self.assertEqual(select_gpus([0, 1, 7], 2, policy="pix", topo=topo), [0, 1])

    def test_numa_picks_same_socket_quad(self):
        topo = dual_socket_8gpu_topo()
        self.assertEqual(select_gpus([0, 1, 4, 5], 4, policy="numa", topo=topo), [])
        self.assertEqual(
            select_gpus([0, 1, 2, 3, 7], 4, policy="numa", topo=topo),
            [0, 1, 2, 3],
        )

    def test_nvlink_and_p2p(self):
        topo = dual_socket_8gpu_topo(nvlink_pairs=[(2, 3)], p2p_pix=False)
        self.assertEqual(select_gpus([0, 1, 2, 3], 2, policy="nvlink", topo=topo), [2, 3])
        self.assertEqual(select_gpus([0, 1], 2, policy="nvlink", topo=topo), [])
        # With p2p_pix=False, only NVLink pair supports P2P
        self.assertEqual(select_gpus([0, 1, 2, 3], 2, policy="p2p", topo=topo), [2, 3])

    def test_best_prefers_tightest_topology_over_prefer(self):
        topo = dual_socket_8gpu_topo()
        # Even if prefer=(7, 1), explicit 'best' picks PIX pair {0, 1} over SYS {1, 7},
        # then orders the chosen pair by prefer -> [1, 0]
        self.assertEqual(
            select_gpus([0, 1, 7], 2, prefer=(7, 1), policy="best", topo=topo),
            [1, 0],
        )
        # Among two equally tight PIX pairs, 'prefer' breaks the tie
        self.assertEqual(
            select_gpus([0, 1, 2, 3], 2, prefer=(3, 2), policy="best", topo=topo),
            [3, 2],
        )

    def test_hard_policy_respects_prefer_among_valid_subsets(self):
        topo = dual_socket_8gpu_topo()
        # Under hard 'numa', both {0,1} and {1,2} are valid; explicit prefer=(2,1) wins
        self.assertEqual(
            select_gpus([0, 1, 2, 3], 2, prefer=(2, 1), policy="numa", topo=topo),
            [2, 1],
        )
        # Without prefer, hard 'numa' still picks the tightest valid pair (PIX over PXB)
        self.assertEqual(
            select_gpus([0, 2, 3], 2, policy="numa", topo=topo),
            [2, 3],
        )

    def test_contiguous(self):
        self.assertEqual(select_gpus([0, 2, 3, 5], 2, policy="contiguous"), [2, 3])
        self.assertEqual(select_gpus([0, 2, 4], 2, policy="contiguous"), [])
        self.assertEqual(
            select_gpus([1, 2, 5], 2, policy="contiguous", anchor=[0]),
            [1, 2],
        )

    def test_fail_closed_vs_graceful_degradation_without_topo(self):
        self.assertEqual(select_gpus([0, 1], 2, policy="pix", topo=None), [])
        self.assertEqual(
            select_gpus([0, 1, 2], 2, prefer=(2, 0), policy="best", topo=None),
            [2, 0],
        )

    def test_feasible_candidates_for_eager(self):
        topo = dual_socket_8gpu_topo()
        # GPU 7 has no PIX partner in {0, 1, 7}
        self.assertEqual(
            feasible_candidates([0, 1, 7], 2, policy="pix", topo=topo),
            {0, 1},
        )
        # Once 1 is held, only 0 can complete a PIX pair
        self.assertEqual(
            feasible_candidates([0, 1, 2, 3, 7], 2, policy="pix", topo=topo, anchor=[1]),
            {0},
        )
        # Contiguous 3-card with 0 held: both 1 and 2 can extend toward {0, 1, 2}
        self.assertEqual(
            feasible_candidates([0, 1, 2, 5], 3, policy="contiguous", anchor=[0]),
            {1, 2},
        )
        self.assertTrue(subset_satisfies([0, 1, 2], "contiguous", None))
        self.assertFalse(is_feasible([0, 2, 4], 2, policy="contiguous"))


class TestHunterTopology(unittest.TestCase):
    def test_waits_past_non_pix_pair_then_matches_pix(self):
        topo = dual_socket_8gpu_topo()
        busy = lambda i: gpu(i, used=40000, util=80, pids=(100 + i,))
        # Frames 0-2: only 1 and 7 are idle (SYS, not PIX)
        frame_sys = {i: (gpu(i) if i in (1, 7) else busy(i)) for i in range(8)}
        # Frames 3+: GPU 0 also becomes idle -> {0, 1} is PIX
        frame_pix = {i: (gpu(i) if i in (0, 1, 7) else busy(i)) for i in range(8)}
        probe = FakeProbe([frame_sys, frame_sys, frame_sys, frame_pix, frame_pix], topo=topo)
        out = Collector()
        chosen = Hunter(
            probe,
            cfg(need=2, stable_rounds=2, topology="pix"),
            emit=out,
        ).hunt()
        self.assertEqual(chosen, [0, 1])
        self.assertTrue(any("fail topology=pix" in line for line in out))

    def test_fail_fast_impossible_topology(self):
        topo = dual_socket_8gpu_topo()  # no NVLink
        probe = FakeProbe([{i: gpu(i) for i in range(8)}], topo=topo)
        with self.assertRaises(TopologyError):
            Hunter(probe, cfg(need=2, topology="nvlink"), emit=Collector()).hunt()

    def test_fail_fast_missing_nvml_topology_for_hard_policy(self):
        probe = FakeProbe([{0: gpu(0), 1: gpu(1)}], topo=None)
        with self.assertRaises(TopologyError):
            Hunter(probe, cfg(need=2, topology="pix"), emit=Collector()).hunt()

    def test_soft_best_degrades_when_topo_missing(self):
        probe = FakeProbe([{0: gpu(0), 1: gpu(1)}], topo=None)
        out = Collector()
        chosen = Hunter(probe, cfg(need=2, topology="best"), emit=out).hunt()
        self.assertEqual(chosen, [0, 1])
        self.assertTrue(any("topology unavailable" in line for line in out))


class TestWorkflowAndSchedulerTopology(unittest.TestCase):
    def test_yaml_parses_topology_and_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "wf.yaml"
            p.write_text(textwrap.dedent("""\
                defaults:
                  topology: pix
                jobs:
                  - name: vllm
                    cmd: echo ok
                    gpu-num: 2
                  - name: train
                    cmd: echo ok
                    gpu-num: 4
                    topology: node
            """), encoding="utf-8")
            wf = load_workflow(p)
            self.assertEqual(wf.jobs[0].topology, "pix")
            self.assertEqual(wf.jobs[1].topology, "numa")

            bad = Path(td) / "bad.yaml"
            bad.write_text(textwrap.dedent("""\
                jobs:
                  - name: x
                    cmd: echo ok
                    topology: bogus
            """), encoding="utf-8")
            with self.assertRaises(SpecError):
                load_workflow(bad)

    def test_greedy_scheduler_skips_non_pix_and_launches_small_job(self):
        topo = dual_socket_8gpu_topo()
        busy = lambda i: gpu(i, used=40000, util=80, pids=(100 + i,))
        # Initially 1 and 7 are idle: big (2 GPU pix) cannot run, small (1 GPU) can run on 1 or 7
        f1 = {i: (gpu(i) if i in (1, 7) else busy(i)) for i in range(8)}
        # Later 2 and 3 become idle: big (2 GPU pix) can run on [2, 3]
        f2 = {i: (gpu(i) if i in (1, 2, 3, 7) else busy(i)) for i in range(8)}
        probe = FakeProbe([f1, f1, f1, f2, f2, f2], topo=topo)
        wf = WorkflowSpec(
            path=Path("wf.yaml"),
            schedule="greedy",
            interval_s=0.005,
            stable_rounds=2,
            grace_s=0.0,
            jobs=[
                JobSpec(
                    name="vllm",
                    cmd=[sys.executable, "-c", "import time; time.sleep(0.02)"],
                    gpu_num=2,
                    topology="pix",
                    passthrough_log=True,
                ),
                JobSpec(
                    name="small",
                    cmd=[sys.executable, "-c", "print('ok')"],
                    gpu_num=1,
                    prefer=(7,),
                    passthrough_log=True,
                ),
            ],
        )
        sched = Scheduler(
            probe, wf, emit=Collector(), verify_fn=lambda _p, _g: "ok", max_ticks=30
        )
        results = sched.run()
        by_name = {r.name: r for r in results}
        self.assertEqual(by_name["small"].gpus, (7,))
        self.assertEqual(by_name["vllm"].gpus, (2, 3))

    def test_scheduler_fail_fast_on_impossible_topology(self):
        topo = dual_socket_8gpu_topo()
        probe = FakeProbe([{i: gpu(i) for i in range(8)}], topo=topo)
        wf = WorkflowSpec(
            path=Path("wf.yaml"),
            interval_s=0.005,
            stable_rounds=1,
            jobs=[
                JobSpec(name="bad", cmd=["echo", "hi"], gpu_num=4, topology="pix"),
            ],
        )
        with self.assertRaises(TopologyError):
            Scheduler(probe, wf, emit=Collector(), max_ticks=5).run()


class _FakeHoldProbe:
    """Minimal probe for reserve tests: marks GPUs busy once a holder spawns on them."""

    def __init__(self, frames, topo=None):
        self._frames = list(frames)
        self._topo = topo
        self._held: dict[int, int] = {}
        self.calls = 0

    def mark_held(self, idx: int, mem_mb: int) -> None:
        self._held[idx] = mem_mb

    def snapshot(self):
        base = self._frames[min(self.calls, len(self._frames) - 1)]
        self.calls += 1
        out = {}
        for idx, info in base.items():
            if idx in self._held:
                out[idx] = gpu(idx, used=info.mem_used_mb + self._held[idx], util=0, pids=(9999,))
            else:
                out[idx] = info
        return out

    def topology(self):
        return self._topo


class TestReserveTopology(unittest.TestCase):
    def test_eager_reserve_anchors_to_pix_partner(self):
        topo = dual_socket_8gpu_topo()
        busy = lambda i: gpu(i, used=40000, util=80, pids=(100 + i,))
        # Frame 0-1: 7 is idle (isolated in allow={0,1,7}), then 1 is idle, then 0 is idle
        f_only_7 = {i: (gpu(i) if i == 7 else busy(i)) for i in range(8)}
        f_1_7 = {i: (gpu(i) if i in (1, 7) else busy(i)) for i in range(8)}
        f_0_1_7 = {i: (gpu(i) if i in (0, 1, 7) else busy(i)) for i in range(8)}
        probe = _FakeHoldProbe([f_only_7, f_only_7, f_1_7, f_1_7, f_0_1_7, f_0_1_7], topo=topo)

        def fake_hold_cmd(probe_ref):
            # A tiny python process that sleeps; we also hook _hold_one's probe view via _wait_hold
            return f"{sys.executable} -c 'import time; time.sleep(30)'"

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            os.environ, {"GPU_HUNTER_STATE_DIR": td}
        ):
            orig_launch = __import__("gpu_hunter.reserve", fromlist=["launch"]).launch

            def recording_launch(cmd, gpus, **kw):
                for g in gpus:
                    probe.mark_held(g, 1024)
                return orig_launch(cmd, gpus, **kw)

            opts = AcquireOptions(
                need=2,
                mem_mb=1024,
                eager=True,
                allow=frozenset({0, 1, 7}),
                topology="pix",
                interval_s=0.005,
                stable_rounds=2,
                hold_max_s=60.0,
                hold_cmd=fake_hold_cmd(probe),
                confirm_s=5.0,
            )
            with mock.patch("gpu_hunter.reserve.launch", side_effect=recording_launch):
                state = acquire(probe, opts, emit=Collector(), stop=threading.Event())
            try:
                self.assertEqual(sorted(state.gpu_ids), [0, 1])
            finally:
                release(probe, state, emit=Collector(), term_wait=2.0, free_wait=0.2)


class TestCLITopology(unittest.TestCase):
    def test_topo_alias_and_validation(self):
        parser = build_parser()
        ns = parser.parse_args(["--topo", "pix", "--gpu-num", "2"])
        self.assertEqual(ns.topology, "pix")
        ns2 = parser.parse_args(["--topology", "node"])
        self.assertEqual(ns2.topology, "numa")
        with self.assertRaises(SystemExit):
            parser.parse_args(["--topo", "invalid"])

    def test_show_topo_flag(self):
        topo = dual_socket_8gpu_topo()

        class _MockNVML:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return None

            def topology(self):
                return topo

        with mock.patch("gpu_hunter.probe.NVMLProbe", return_value=_MockNVML()):
            rc = cli_main(["--show-topo"])
        self.assertEqual(rc, 0)

        with self.assertRaises(SystemExit):
            cli_main(["--show-topo", "--", "echo", "hi"])


if __name__ == "__main__":
    unittest.main()
