"""Coefficient-level tests for ``core.collective_cost`` and the ``util`` layer.

Every cost in the model is ``t = n_α·α + n_β·M/BW``. Calling a function with
``(M=0, α=1, BW=1)`` returns ``n_α`` exactly and with ``(M=1, α=0, BW=1)``
returns ``n_β``, so each function is checked against the ``(n_α, n_β)`` pair
written in the specification (``documentation/modeling/00_summary.md`` §4-§7
lists them) at several group sizes, including ones that are not powers of two.
The expected values below are written out independently of the module.

Run from the repo root:

    .venv/bin/python -m unittest discover -s code/tests -v
"""

import dataclasses
import importlib.util
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import collective_cost as cc  # noqa: E402
from util import ETA_PROFILES, PRIMITIVES, Anchors, log_space, run_all, sweep, to_us  # noqa: E402
from util import style  # noqa: E402

GROUPS = (2, 3, 6, 72, 512)
SHAPES = ((3,), (7,), (5, 3), (16, 8, 4), (8, 8, 8), (2, 2, 2), (4, 1, 3))


def lg(n: int) -> int:
    """⌈log₂ n⌉ in integer arithmetic."""
    return (n - 1).bit_length()


def pair(fn, *group, **flags):
    """(n_α, n_β) of ``fn`` for the given group arguments."""
    return fn(0.0, *group, 1.0, 1.0, **flags), fn(1.0, *group, 0.0, 1.0, **flags)


class Close(unittest.TestCase):
    def close(self, got, want, msg=None):
        self.assertTrue(math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-15), msg or f"{got!r} != {want!r}")

    def pair_is(self, got, want, msg):
        self.close(got[0], want[0], f"n_α {msg}: {got[0]!r} != {want[0]!r}")
        self.close(got[1], want[1], f"n_β {msg}: {got[1]!r} != {want[1]!r}")


class StarCoefficients(Close):
    """01_collective_algorithms.md §3-§8 and App. A-B; 04_in_network_collectives.md §1."""

    def test_group_functions(self):
        table = {
            # name: (flags, n_α(G), n_β(G))
            "ring_broadcast": ({}, lambda g: g - 1, lambda g: g - 1),
            "ring_broadcast/p": ({"pipelined": True}, lambda g: g - 1, lambda g: 1),
            "tree_broadcast": ({}, lg, lg),
            "tree_broadcast/p": ({"pipelined": True}, lg, lambda g: 1),
            "ring_reduce": ({}, lambda g: g - 1, lambda g: g - 1),
            "ring_reduce/p": ({"pipelined": True}, lambda g: g - 1, lambda g: 1),
            "tree_reduce": ({}, lg, lg),
            "tree_reduce/p": ({"pipelined": True}, lg, lambda g: 1),
            "ring_all_reduce": ({}, lambda g: 2 * (g - 1), lambda g: 2 * (g - 1) / g),
            "tree_all_reduce": ({}, lambda g: 2 * lg(g), lambda g: 2 * lg(g)),
            "tree_all_reduce/p": ({"pipelined": True}, lambda g: 2 * lg(g), lambda g: 2),
            "tree_all_reduce/m": ({"multi_port": True}, lambda g: 2 * lg(g), lg),
            "tree_all_reduce/pm": ({"pipelined": True, "multi_port": True}, lambda g: 2 * lg(g), lambda g: 1),
            "rabenseifner_all_reduce": ({}, lambda g: 2 * lg(g), lambda g: 2 * (g - 1) / g),
            "ring_all_gather": ({}, lambda g: g - 1, lambda g: (g - 1) / g),
            "ring_reduce_scatter": ({}, lambda g: g - 1, lambda g: (g - 1) / g),
            "recursive_doubling_all_gather": ({}, lg, lambda g: (g - 1) / g),
            "recursive_halving_reduce_scatter": ({}, lg, lambda g: (g - 1) / g),
            "pat_all_gather": ({}, lg, lambda g: (g - 1) / g),
            "pat_reduce_scatter": ({}, lg, lambda g: (g - 1) / g),
            "inc_all_gather": ({}, lambda g: 2, lambda g: (g - 1) / g),
            "inc_reduce_scatter": ({}, lambda g: 2, lambda g: (g - 1) / g),
            "inc_a2a": ({}, lambda g: 2, lambda g: (g - 1) / g),
            "pairwise_a2a": ({}, lambda g: g - 1, lambda g: (g - 1) / g),
            "bruck_a2a": ({}, lg, lambda g: lg(g) / 2),
        }
        for name, (flags, n_alpha, n_beta) in table.items():
            fn = getattr(cc, name.split("/")[0])
            for g in GROUPS:
                self.pair_is(pair(fn, g, **flags), (n_alpha(g), n_beta(g)), f"{name} at G={g}")
            self.assertEqual(fn(1.0, 1, 1.0, 1.0, **flags), 0.0, f"{name} at G=1")

    def test_every_function_rejects_a_dead_link(self):
        import inspect
        skip = {"apply_eta", "realistic_cost", "canonical_anchors"}
        for name, fn in vars(cc).items():
            if name.startswith("_") or name in skip or not inspect.isfunction(fn):
                continue
            params = list(inspect.signature(fn).parameters)
            dead = [p for p in params if p.endswith("bw_Bps")]
            if not dead:
                continue                                   # the hierarchical helpers take per-tier values
            args = {"M": 1.0, "G": 8, "dims": (4, 2), "alpha_s": 1.0, "S": 1.0, "wired": 2,
                    "t_reconf_s": 0.0, "algorithm": "recursive_doubling_all_gather", "ports": 4}
            for p in dead:                                 # each bandwidth argument in turn
                call = dict(args, **{q: 1.0 for q in dead})
                fn(*[call[q] for q in params if q in call])
                call[p] = 0.0
                with self.assertRaises(ValueError, msg=f"{name}({p}=0)"):
                    fn(*[call[q] for q in params if q in call])

    def test_groupless_functions(self):
        self.pair_is((cc.p2p_hop(0.0, 1.0, 1.0), cc.p2p_hop(1.0, 0.0, 1.0)), (1, 1), "p2p_hop")
        for fn in (cc.inc_broadcast, cc.inc_reduce, cc.inc_all_reduce):
            self.pair_is((fn(0.0, 1.0, 1.0), fn(1.0, 0.0, 1.0)), (2, 1), fn.__name__)

    def test_all_reduce_is_reduce_scatter_plus_all_gather(self):
        m, a, bw = 16e6, 0.5e-6, 900e9
        for g in GROUPS:
            self.close(cc.ring_all_reduce(m, g, a, bw), cc.ring_reduce_scatter(m, g, a, bw) + cc.ring_all_gather(m, g, a, bw))
            self.close(cc.rabenseifner_all_reduce(m, g, a, bw),
                       cc.recursive_halving_reduce_scatter(m, g, a, bw) + cc.recursive_doubling_all_gather(m, g, a, bw))

    def test_ring_relay_busiest_link(self):
        """01 §7.1: with antipodal chunks split both ways the busiest link carries (G/8)·M."""
        def busiest(n):
            load = [0.0] * (2 * n)                       # [rightward links | leftward links]
            for s in range(n):
                for r in range(1, n):
                    if 2 * r < n:
                        ways = [(1.0, +1, r)]
                    elif 2 * r > n:
                        ways = [(1.0, -1, n - r)]
                    else:
                        ways = [(0.5, +1, r), (0.5, -1, r)]
                    for w, sign, hops in ways:
                        for h in range(hops):
                            node = (s + sign * h) % n
                            load[node if sign > 0 else n + node] += w
            return max(load) / n                         # chunks of size M/n
        for n in (4, 8, 16, 64):
            self.close(cc.ring_relay_a2a(1.0, n, 0.0, 1.0), busiest(n))
            self.close(cc.ring_relay_a2a(0.0, n, 1.0, 1.0), n // 2)
        self.close(cc.ring_relay_a2a(1.0, 2, 0.0, 1.0), 0.5)   # one link, M/2 each way
        self.close(cc.ring_relay_a2a(0.0, 7, 1.0, 1.0), 3)


class TorusCoefficients(Close):
    """02_topology_mapping.md §3.2-§3.6 and §4.2."""

    def test_dimension_decomposed_rings(self):
        for dims in SHAPES:
            n = math.prod(dims)
            hops = sum(d - 1 for d in dims)
            self.pair_is(pair(cc.torus_all_reduce, dims), (2 * hops, 2 * (n - 1) / n), f"torus_all_reduce {dims}")
            self.pair_is(pair(cc.torus_all_gather, dims), (hops, (n - 1) / n), f"torus_all_gather {dims}")
            self.pair_is(pair(cc.torus_reduce_scatter, dims), (hops, (n - 1) / n), f"torus_reduce_scatter {dims}")

    def test_all_to_all(self):
        for dims in SHAPES:
            torus = max(d / 8 if d >= 3 else d / 4 for d in dims if d > 1)   # a size-2 dimension has no wraparound link
            self.pair_is(pair(cc.torus_a2a, dims), (sum(d // 2 for d in dims), torus), f"torus_a2a {dims}")
            self.pair_is(pair(cc.torus_a2a, dims, wraparound=False),
                         (sum(d - 1 for d in dims), max(dims) / 4), f"mesh a2a {dims}")

    def test_broadcast_and_reduce(self):
        for fn in (cc.torus_broadcast, cc.torus_reduce):
            for dims in SHAPES:
                ring, line = sum(d // 2 for d in dims), sum(d - 1 for d in dims)
                self.pair_is(pair(fn, dims), (ring, ring), f"{fn.__name__} {dims}")
                self.pair_is(pair(fn, dims, pipelined=True), (ring, 1), f"{fn.__name__} pipelined {dims}")
                self.pair_is(pair(fn, dims, wraparound=False), (line, line), f"{fn.__name__} mesh {dims}")
                self.pair_is(pair(fn, dims, wraparound=False, pipelined=True), (line, 1), f"{fn.__name__} mesh pipelined {dims}")

    def test_one_dimension_is_a_ring(self):
        m, a, bw = 16e6, 0.5e-6, 900e9
        for g in (3, 6, 72):
            self.close(cc.torus_all_reduce(m, (g,), a, bw), cc.ring_all_reduce(m, g, a, bw))
            self.close(cc.torus_all_gather(m, (g,), a, bw), cc.ring_all_gather(m, g, a, bw))


class NoOpGroups(unittest.TestCase):
    """A group of one rank (or none) exchanges nothing."""

    def test_torus_and_hierarchy(self):
        for dims in ((), (1,), (1, 1, 1)):
            for fn in (cc.torus_all_reduce, cc.torus_all_gather, cc.torus_reduce_scatter, cc.torus_a2a,
                       cc.torus_broadcast, cc.torus_reduce):
                self.assertEqual(fn(1.0, dims, 1.0, 1.0), 0.0, f"{fn.__name__} {dims}")
        for fn in (cc.hierarchical_all_reduce_ring_ring, cc.hierarchical_all_gather_ring_ring,
                   cc.hierarchical_reduce_scatter_ring_ring):
            for n in (0, 1):
                self.assertEqual(fn(1.0, n, 1, 1.0, 1.0, 1.0, 1.0), 0.0, fn.__name__)
            for bad in (0.5, -4, float("inf")):
                with self.assertRaises(ValueError):
                    fn(1.0, bad, 1, 1.0, 1.0, 1.0, 1.0)

    def test_non_finite_sizes_are_value_errors(self):
        inf, nan = float("inf"), float("nan")
        for call in (lambda: cc.ring_all_reduce(1.0, inf, 1.0, 1.0), lambda: cc.ring_all_reduce(1.0, nan, 1.0, 1.0),
                     lambda: cc.torus_all_reduce(1.0, (inf, 2), 1.0, 1.0), lambda: cc.apply_eta(1.0, 1.0, 0.0, 1.0)):
            with self.assertRaises(ValueError):
                call()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "array payloads need numpy")
    def test_array_payloads(self):
        import numpy as np
        m = np.array([0.0, 1.0, 2.0])
        got = cc.ring_all_reduce(m, 4, 1.0, 1.0)
        self.assertEqual(got.tolist(), [6.0, 7.5, 9.0])                    # 2(N-1) + 2(N-1)/N · M
        self.assertEqual(cc.torus_all_reduce(1.0, np.array([8, 8, 8]), 1.0, 1.0), cc.torus_all_reduce(1.0, (8, 8, 8), 1.0, 1.0))
        with self.assertRaises(ValueError):
            cc.ring_all_reduce(np.array([1.0, -1.0]), 4, 1.0, 1.0)


class HierarchyCoefficients(Close):
    """03_hierarchical_topologies.md §2.1."""

    TIERS = (0.5e-6, 900e9, 2e-6, 100e9)

    def test_closed_forms(self):
        m = 16e6
        ai, bi, ao, bo = self.TIERS
        for n, l in ((144, 2), (512, 8), (512, 64), (288, 4), (12, 3)):
            alpha = (n // l - 1) * ai + (l - 1) * ao
            bw = (n - l) / n * m / bi + (l - 1) / n * m / bo
            self.close(cc.hierarchical_all_reduce_ring_ring(m, n, l, *self.TIERS), 2 * (alpha + bw))
            self.close(cc.hierarchical_all_gather_ring_ring(m, n, l, *self.TIERS), alpha + bw)
            self.close(cc.hierarchical_reduce_scatter_ring_ring(m, n, l, *self.TIERS), alpha + bw)

    def test_one_pod_and_one_rank_per_pod(self):
        m, n = 16e6, 512
        ai, bi, ao, bo = self.TIERS
        for hier, flat in ((cc.hierarchical_all_reduce_ring_ring, cc.ring_all_reduce),
                           (cc.hierarchical_all_gather_ring_ring, cc.ring_all_gather),
                           (cc.hierarchical_reduce_scatter_ring_ring, cc.ring_reduce_scatter)):
            self.close(hier(m, n, 1, *self.TIERS), flat(m, n, ai, bi))      # one pod: the inner tier only
            self.close(hier(m, n, n, *self.TIERS), flat(m, n, ao, bo))      # one rank per pod: the outer tier only

    def test_invalid_pod_count(self):
        for hier in (cc.hierarchical_all_reduce_ring_ring, cc.hierarchical_all_gather_ring_ring,
                     cc.hierarchical_reduce_scatter_ring_ring):
            for bad in (7, 0, -2, 1024):
                with self.assertRaises(ValueError):
                    hier(16e6, 512, bad, *self.TIERS)

    def test_generic_composers_add_their_phases(self):
        self.assertEqual(cc.hierarchical_all_reduce(1.0, 2.0, 4.0), 7.0)
        self.assertEqual(cc.hierarchical_all_gather(1.0, 2.0), 3.0)
        self.assertEqual(cc.hierarchical_reduce_scatter(1.0, 2.0), 3.0)


class Contention(Close):
    """05_contention_and_congestion.md §4: t = η_α·n_α·α + n_β·M/(η_β·BW)."""

    def test_realistic_cost_scales_each_term(self):
        m, g, a, bw = 16e6, 72, 0.5e-6, 900e9
        for fn, n_alpha, n_beta in ((cc.ring_all_reduce, 2 * 71, 2 * 71 / 72), (cc.pairwise_a2a, 71, 71 / 72)):
            got = cc.realistic_cost(fn, m, g, a, bw, eta_alpha=1.2, eta_beta=0.6)
            self.close(got, 1.2 * n_alpha * a + n_beta * m / (0.6 * bw))
        got = cc.realistic_cost(cc.torus_a2a, m, (8, 4), a, bw, False, eta_alpha=1.1, eta_beta=0.5)
        self.close(got, 1.1 * 10 * a + 2 * m / (0.5 * bw))
        self.assertEqual(cc.apply_eta(2.0, 10.0, 1.5, 0.5), (3.0, 5.0))


class PinnedAnchors(unittest.TestCase):
    """The seven regression anchors, with the values and the tolerance written here and not read from the module."""

    TARGETS_US = (546.49, 44.56, 18.78, 56.49, 35.19, 53.44, 84.34)

    def test_values(self):
        got = [value for _label, value, _target in cc.canonical_anchors()]
        self.assertEqual(len(got), len(self.TARGETS_US))
        for value, target in zip(got, self.TARGETS_US):
            self.assertAlmostEqual(value, target, delta=0.005)

    def test_module_targets_and_tolerance(self):
        self.assertEqual(tuple(target for _l, _v, target in cc.canonical_anchors()), self.TARGETS_US)
        self.assertEqual(cc.ANCHOR_TOLERANCE_US, 0.005)


class CircuitSwitching(Close):
    """06_optical_circuit_switching.md: circuits as links, direct exchange, rewiring."""

    def test_direct_exchange_coefficients(self):
        one_step = (cc.direct_exchange_reduce_scatter, cc.direct_exchange_all_gather, cc.direct_exchange_a2a)
        two_step = (cc.direct_exchange_broadcast, cc.direct_exchange_reduce)
        for g in GROUPS:
            for fn in one_step:
                self.pair_is(pair(fn, g), (1, 1 / g), f"{fn.__name__} at G={g}")
            self.pair_is(pair(cc.direct_exchange_all_reduce, g), (2, 2 / g), f"all-reduce at G={g}")
            for fn in two_step:                              # G pieces: the root keeps one and sends it in step 2
                want = (1, 1) if g == 2 else (2, 2 / g)
                self.pair_is(pair(fn, g), want, f"{fn.__name__} at G={g}")
        for fn in one_step + two_step + (cc.direct_exchange_all_reduce,):
            self.assertEqual(fn(1.0, 1, 1.0, 1.0), 0.0, fn.__name__)
        for fn in two_step:                                  # forwarding while receiving: the steps overlap
            for g in GROUPS:
                want = (1, 1) if g == 2 else (2, 1 / (g - 1))
                self.pair_is(pair(fn, g, pipelined=True), want, f"{fn.__name__} pipelined at G={g}")

    def test_even_spread_recovers_the_whole_budget(self):
        # p = G − 1 ports of rate b, one circuit per peer: budget B = (G − 1)·b.
        M, alpha, b = 3.0e6, 2.0e-6, 25.0e9
        for g in (2, 3, 6, 9):
            pair_bw = cc.circuit_bw(g - 1, b, wired=g - 1)
            self.close(pair_bw, b)
            B = (g - 1) * b
            self.close(cc.direct_exchange_all_reduce(M, g, alpha, pair_bw), 2 * alpha + 2 * (g - 1) / g * M / B)
            self.close(cc.direct_exchange_a2a(M, g, alpha, pair_bw), alpha + (g - 1) / g * M / B)
            if g > 2:
                self.close(cc.direct_exchange_broadcast(M, g, alpha, pair_bw), 2 * alpha + 2 * (g - 1) / g * M / B)
                self.close(cc.direct_exchange_reduce(M, g, alpha, pair_bw, pipelined=True), 2 * alpha + M / B)

    def test_mesh_broadcast_schedule_delivers_every_piece(self):
        """§2.3: G pieces; step 1 root -> peer j: piece j; step 2 peers exchange and the root sends piece 0.
        No circuit carries more than one piece per direction in a step."""
        for g in (3, 4, 7, 12):
            held = {r: set() for r in range(g)}
            held[0] = set(range(g))
            steps = [[(0, j, j) for j in range(1, g)],
                     [(i, j, i) for i in range(1, g) for j in range(1, g) if i != j] + [(0, j, 0) for j in range(1, g)]]
            for sends in steps:
                self.assertEqual(len({(a, b) for a, b, _ in sends}), len(sends), "one piece per directed pair")
                for a, _b, piece in sends:
                    self.assertIn(piece, held[a])
                for _a, b, piece in sends:
                    held[b] = held[b] | {piece}
            self.assertTrue(all(h == set(range(g)) for h in held.values()), g)
            # reduce, the time reverse: piece j of every vector goes to rank j, then rank j sends its sum to the root
            summed = {r: {(r, r)} for r in range(g)}         # (piece, contributor) pairs held reduced at rank r
            first = [(i, j, j) for i in range(g) for j in range(g) if i != j]
            self.assertEqual(len({(a, b) for a, b, _ in first}), len(first), "one piece per directed pair")
            for i, j, piece in first:
                summed[j] = summed[j] | {(piece, i)}
            at_root = set(summed[0])
            for j in range(1, g):                            # second step: one piece per peer, to the root
                self.assertEqual(summed[j], {(j, i) for i in range(g)})
                at_root |= summed[j]
            self.assertEqual(at_root, {(piece, i) for piece in range(g) for i in range(g)})
            # the cost charged is two steps of one piece per pair
            self.pair_is(pair(cc.direct_exchange_broadcast, g), (2, 2 / g), f"broadcast at G={g}")
            self.pair_is(pair(cc.direct_exchange_reduce, g), (2, 2 / g), f"reduce at G={g}")

    def test_two_way_ring(self):
        fns = (cc.two_way_ring_reduce_scatter, cc.two_way_ring_all_gather)
        for g in GROUPS:
            for fn in fns:
                self.pair_is(pair(fn, g), (g // 2, (g - 1) / g), f"{fn.__name__} at G={g}")
            self.pair_is(pair(cc.two_way_ring_all_reduce, g), (2 * (g // 2), 2 * (g - 1) / g), f"all-reduce at G={g}")
        M, alpha, B = 16.0e6, 2.0e-6, 800.0e9
        for g in GROUPS:
            self.close(cc.two_way_ring_all_reduce(M, g, alpha, B),
                       cc.two_way_ring_reduce_scatter(M, g, alpha, B) + cc.two_way_ring_all_gather(M, g, alpha, B))
            # the one-way ring's bytes at the whole budget, in about half the steps
            self.close(cc.two_way_ring_all_reduce(M, g, 0.0, B), cc.ring_all_reduce(M, g, 0.0, B))
            self.assertLessEqual(cc.two_way_ring_all_reduce(M, g, alpha, B), cc.ring_all_reduce(M, g, alpha, B))
        for fn in fns + (cc.two_way_ring_all_reduce,):
            self.assertEqual(fn(1.0, 1, 1.0, 1.0), 0.0, fn.__name__)

    def test_two_way_ring_schedule(self):
        """§2.2, by simulation: shard j's partial sums converge on rank j along two arcs. Checks that every
        contribution arrives once, that a rank sends one message per direction per step, and the byte count."""
        from fractions import Fraction as F
        for g in list(range(2, 20)) + [64, 65]:
            hops = g // 2
            got = {j: [{j}, {j}] for j in range(g)}          # contributors to each half of shard j at rank j
            sent = {}                                        # (step, rank, direction) -> shards on that link
            for j in range(g):
                for d in (1, -1):
                    start = (j - d * hops) % g
                    if g % 2 == 0:                           # the opposite rank gives one half to each arc
                        part = [{start}, set()] if d == 1 else [set(), {start}]
                        size = F(1, 2)
                    else:
                        part, size = [{start}, {start}], F(1)
                    r = start
                    for step in range(1, hops + 1):
                        self.assertNotIn((step, r, d), sent)
                        sent[(step, r, d)] = size
                        r = (r + d) % g
                        if r != j:
                            part = [part[0] | {r}, part[1] | {r}]
                            size = F(1)
                    for h in (0, 1):
                        self.assertFalse(got[j][h] & part[h])
                        got[j][h] = got[j][h] | part[h]
            self.assertTrue(all(h == set(range(g)) for halves in got.values() for h in halves), g)
            per_step = [max(v for (st, _r, _d), v in sent.items() if st == step) for step in range(1, hops + 1)]
            # each step moves its largest message at B/2 per direction: sum · (M/G) / (B/2), in units of M/B
            self.assertEqual(sum(per_step) * 2 / F(g), F(g - 1, g), g)
            self.pair_is(pair(cc.two_way_ring_reduce_scatter, g), (hops, (g - 1) / g), f"G={g}")

    def test_two_way_torus(self):
        fns = (cc.two_way_torus_reduce_scatter, cc.two_way_torus_all_gather)
        for dims in SHAPES + ((8, 8), (4, 4, 4), (2,), (1, 1, 5)):
            n, hops = math.prod(dims), sum(d // 2 for d in dims)
            for fn in fns:
                self.pair_is(pair(fn, dims), (hops, (n - 1) / n), f"{fn.__name__} {dims}")
            self.pair_is(pair(cc.two_way_torus_all_reduce, dims), (2 * hops, 2 * (n - 1) / n), f"all-reduce {dims}")
        M, alpha, b = 16.0e6, 2.0e-6, 100.0e9
        for g in GROUPS:                                 # one dimension is the two-way ring
            self.close(cc.two_way_torus_all_reduce(M, (g,), alpha, b), cc.two_way_ring_all_reduce(M, g, alpha, b))
            self.close(cc.two_way_torus_all_gather(M, (g,), alpha, b), cc.two_way_ring_all_gather(M, g, alpha, b))
            self.close(cc.two_way_torus_reduce_scatter(M, (g,), alpha, b),
                       cc.two_way_ring_reduce_scatter(M, g, alpha, b))
        for dims in SHAPES:                              # the two-way ring applied to each dimension in turn
            t, payload = 0.0, M
            for d in dims:
                t += cc.two_way_ring_reduce_scatter(payload, d, alpha, b)
                payload /= d
            self.close(cc.two_way_torus_reduce_scatter(M, dims, alpha, b), t, dims)
            # the same wiring driven one way: half the rate, and never fewer steps
            self.assertLess(cc.two_way_torus_all_reduce(M, dims, alpha, 2 * b), cc.torus_all_reduce(M, dims, alpha, b))
        for fn in fns + (cc.two_way_torus_all_reduce,):
            for dims in ((), (1,), (1, 1)):
                self.assertEqual(fn(1.0, dims, 1.0, 1.0), 0.0, f"{fn.__name__} {dims}")
            for bad in ((M, (4, 2.5), alpha, b), (M, (4, 0), alpha, b), (-1.0, (4, 4), alpha, b),
                        (M, (4, 4), -1.0, b), (M, (4, 4), alpha, 0.0), (math.nan, (4, 4), alpha, b)):
                with self.assertRaises(ValueError, msg=f"{fn.__name__} {bad}"):
                    fn(*bad)

    def test_two_way_torus_schedule(self):
        """§2.2, by simulation on numbers: reduce the dimensions one after another, every ring both ways."""
        import itertools
        from fractions import Fraction as F
        for dims in ((3, 3), (4, 4), (2, 3), (5, 2, 3), (4, 3, 2)):
            n = math.prod(dims)
            ranks = list(itertools.product(*map(range, dims)))
            # held[r][shard] = the two halves of rank r's running sum; rank r starts with its own distinct numbers
            held = {r: {q: [1 << i, 1 << i] for q in ranks} for i, r in enumerate(ranks)}
            steps, rate_time = 0, F(0)                   # time in units of M/BW_dim, half of it for each direction
            for axis, d in enumerate(dims):
                hops = d // 2
                moving = {}
                for step in range(1, hops + 1):
                    load = {}
                    arrived = {}
                    for r in ranks:
                        for way in (1, -1):
                            j = (r[axis] + way * (hops - step + 1)) % d       # the coordinate whose shards r forwards
                            nxt = r[:axis] + ((r[axis] + way) % d,) + r[axis + 1:]
                            for q in [q for q in held[r] if q[axis] == j]:
                                mine = list(held[r][q])
                                if step == 1 and d % 2 == 0:                  # opposite rank: half its shard each way
                                    mine[0 if way == 1 else 1] = 0
                                    size = F(1, 2 * n)
                                else:
                                    size = F(1, n)
                                got = moving.get((r, way, q), [0, 0])
                                out = [mine[0] + got[0], mine[1] + got[1]]
                                load[(r, way)] = load.get((r, way), F(0)) + size
                                arrived[(nxt, way, q)] = out
                    moving = arrived
                    steps += 1
                    rate_time += max(load.values()) * 2
                for r in ranks:                          # the last step ends at the destination
                    mine = {}
                    for q, own in held[r].items():
                        if q[axis] == r[axis]:
                            a, z = moving[(r, 1, q)], moving[(r, -1, q)]
                            mine[q] = [own[0] + a[0] + z[0], own[1] + a[1] + z[1]]
                    held[r] = mine
            for r in ranks:                              # every contribution exactly once, on the owner only
                self.assertEqual(held[r], {r: [2 ** n - 1, 2 ** n - 1]}, (dims, r))
            self.pair_is(pair(cc.two_way_torus_reduce_scatter, dims), (steps, float(rate_time)), dims)

    def test_split_vector_keeps_every_dimension_busy(self):
        """§2.2: D parts, part q starting on dimension q, over D equal dimensions."""
        M, a, bw = 16.0e6, 2.0e-6, 100.0e9
        for d, D in ((8, 2), (4, 3), (3, 3), (5, 2)):
            total, left = 0.0, [M / D] * D
            for phase in range(D):
                used = [(q + phase) % D for q in range(D)]
                self.assertEqual(sorted(used), list(range(D)))          # one part on each dimension's circuits
                times = [cc.two_way_ring_reduce_scatter(m, d, a, bw) for m in left]
                self.close(min(times), max(times))                      # and all of them finish together
                total += max(times)
                left = [m / d for m in left]
            self.close(cc.two_way_torus_reduce_scatter(M / D, (d,) * D, a, bw), total, (d, D))
            n = d ** D                                                  # BW term: the whole budget D · BW_dim
            self.close(total, D * (d // 2) * a + (n - 1) / n * M / (D * bw), (d, D))

    def test_worked_comparison_table(self):
        """§2.6 and §4.6: the printed microseconds, with one latency per step and with one per partner served."""
        G, p, a, b, us = 64, 8, 2.0e-6, 100.0e9, 1e6
        bw = lambda wired, used=1: cc.circuit_bw(p, b, wired, used)
        rows = [  # cost at M, steps, partners a rank sends to in each step, (16 MB, 1 GB) and the same per partner
            (lambda M: cc.two_way_ring_all_reduce(M, G, a, bw(2, 2)), 64, 2, (167.4, 2588.9), (295.4, 2716.9)),
            (lambda M: cc.ring_all_reduce(M, G, a, bw(2)), 126, 1, (330.8, 5173.9), (330.8, 5173.9)),
            (lambda M: cc.two_way_torus_all_reduce(M, (8, 8), a, bw(4, 2)), 16, 2, (110.8, 4953.9), (142.8, 4985.9)),
            (lambda M: cc.torus_all_reduce(M, (8, 8), a, bw(4)), 28, 1, (213.5, 9899.7), (213.5, 9899.7)),
            (lambda M: cc.two_way_torus_all_reduce(M, (4, 4, 4), a, bw(6, 2)), 12, 2, (181.5, 9867.7), (205.5, 9891.7)),
            (lambda M: cc.torus_all_reduce(M, (4, 4, 4), a, bw(6)), 18, 1, (351.0, 19723.5), (351.0, 19723.5)),
            (lambda M: cc.rabenseifner_all_reduce(M, G, a, bw(6)), 12, 1, (339.0, 19711.5), (339.0, 19711.5)),
            (lambda M: cc.direct_exchange_all_reduce(M, G, a, b), 2, 63, (9.0, 316.5), (257.0, 564.5)),
            (lambda M: cc.ring_relay_a2a(M, G, a, bw(2)), 32, 2, (384.0, 20064.0), (448.0, 20128.0)),
            (lambda M: cc.torus_a2a(M, (4, 4, 4), a, bw(6)), 6, 6, (92.0, 5012.0), (152.0, 5072.0)),
            (lambda M: cc.direct_exchange_a2a(M, G, a, b), 1, 63, (4.5, 158.2), (128.5, 282.2)),
        ]
        for i, (cost, steps, partners, one, each) in enumerate(rows):
            self.close(cost(0.0), steps * a, f"row {i}")
            for M, t_one, t_each in zip((16.0e6, 1.0e9), one, each):
                self.assertAlmostEqual(cost(M) * us, t_one, delta=0.0501, msg=f"row {i}")
                self.assertAlmostEqual((cost(M) + steps * (partners - 1) * a) * us, t_each, delta=0.0501, msg=f"row {i}")
        # break-even dark times against the ring and against the 8 × 8 torus, both driven both ways
        ring, torus = (rows[0][0](16.0e6), rows[2][0](16.0e6))
        stacked = cc.rewired_cost("rabenseifner_all_reduce", 16.0e6, G, a, b, p, 0.0, 8)
        self.assertAlmostEqual(cc.reconfiguration_break_even(ring, stacked, 10) * us, 10.4, delta=0.05)
        self.assertAlmostEqual(cc.reconfiguration_break_even(torus, stacked, 10) * us, 4.7, delta=0.05)
        # the split schedule of §2.2: each half of the vector starts on its own dimension
        split = lambda M: cc.two_way_torus_all_reduce(M / 2, (8, 8), a, bw(4, 2))
        self.assertAlmostEqual(split(16.0e6) * us, 71.4, delta=0.05)
        self.assertAlmostEqual(split(1.0e9) * us, 2492.9, delta=0.05)
        # ... and with one latency for each of the four partners a rank sends to in every step
        self.assertAlmostEqual((split(16.0e6) + 48 * a) * us, 167.4, delta=0.05)
        self.assertLess(split(1.0e9) + 48 * a, rows[0][0](1.0e9) + 64 * a)
        self.assertAlmostEqual((torus + 16 * a) * us, 142.8, delta=0.0501)
        for M in (1.0, 16.0e6, 1.0e9):
            zero = cc.rewired_cost("rabenseifner_all_reduce", M, G, a, b, p, 0.0, 8)
            self.assertAlmostEqual(cc.reconfiguration_break_even(split(M), zero, 10) / a, 0.4, places=9)
        # §4.6, one latency per partner served: 63 peers per pass of the rotating exchange, one per Rabenseifner step
        self.assertAlmostEqual((ring + 64 * a - stacked) / 10 * us, 23.2, delta=0.05)
        self.assertAlmostEqual((torus + 16 * a - stacked) / 10 * us, 7.9, delta=0.05)
        serial = (63 - cc.exchange_rounds(G, p)) * a
        self.assertAlmostEqual(serial * us, 110.0, places=9)
        rot = lambda M, passes: cc.rotating_exchange(M, G, a, b, p, 0.0, passes=passes) + passes * serial
        self.assertAlmostEqual((ring + 64 * a - rot(16.0e6, 2)) / 14 * us, 0.2, delta=0.05)
        for M, want in ((16.0e6, 0.9), (1.0e9, 528.0)):
            self.assertAlmostEqual((rows[9][0](M) + 30 * a - rot(M, 1)) / 7 * us, want, delta=0.05)

    def test_swapping_two_blocks(self):
        """§3.3: write S out and read S in, against re-pointing the circuits."""
        a, bw, t_r = 2.0e-6, 100.0e9, 10.0e-3
        copy = lambda S: 2 * cc.p2p_hop(S, a, bw)
        self.assertAlmostEqual(copy(8.0e9) * 1e3, 160.0, delta=0.05)
        self.assertAlmostEqual(cc.attach_time(8.0e9, a, bw, t_r, read_fraction=0.25) * 1e3, 30.0, delta=0.05)
        self.assertAlmostEqual(cc.p2p_hop(8.0e9, a, bw) * 1e3, 80.0, delta=0.05)     # nothing to write out
        for f, size in ((0.0, 0.5e9), (0.25, 4e9 / 7), (1.0, 1.0e9)):
            exact = (t_r - a) * bw / (2 - f)
            self.assertLess(abs(exact - size) / size, 1e-3)
            self.close(copy(exact), cc.attach_time(exact, a, bw, t_r, read_fraction=f), f)

    def test_circuit_bw(self):
        b = 10.0
        self.assertEqual(cc.circuit_bw(8, b, wired=2), 4 * b)             # one-direction ring: half the budget
        self.assertEqual(cc.circuit_bw(8, b, wired=2, used=2), 8 * b)
        self.assertEqual(cc.circuit_bw(8, b, wired=7, used=7), 7 * b)     # ⌊8/7⌋ = 1 circuit each, one port dark
        self.assertEqual(cc.circuit_bw(8, b, wired=3), 2 * b)             # ⌊8/3⌋ = 2
        self.assertEqual(cc.circuit_bw(64, b, wired=7, used=7, sharers=16), 7 * 9 * b / 16)
        self.assertEqual(cc.circuit_bw(64, b, wired=7, used=7, sharers=16, cap_Bps=5.0), 5.0)
        self.assertEqual(cc.circuit_bw(1, b, wired=1), b)
        for bad in (dict(ports=0, wired=1), dict(ports=4, wired=5), dict(ports=4, wired=2, used=3),
                    dict(ports=4, wired=0), dict(ports=4.5, wired=2), dict(ports=4, wired=2, sharers=0)):
            with self.assertRaises(ValueError, msg=str(bad)):
                cc.circuit_bw(port_bw_Bps=b, **bad)
        for bw, cap in ((0.0, None), (-1.0, None), (b, 0.0)):
            with self.assertRaises(ValueError):
                cc.circuit_bw(4, bw, wired=2, cap_Bps=cap)

    def test_reconfiguration_counts(self):
        one_pass = ("recursive_doubling_all_gather", "recursive_halving_reduce_scatter")
        for g in (2, 4, 8, 16, 64, 512, 4096, 6, 72):
            s = lg(g)
            for ports in (1, 2, 3, 4, 5, 8, 12, 16):
                for k in (1, 2, 3, 4):
                    if k > ports:
                        continue
                    w = ports // k
                    configs = -(-s // w)
                    for name in one_pass:
                        self.assertEqual(cc.reconfigurations_needed(name, g, ports, k), configs - 1, (name, g, ports, k))
                        self.assertEqual(cc.reconfigurations_needed(name, g, ports, k, preconfigured=False), configs)
                    self.assertEqual(cc.reconfigurations_needed("rabenseifner_all_reduce", g, ports, k),
                                     2 * (configs - 1), (g, ports, k))
        # Bruck, written out by hand. G = 8: steps need {+1, −1}, {+2, −2}, {4}.
        for ports, want in ((2, 2), (3, 1), (4, 1), (5, 0), (8, 0)):
            self.assertEqual(cc.reconfigurations_needed("bruck_a2a", 8, ports), want, ports)
        # G = 6 (not a power of two): shifts ±1, ±2, ±4, and ±4 are the ranks ∓2, so step 3 reuses step 2's partners.
        for ports, want in ((2, 1), (3, 1), (4, 0), (5, 0), (6, 0)):
            self.assertEqual(cc.reconfigurations_needed("bruck_a2a", 6, ports), want, ports)
        self.assertEqual(cc.reconfigurations_needed("bruck_a2a", 3, 2), 0)      # two ports wire the whole triangle
        self.assertEqual(cc.reconfigurations_needed("bruck_a2a", 72, 12), 0)    # ±64 are the ranks ∓8
        # against a search over every way to cut the steps into configurations, on real ranks
        for g in range(2, 40):
            shifts = [frozenset({2 ** d % g, -(2 ** d) % g}) for d in range(lg(g))]
            for w in range(2, 9):
                best = {0: 0}                                # steps covered -> fewest configurations
                for end in range(1, len(shifts) + 1):
                    fits = [best[a] + 1 for a in range(end) if a in best
                            and len(frozenset().union(*shifts[a:end])) <= w]
                    if fits:
                        best[end] = min(fits)
                self.assertEqual(cc.reconfigurations_needed("bruck_a2a", g, w, preconfigured=False),
                                 best[len(shifts)], (g, w))
        self.assertEqual(cc.reconfigurations_needed("bruck_a2a", 8, 4, circuits_per_partner=2), 2)
        self.assertEqual(cc.reconfigurations_needed("bruck_a2a", 2, 1), 0)      # one partner, both ways
        with self.assertRaises(ValueError):
            cc.reconfigurations_needed("bruck_a2a", 8, 1)                       # a step needs two partners
        with self.assertRaises(ValueError):
            cc.reconfigurations_needed("ring_all_reduce", 8, 2)
        with self.assertRaises(ValueError):
            cc.reconfigurations_needed("bruck_a2a", 8, 2, circuits_per_partner=3)
        for name in one_pass + ("rabenseifner_all_reduce", "bruck_a2a"):
            self.assertEqual(cc.reconfigurations_needed(name, 1, 1), 0)

    def test_rewired_cost_is_the_primitive_plus_the_rewirings(self):
        M, alpha, b = 16.0e6, 2.0e-6, 100.0e9
        for name, fn in (("recursive_doubling_all_gather", cc.recursive_doubling_all_gather),
                         ("recursive_halving_reduce_scatter", cc.recursive_halving_reduce_scatter),
                         ("rabenseifner_all_reduce", cc.rabenseifner_all_reduce), ("bruck_a2a", cc.bruck_a2a)):
            for g in (8, 64, 72):
                for ports, k in ((4, 1), (4, 2), (8, 2), (8, 4), (16, 1)):
                    n_r = cc.reconfigurations_needed(name, g, ports, k)
                    base = fn(M, g, alpha, k * b)
                    self.close(cc.rewired_cost(name, M, g, alpha, b, ports, 0.0, k), base)
                    for t_r in (1.0e-6, 1.0e-3):
                        self.close(cc.rewired_cost(name, M, g, alpha, b, ports, t_r, k), base + n_r * t_r)
                        self.close(cc.rewired_cost(name, M, g, alpha, b, ports, t_r, k, preconfigured=False),
                                   base + (n_r + 1) * t_r)
            self.assertEqual(cc.rewired_cost(name, M, 1, alpha, b, 4, 1.0), 0.0)
        # enough ports for every partner: no rewiring, whatever t_R is (an unbounded one included)
        for t_r in (5.0, math.inf):
            self.close(cc.rewired_cost("recursive_doubling_all_gather", M, 64, alpha, b, 6, t_r),
                       cc.recursive_doubling_all_gather(M, 64, alpha, b))
        # counts written out, so that the cost does not lean on reconfigurations_needed alone
        self.close(cc.rewired_cost("rabenseifner_all_reduce", M, 64, alpha, b, 8, 1.0e-3, 8),
                   cc.rabenseifner_all_reduce(M, 64, alpha, 8 * b) + 10 * 1.0e-3)
        self.close(cc.rewired_cost("bruck_a2a", M, 72, alpha, b, 12, 1.0e-3), cc.bruck_a2a(M, 72, alpha, b))
        self.close(cc.rewired_cost("bruck_a2a", M, 8, alpha, b, 2, 1.0e-3), cc.bruck_a2a(M, 8, alpha, b) + 2 * 1.0e-3)
        for bad in (dict(algorithm="no_such_algorithm", G=1), dict(algorithm="ring_all_reduce", G=8)):
            with self.assertRaises(ValueError):
                cc.rewired_cost(bad["algorithm"], M, bad["G"], alpha, b, 4, 1.0)

    def test_overlapped_rewiring(self):
        M, alpha, b = 16.0e6, 2.0e-6, 100.0e9
        names = ("recursive_doubling_all_gather", "recursive_halving_reduce_scatter",
                 "rabenseifner_all_reduce", "bruck_a2a")
        for name in names:
            for g in (4, 16, 512):
                for ports, k in ((2, 1), (2, 2), (4, 1), (4, 2), (6, 1), (8, 2)):
                    if name == "bruck_a2a" and ports // k < 2 and g > 2:
                        continue
                    for t_r in (0.0, 1.0e-7, 1.0e-5, 1.0e-2):
                        wait = cc.rewired_cost(name, M, g, alpha, b, ports, t_r, k)
                        over = cc.rewired_cost(name, M, g, alpha, b, ports, t_r, k, overlap=True)
                        self.assertLessEqual(over, wait * (1 + 1e-12), (name, g, ports, k, t_r))
                        if t_r == 0.0 or ports // k == 1:
                            self.close(over, wait, f"{name} G={g} p={ports} k={k} t_R={t_r}")
        # By hand: recursive doubling, G = 16, two ports, one circuit per partner.
        # Steps τ0..τ3 with payloads M/16, M/8, M/4, M/2; partners 0 and 1 are wired first.
        tau = [alpha + M * 2 ** d / 16 / b for d in range(4)]
        t_r = 1.0e-3                                    # longer than any step
        # port of partner 0 is free at τ0 and ready for partner 2 at τ0 + t_R; step 2 waits for it.
        # port of partner 1 is free at τ0 + τ1 and ready for partner 3 at τ0 + τ1 + t_R < end of step 2.
        want = tau[0] + t_r + tau[2] + tau[3]
        self.close(cc.rewired_cost("recursive_doubling_all_gather", M, 16, alpha, b, 2, t_r, overlap=True), want)
        self.close(cc.rewired_cost("recursive_doubling_all_gather", M, 16, alpha, b, 2, t_r), sum(tau) + t_r)
        with self.assertRaises(ValueError):
            cc.rewired_cost("recursive_doubling_all_gather", M, 6, alpha, b, 2, t_r, overlap=True)
        # the first configuration is not set beforehand: every first-used port group is ready at t_R
        self.close(cc.rewired_cost("recursive_doubling_all_gather", M, 16, alpha, b, 2, t_r,
                                   preconfigured=False, overlap=True), t_r + tau[0] + t_r + tau[2] + tau[3])
        # Rabenseifner, G = 16, two ports (w = 2), by hand. Steps a b c d | d c b a with payloads
        # M/2, M/4, M/8, M/16 and back; a and b are wired first. With t_R longer than any step:
        #   a's ports free at h0, ready for c at h0 + t_R;  b's free at h0 + h1, ready for d at h0 + h1 + t_R;
        #   d is then used twice; c's ports free at h0 + t_R + h2 and stay for the return of c;
        #   the return of b takes d's ports, free after the second d; the return of a takes c's, free after c.
        h = [alpha + M / 2 ** (d + 1) / b for d in range(4)]
        t_c = h[0] + t_r + h[2]                         # end of step c
        t_d = max(t_c, h[0] + h[1] + t_r) + h[3]        # end of the first d
        t_c2 = t_d + h[3] + h[2]                        # second d, then c again: both still wired
        t_b2 = max(t_c2, t_d + h[3] + t_r) + h[1]       # b needs d's ports, released after the second d
        t_a2 = max(t_b2, t_c2 + t_r) + h[0]             # a needs c's ports, released after the second c
        self.close(cc.rewired_cost("rabenseifner_all_reduce", M, 16, alpha, b, 2, t_r, overlap=True), t_a2)
        # the chapter's row: G = 64, eight ports, four circuits per partner, 10 μs
        self.close(cc.rewired_cost("rabenseifner_all_reduce", M, 64, alpha, b, 8, 1.0e-5, 4, overlap=True), 122.25e-6)
        # Bruck holds two port groups per step: with w = 2 nothing can be hidden, with w = 4 a short t_R is
        for g in (16, 64):
            wait = cc.rewired_cost("bruck_a2a", M, g, alpha, b, 8, 1.0e-6, 4)
            self.close(cc.rewired_cost("bruck_a2a", M, g, alpha, b, 8, 1.0e-6, 4, overlap=True), wait)
            self.close(cc.rewired_cost("bruck_a2a", M, g, alpha, b, 8, 1.0e-6, 2, overlap=True),
                       cc.bruck_a2a(M, g, alpha, 2 * b))
        # Bruck, G = 16, three port groups (w = 3), t_R longer than a step, by hand. Steps need the shifts
        # {±1}, {±2}, {±4}, {8}; ±1 and +2 are wired first. Step 2 waits for −2 on a group released after step 1;
        # step 3 gets +4 on the spare group but waits for −4 on one released after step 2; the last step's one
        # partner fits on a group that rewires during step 3. Two waits: a step needs BOTH its partners up.
        step = alpha + M / 2 / b
        self.close(cc.rewired_cost("bruck_a2a", M, 16, alpha, b, 3, t_r, overlap=True), 4 * step + 2 * t_r)
        with self.assertRaises(ValueError):
            cc.rewired_cost("recursive_doubling_all_gather", M, 16, alpha, 0.0, 2, t_r, overlap=True)

    def test_fixed_wiring_is_the_case_of_no_rewiring(self):
        # §4.7: every rewiring calculator returns the fixed-wiring result when nothing has to be rewired
        alpha, b = 2.0e-6, 100.0e9
        fixed = {"recursive_doubling_all_gather": cc.recursive_doubling_all_gather,
                 "recursive_halving_reduce_scatter": cc.recursive_halving_reduce_scatter,
                 "rabenseifner_all_reduce": cc.rabenseifner_all_reduce, "bruck_a2a": cc.bruck_a2a}
        for g in (8, 64, 1024):
            s = g.bit_length() - 1
            for ports in (2 * s - 1, 2 * s, 4 * s, 64):
                for M in (1.0e6, 1.0e9):
                    for name, fn in fixed.items():
                        partners = 2 * s - 1 if name == "bruck_a2a" else s
                        k = ports // partners
                        self.assertEqual(cc.reconfigurations_needed(name, g, ports, k), 0, (name, g, ports))
                        want = fn(M, g, alpha, cc.circuit_bw(ports, b, wired=partners))      # hypercube wiring, §2.2
                        for t_r in (0.0, 1.0e-2, math.inf):
                            self.close(cc.rewired_cost(name, M, g, alpha, b, ports, t_r, k), want, (name, g, ports))
        for g, ports in ((8, 7), (64, 63), (64, 130)):
            pair_bw = cc.circuit_bw(ports, b, wired=g - 1)                                   # mesh wiring, §2.3
            for t_r in (0.0, 1.0e-2, math.inf):
                self.close(cc.rotating_exchange(16.0e6, g, alpha, b, ports, t_r),
                           cc.direct_exchange_reduce_scatter(16.0e6, g, alpha, pair_bw))
                self.close(cc.rotating_exchange(16.0e6, g, alpha, b, ports, t_r, passes=2),
                           cc.direct_exchange_all_reduce(16.0e6, g, alpha, pair_bw))
        for S in (1.0e3, 1.0e9):                                                             # a circuit already in place
            self.close(cc.attach_time(S, alpha, b, 0.0), cc.p2p_hop(S, alpha, b))

    def test_rotating_exchange(self):
        # rounds, written out: (G, ports) -> configurations
        for (g, ports), want in {(8, 7): 1, (8, 16): 1, (8, 1): 7, (8, 2): 4, (8, 3): 3, (8, 4): 2,
                                 (9, 2): 4, (9, 4): 2, (9, 1): 9, (9, 3): 3, (5, 1): 5, (5, 3): 2,
                                 # odd group and odd ports: one rank sits out of every round, so ⌈G/p⌉, not ⌈(G−1)/p⌉
                                 (7, 3): 3, (15, 7): 3, (71, 7): 11, (7, 5): 2, (15, 2): 7, (64, 7): 9,
                                 (512, 8): 64, (2, 1): 1, (1, 4): 0}.items():
            self.assertEqual(cc.exchange_rounds(g, ports), want, (g, ports))
        M, alpha, b, t_r = 16.0e6, 2.0e-6, 100.0e9, 1.0e-5
        # (G, ports) -> rounds and circuits per pair in the short round, written out: 8 on 2 ports is three
        # rounds of two peers and one round with the last peer on both ports; 64 on 6 is ten rounds of six and
        # one of three peers on two circuits each; 9 on 4 and 512 on 8 have no port to spare in the last round
        for (g, ports), (n_c, c) in {(8, 2): (4, 2), (9, 4): (2, 1), (512, 8): (64, 1), (64, 6): (11, 2)}.items():
            self.assertEqual(cc.exchange_rounds(g, ports), n_c)
            one = (n_c - 1) * (alpha + M / g / b) + alpha + M / g / (c * b) + (n_c - 1) * t_r
            self.close(cc.rotating_exchange(M, g, alpha, b, ports, t_r), one)
            self.close(cc.rotating_exchange(M, g, alpha, b, ports, t_r, passes=2), 2 * one)
            self.close(cc.rotating_exchange(M, g, alpha, b, ports, t_r, preconfigured=False), one + t_r)
            self.close(cc.rotating_exchange(M, g, alpha, b, ports, t_r, passes=2, preconfigured=False), 2 * one + t_r)
        # written out: G = 7 on 3 ports is seven matchings of three pairs. Two rounds hold three matchings each
        # (a rank idles one port when it sits out); the third holds the last matching on three circuits per pair
        self.close(cc.rotating_exchange(M, 7, alpha, b, 3, t_r),
                   2 * (alpha + M / 7 / b) + alpha + M / 7 / (3 * b) + 2 * t_r)
        # six ranks on four ports: four peers, then the last peer on all four ports. 2 + 26.67 + 2 + 6.67 + 1 μs
        self.close(cc.rotating_exchange(M, 6, alpha, b, 4, 1.0e-6), (115.0 / 3) * 1.0e-6)
        # the worked case of §4.6 has seven peers left for eight ports, so nothing stacks
        self.close(cc.rotating_exchange(M, 64, alpha, b, 8, t_r), 8 * (alpha + M / 64 / b) + 7 * t_r)
        self.close(cc.rotating_exchange(M, 64, alpha, b, 8, t_r, passes=2), 16 * (alpha + M / 64 / b) + 14 * t_r)
        # enough ports for every peer: the wired mesh of §2.3, whatever t_R is
        # ... also for an odd group on an odd number of ports, where the single round is still G − 1 peers
        for g, ports in ((8, 7), (8, 14), (8, 20), (3, 2), (3, 5), (5, 9), (9, 17), (3, 3), (7, 7)):
            pair_bw = cc.circuit_bw(ports, b, wired=g - 1)
            self.close(cc.rotating_exchange(M, g, alpha, b, ports, 5.0), cc.direct_exchange_a2a(M, g, alpha, pair_bw))
            self.close(cc.rotating_exchange(M, g, alpha, b, ports, 5.0, passes=2),
                       cc.direct_exchange_all_reduce(M, g, alpha, pair_bw))
        # when the ports divide the peers the BW term is pairwise's at the whole budget
        self.close(cc.rotating_exchange(M, 64, 0.0, b, 7, 0.0), cc.pairwise_a2a(M, 64, 0.0, 7 * b))
        self.assertEqual(cc.rotating_exchange(M, 1, alpha, b, 4, t_r), 0.0)
        # one round needs no rewiring, so an unbounded t_R costs nothing unless the first wiring is charged
        self.close(cc.rotating_exchange(M, 8, alpha, b, 7, math.inf), cc.direct_exchange_a2a(M, 8, alpha, b))
        self.assertEqual(cc.rotating_exchange(M, 8, alpha, b, 7, math.inf, preconfigured=False), math.inf)
        with self.assertRaises(ValueError):
            cc.rotating_exchange(M, 1, alpha, b, 4, t_r, passes=7)
        for bad in (dict(passes=3), dict(passes=0)):
            with self.assertRaises(ValueError):
                cc.rotating_exchange(M, 8, alpha, b, 2, t_r, **bad)
        with self.assertRaises(ValueError):
            cc.rotating_exchange(M, 8, alpha, b, 0, t_r)
        with self.assertRaises(ValueError):
            cc.rotating_exchange(M, 8, alpha, b, 2, -1.0)

    def test_break_even_reconfiguration_time(self):
        alpha, b, ports, g = 2.0e-6, 100.0e9, 8, 64
        for M in (16.0e6, 4.0e9):                       # the same margin at both payloads: only latency differs
            static = cc.two_way_ring_all_reduce(M, g, alpha, cc.circuit_bw(ports, b, wired=2, used=2))
            zero = cc.rewired_cost("rabenseifner_all_reduce", M, g, alpha, b, ports, 0.0, circuits_per_partner=8)
            t_star = cc.reconfiguration_break_even(static, zero, 10)
            self.close(t_star, (g / 2 - 6) / (6 - 1) * alpha)                  # (G/2 − s)/(s − 1) · α = 10.4 μs
            self.close(cc.rewired_cost("rabenseifner_all_reduce", M, g, alpha, b, ports, t_star, 8), static)
        self.assertEqual(cc.reconfiguration_break_even(1.0, 2.0, 3), 0.0)
        self.assertEqual(cc.reconfiguration_break_even(1.0, 2.0, 0), 0.0)       # slower even with no rewiring
        self.assertEqual(cc.reconfiguration_break_even(2.0, 1.0, 0), math.inf)
        self.assertEqual(cc.reconfiguration_break_even(1.0, 1.0, 0), math.inf)  # no slower, nothing to rewire
        self.assertEqual(cc.reconfiguration_break_even(1.0, 1.0, 4), 0.0)
        for bad in ((1.0, 1.0, -1), (1.0, 1.0, 1.5), (-1.0, 1.0, 1), (1.0, -1.0, 1), (math.nan, 1.0, 0),
                    (2.0, math.nan, 3), (math.inf, math.inf, 2)):
            with self.assertRaises(ValueError, msg=str(bad)):
                cc.reconfiguration_break_even(*bad)

    def test_attach_or_transfer(self):
        alpha, path, circuit, t_r = 2.0e-6, 25.0e9, 100.0e9, 10.0e-3
        self.close(cc.attach_time(8.0e9, alpha, circuit, t_r), t_r + alpha + 8.0e9 / circuit)
        self.close(cc.attach_time(8.0e9, alpha, circuit, t_r, read_fraction=0.0), t_r + alpha)
        self.close(cc.attach_time(8.0e9, alpha, circuit, t_r, read_fraction=0.25), t_r + alpha + 2.0e9 / circuit)
        for hops, f in ((1, 1.0), (1, 0.0), (3, 0.5), (2, 1.0)):
            s_star = cc.attach_break_even_bytes(t_r, alpha, path, circuit, hops=hops, read_fraction=f)
            move = hops * alpha + s_star / path                          # pipelined relay over the existing hops
            self.close(cc.attach_time(s_star, alpha, circuit, t_r, read_fraction=f), move, f"h={hops} f={f}")
        self.close(cc.attach_break_even_bytes(t_r, alpha, path, circuit, read_fraction=0.0), t_r * path)
        self.close(cc.attach_break_even_bytes(t_r, alpha, path, circuit, hops=3, read_fraction=0.0),
                   (t_r - 2 * alpha) * path)
        # a circuit no faster than the path never wins on a block that is read in full, over one link
        self.assertEqual(cc.attach_break_even_bytes(t_r, alpha, 100.0e9, 100.0e9), math.inf)
        self.assertEqual(cc.attach_break_even_bytes(t_r, alpha, 100.0e9, 50.0e9), math.inf)
        self.assertEqual(cc.attach_win_range_bytes(t_r, alpha, 100.0e9, 50.0e9), (math.inf, math.inf))
        low, high = cc.attach_win_range_bytes(t_r, alpha, path, circuit, read_fraction=0.0)
        self.close(low, t_r * path)
        self.assertEqual(high, math.inf)
        # rewiring faster than the relay's extra latencies: attaching wins from the first byte
        self.assertEqual(cc.attach_break_even_bytes(1.0e-6, alpha, path, circuit, hops=3), 0.0)
        # f·BW_path = BW_circuit is the equal-rate case even when the two divisions round differently
        self.assertNotEqual(1.0 / 20.0e9, 0.15 / 3.0e9)
        self.assertEqual(cc.attach_win_range_bytes(t_r, alpha, 20.0e9, 3.0e9, hops=3, read_fraction=0.15),
                         (math.inf, math.inf))
        self.assertEqual(cc.attach_win_range_bytes(1.0e-9, alpha, 100.0e9, 5.0e9, hops=3, read_fraction=0.05),
                         (0.0, math.inf))
        self.assertEqual(cc.attach_break_even_bytes(t_r, alpha, 20.0e9, 3.0e9, hops=3, read_fraction=0.15), math.inf)
        #   ... also on an equally fast circuit, at every size
        self.assertEqual(cc.attach_win_range_bytes(1.0e-6, alpha, 100.0e9, 100.0e9, hops=3), (0.0, math.inf))
        #   ... and on a slower one up to a limit: 3 μs of head start against 10 ps per byte lost
        low, high = cc.attach_win_range_bytes(1.0e-6, alpha, 100.0e9, 50.0e9, hops=3)
        self.assertEqual(low, 0.0)
        self.close(high, 3.0e-6 / (1 / 50.0e9 - 1 / 100.0e9))
        self.assertEqual(cc.attach_break_even_bytes(1.0e-6, alpha, 100.0e9, 50.0e9, hops=3), 0.0)
        # equal head start and equal rates: a tie at every size, so never strictly faster
        self.assertEqual(cc.attach_win_range_bytes(2 * alpha, alpha, 100.0e9, 100.0e9, hops=3), (math.inf, math.inf))
        # the range is what a direct comparison of the two costs gives
        for t_x, p_bw, c_bw, hops, f in ((1.0e-6, 100.0e9, 100.0e9, 3, 1.0), (1.0e-6, 100.0e9, 50.0e9, 3, 1.0),
                                         (t_r, path, circuit, 2, 1.0), (t_r, 100.0e9, 100.0e9, 1, 0.5),
                                         (9.0e-7, 100.0e9, 100.0e9, 2, 1.0), (t_r, 100.0e9, 50.0e9, 4, 1.0)):
            low, high = cc.attach_win_range_bytes(t_x, alpha, p_bw, c_bw, hops=hops, read_fraction=f)
            for S in (0.0, 1.0, 1.0e3, 1.0e5, 2.9e5, 3.1e5, 1.0e6, 1.0e9, 1.0e12, 1.0e15):
                wins = cc.attach_time(S, alpha, c_bw, t_x, read_fraction=f) < hops * alpha + S / p_bw
                if S not in (low, high):
                    self.assertEqual(wins, low < S < high, (t_x, p_bw, c_bw, hops, f, S))
        for bad in (dict(read_fraction=1.5), dict(read_fraction=-0.1), dict(hops=0), dict(t_reconf_s=-1.0),
                    dict(alpha_s=-1.0), dict(path_bw_Bps=0.0), dict(circuit_bw_Bps=0.0)):
            call = dict(t_reconf_s=t_r, alpha_s=alpha, path_bw_Bps=path, circuit_bw_Bps=circuit)
            call.update(bad)
            with self.assertRaises(ValueError, msg=str(bad)):
                cc.attach_break_even_bytes(**call)
        with self.assertRaises(ValueError):
            cc.attach_time(1.0, alpha, circuit, t_r, read_fraction=-0.5)
        with self.assertRaises(ValueError):
            cc.attach_time(1.0, alpha, circuit, -1.0)
        with self.assertRaises(ValueError):
            cc.attach_time(1.0, alpha, circuit, t_r, read_fraction=2.0)
        with self.assertRaises(ValueError):
            cc.rewired_cost("bruck_a2a", 1.0, 8, alpha, circuit, 4, -1.0)

    # --- cases added by the independent review of the circuit functions -------------------------

    def test_circuit_bw_feeds_each_cost_function_its_own_rate(self):
        M, alpha, b = 16.0e6, 2.0e-6, 100.0e9
        # mesh: one pair (wired = G − 1, used left at 1). 2α + 2·(M/64)/b = 4 μs + 5 μs
        self.close(cc.direct_exchange_all_reduce(M, 64, alpha, cc.circuit_bw(63, b, wired=63)), 9.0e-6)
        # two-way ring on 8 ports: the whole budget. 64α + 2·(63/64)·M/(8b)
        self.close(cc.two_way_ring_all_reduce(M, 64, alpha, cc.circuit_bw(8, b, wired=2, used=2)),
                   64 * alpha + 2 * 63 / 64 * M / (8 * b))
        # a ring of two ranks is one pair that holds every port, also an odd number of them
        self.assertEqual(cc.circuit_bw(3, b, wired=1), 3 * b)
        self.assertEqual(cc.circuit_bw(1, b, wired=1), b)
        self.close(cc.two_way_ring_all_reduce(M, 2, alpha, cc.circuit_bw(3, b, wired=1)), 2 * alpha + M / (3 * b))
        self.close(cc.ring_reduce_scatter(M, 2, alpha, cc.circuit_bw(8, b, wired=1)), alpha + M / 2 / (8 * b))

    def test_circuit_bw_cap_and_sharers(self):
        self.assertEqual(cc.circuit_bw(8, 10.0, wired=2, cap_Bps=100.0), 40.0)          # a cap that does not bind
        # §2.5 blocks of 64 ranks on 64 uplinks of 100 GB/s: ring of blocks under a 50 GB/s NIC, mesh of 8 blocks
        self.assertEqual(cc.circuit_bw(64, 100.0e9, 2, 2, sharers=64, cap_Bps=50.0e9), 50.0e9)
        self.assertEqual(cc.circuit_bw(64, 100.0e9, 7, 7, sharers=64, cap_Bps=200.0e9), 7 * 9 * 100.0e9 / 64)
        for bad in (dict(wired=2, used=0), dict(wired=1.5), dict(wired=2, sharers=2.5), dict(wired=2, used=True),
                    dict(wired=True)):
            with self.assertRaises(ValueError, msg=str(bad)):
                cc.circuit_bw(4, 10.0, **bad)
        for bad_ports in (True, 2.5, -4, float("nan")):
            with self.assertRaises(ValueError, msg=repr(bad_ports)):
                cc.circuit_bw(bad_ports, 10.0, wired=1)
        with self.assertRaises(ValueError):
            cc.circuit_bw(4, float("nan"), wired=2)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "array rates need numpy")
    def test_circuit_arrays(self):
        import numpy as np
        self.assertEqual(cc.circuit_bw(8, np.array([10.0, 20.0]), 2).tolist(), [40.0, 80.0])
        self.assertEqual(cc.circuit_bw(8, np.array([10.0, 20.0]), 2, cap_Bps=50.0).tolist(), [40.0, 50.0])
        self.assertEqual(cc.circuit_bw(8, 1.0, 2, cap_Bps=np.array([1.0, 9.0])).tolist(), [1.0, 4.0])
        m = np.array([0.0, 1.0, 2.0])
        self.assertEqual(cc.two_way_ring_all_reduce(m, 4, 1.0, 1.0).tolist(), [4.0, 5.5, 7.0])   # 2·⌊4/2⌋ + 2·(3/4)·M
        self.assertEqual(cc.direct_exchange_all_reduce(m, 4, 1.0, 1.0).tolist(), [2.0, 2.5, 3.0])  # 2 + 2·M/4

    def test_circuit_functions_validate_the_group_and_the_payload(self):
        M, alpha, b, t_r = 16.0e6, 2.0e-6, 100.0e9, 1.0e-5
        by_group = [lambda g, fn=fn: fn(M, g, alpha, b) for fn in (
            cc.two_way_ring_reduce_scatter, cc.two_way_ring_all_gather, cc.two_way_ring_all_reduce,
            cc.direct_exchange_reduce_scatter, cc.direct_exchange_all_gather, cc.direct_exchange_all_reduce,
            cc.direct_exchange_a2a, cc.direct_exchange_broadcast, cc.direct_exchange_reduce)]
        by_group += [lambda g: cc.reconfigurations_needed("bruck_a2a", g, 4),
                     lambda g: cc.rewired_cost("bruck_a2a", M, g, alpha, b, 4, t_r),
                     lambda g: cc.exchange_rounds(g, 4),
                     lambda g: cc.rotating_exchange(M, g, alpha, b, 4, t_r)]
        self.assertEqual(len(by_group), 13)
        for i, call in enumerate(by_group):
            for g in (2.5, -1, float("nan"), float("inf")):
                with self.assertRaises(ValueError, msg=f"function {i}, G={g!r}"):
                    call(g)
            for g in (0, 1):
                self.assertEqual(call(g), 0, f"function {i}, G={g}")
        by_payload = [lambda m, a, fn=fn: fn(m, 4, a, b) for fn in (
            cc.two_way_ring_reduce_scatter, cc.two_way_ring_all_gather, cc.two_way_ring_all_reduce,
            cc.direct_exchange_reduce_scatter, cc.direct_exchange_all_gather, cc.direct_exchange_all_reduce,
            cc.direct_exchange_a2a, cc.direct_exchange_broadcast, cc.direct_exchange_reduce)]
        by_payload += [lambda m, a: cc.rewired_cost("bruck_a2a", m, 8, a, b, 4, t_r),
                       lambda m, a: cc.rewired_cost("rabenseifner_all_reduce", m, 8, a, b, 2, t_r, overlap=True),
                       lambda m, a: cc.rotating_exchange(m, 8, a, b, 2, t_r),
                       lambda m, a: cc.attach_time(m, a, b, t_r)]
        for i, call in enumerate(by_payload):
            for m, a in ((-1.0, alpha), (M, -1.0), (float("nan"), alpha)):
                with self.assertRaises(ValueError, msg=f"function {i}, M={m!r}, α={a!r}"):
                    call(m, a)
        # a bare True in the place of a count is an error, not a count of one
        with self.assertRaises(ValueError):
            cc.rewired_cost("rabenseifner_all_reduce", M, 64, alpha, b, 2, t_r, True)
        with self.assertRaises(ValueError):
            cc.rotating_exchange(M, 64, alpha, b, 8, t_r, True)
        with self.assertRaises(ValueError):
            cc.reconfigurations_needed("bruck_a2a", 64, True)

    def test_rotating_exchange_rounds_can_be_built(self):
        """Build the rounds pair by pair and check ports, coverage and the cost of the plan."""

        def units(g, ports):
            if g % 2 == 0:                                    # round-robin: G − 1 perfect matchings
                return [[(g - 1, r)] + [((r + i) % (g - 1), (r - i) % (g - 1)) for i in range(1, g // 2)]
                        for r in range(g - 1)], ports
            if ports % 2:                                     # G matchings, each missing one rank
                return [[((r + i) % g, (r - i) % g) for i in range(1, (g - 1) // 2 + 1)] for r in range(g)], ports
            n, out = g - 1, []                                # (G − 1)/2 rings through every rank (Walecki)
            for r in range(n // 2):
                zig = [r]
                for i in range(1, n // 2 + 1):
                    zig += [(r + i) % n, (r - i) % n]
                path = [n] + zig[:n]
                out.append([(path[i], path[(i + 1) % g]) for i in range(g)])
            return out, ports // 2

        M, b = 1.0, 1.0
        for g in range(3, 34):
            for ports in range(1, g - 1):
                parts, per = units(g, ports)
                rounds = [sum(parts[i:i + per], []) for i in range(0, len(parts), per)]
                self.assertEqual(len(rounds), cc.exchange_rounds(g, ports), (g, ports))
                seen, units_of_time = set(), 0.0
                for edges in rounds:
                    degree = [0] * g
                    for x, y in edges:
                        pair = (min(x, y), max(x, y))
                        self.assertNotIn(pair, seen)
                        seen.add(pair)
                        degree[x] += 1
                        degree[y] += 1
                    circuits = ports // max(degree)           # stack what the busiest rank can hold
                    self.assertGreaterEqual(circuits, 1)
                    units_of_time += 1.0 / circuits
                self.assertEqual(len(seen), g * (g - 1) // 2, (g, ports))
                self.close(cc.rotating_exchange(M, g, 0.0, b, ports, 0.0), units_of_time * M / g / b, (g, ports))
                # never slower than one circuit per pair in every round, never faster than the mesh on these ports
                self.assertLessEqual(cc.rotating_exchange(M, g, 0.0, b, ports, 0.0), len(rounds) * M / g / b * (1 + 1e-12))
                self.assertGreaterEqual(cc.rotating_exchange(M, g, 0.0, b, ports, 0.0) * (1 + 1e-12),
                                        (g - 1) / g * M / (ports * b))

    def test_rotating_exchange_written_out(self):
        M, alpha, b, t_r = 16.0e6, 2.0e-6, 100.0e9, 1.0e-5
        # five ranks, one port: five rounds of 2 μs + 3.2 MB / 100 GB/s = 34 μs, four rewirings of 10 μs
        self.close(cc.rotating_exchange(M, 5, alpha, b, 1, t_r), 2.1e-4)
        # ... twice over for an all-reduce, eight rewirings and the first wiring
        self.close(cc.rotating_exchange(M, 5, alpha, b, 1, t_r, passes=2, preconfigured=False), 4.3e-4)
        # two ranks: one round of half the vector, on one port and on five
        self.close(cc.rotating_exchange(M, 2, alpha, b, 1, t_r), 8.2e-5)
        self.close(cc.rotating_exchange(M, 2, alpha, b, 5, 1.0), 1.8e-5)

    def test_overlapped_rewiring_written_out(self):
        M, alpha, b = 16.0e6, 2.0e-6, 100.0e9
        # G = 16 on two ports. Halving: steps of 82, 42, 22, 12 μs on dimensions 3, 2, 1, 0. Dimension 3 is
        # released at 82 μs and its ports are up for dimension 1 at 1082 μs; dimension 2 is released at 124 μs
        # and up for dimension 0 at 1124 μs, after step three ends at 1104 μs. The last step ends at 1136 μs.
        self.close(cc.rewired_cost("recursive_halving_reduce_scatter", M, 16, alpha, b, 2, 1.0e-3, overlap=True),
                   1.136e-3)
        # Doubling with t_R = 30 μs: steps of 12, 22, 42, 82 μs (158 in all). The first rewiring (released at
        # 12 μs, up at 42 μs) delays step three by 8 μs; the second (34 → 64 μs) is hidden behind step three.
        self.close(cc.rewired_cost("recursive_doubling_all_gather", M, 16, alpha, b, 2, 3.0e-5, overlap=True),
                   1.66e-4)
        # the waiting form rewires both ports at once, between steps two and three: one t_R on top of 158 μs
        self.close(cc.rewired_cost("recursive_doubling_all_gather", M, 16, alpha, b, 2, 3.0e-5), 1.58e-4 + 3.0e-5)
        # nothing to rewire: the fixed wiring, in either form, for any group size and any t_R
        for g, ports in ((6, 3), (64, 6), (64, 8), (100, 7)):
            fixed = cc.recursive_doubling_all_gather(M, g, alpha, b)
            self.assertEqual(cc.reconfigurations_needed("recursive_doubling_all_gather", g, ports), 0)
            for overlap in (False, True):
                self.assertEqual(
                    cc.rewired_cost("recursive_doubling_all_gather", M, g, alpha, b, ports, 5.0, overlap=overlap),
                    fixed, (g, ports, overlap))
        with self.assertRaises(ValueError):                 # rewiring needed and no per-step payloads for G = 6
            cc.rewired_cost("recursive_doubling_all_gather", M, 6, alpha, b, 2, 1.0e-5, overlap=True)

    def test_attach_range_tolerance_and_infinities(self):
        alpha = 2.0e-6
        # a circuit faster by one part in 10⁹ is faster: 1 ms of head start against 10⁻¹⁸ s gained per byte
        low, high = cc.attach_win_range_bytes(1.0e-3, alpha, 1.0e9, 1.0e9 * (1 + 1.0e-9))
        self.assertTrue(math.isclose(low, 1.0e15, rel_tol=1.0e-3), low)
        self.assertEqual(high, math.inf)
        # ... and one faster by one part in 10¹³ counts as equal
        self.assertEqual(cc.attach_win_range_bytes(1.0e-3, alpha, 1.0e9, 1.0e9 * (1 + 1.0e-13)), (math.inf, math.inf))
        # an unbounded rewiring time never wins; an unbounded latency has no answer
        self.assertEqual(cc.attach_win_range_bytes(math.inf, alpha, 25.0e9, 100.0e9), (math.inf, math.inf))
        for hops in (1, 3):
            with self.assertRaises(ValueError):
                cc.attach_win_range_bytes(1.0e-3, math.inf, 1.0e9, 2.0e9, hops=hops)

    def test_attach_range_ties_survive_rounding(self):
        inf = math.inf
        # t_R = (h−1)·α exactly, but 3 × 1.5 μs does not round to 10.5 μs / 7: still a tie at equal rates
        self.assertNotEqual(1.05e-5 - 7 * 1.5e-6, 0.0)
        self.assertEqual(cc.attach_win_range_bytes(1.05e-5, 1.5e-6, 1.0e11, 1.0e11, hops=8), (inf, inf))
        self.assertEqual(cc.attach_win_range_bytes(3.3e-6, 1.1e-6, 1.0e11, 1.0e11, hops=4), (inf, inf))
        # ... no head start and a slower circuit: never, not a window of a fraction of a byte
        self.assertEqual(cc.attach_win_range_bytes(0.3, 0.1, 2.0e11, 1.0e11, hops=4), (inf, inf))
        # ... no head start and a faster circuit: from the first byte
        self.assertEqual(cc.attach_win_range_bytes(1.0e-5, 2.0e-6, 1.0e11, 2.0e11, hops=6), (0.0, inf))
        # a head start that is really there is kept: 1 ns against 10 μs
        low, high = cc.attach_win_range_bytes(1.0e-5 + 1.0e-9, 2.0e-6, 1.0e11, 2.0e11, hops=6)
        self.assertTrue(math.isclose(low, 200.0, rel_tol=1.0e-9), low)            # 1 ns ÷ 5 ps per byte
        self.assertEqual(cc.attach_win_range_bytes(1.0e-5 - 1.0e-9, 2.0e-6, 1.0e11, 1.0e11, hops=6), (0.0, inf))

    def test_break_even_formula_is_for_the_waiting_form(self):
        M, alpha, b = 16.0e6, 2.0e-6, 100.0e9
        ring = cc.two_way_ring_all_reduce(M, 64, alpha, 8 * b)                       # 167.375 μs

        def cost(t_r, overlap):
            return cc.rewired_cost("rabenseifner_all_reduce", M, 64, alpha, b, 8, t_r, 4, overlap=overlap)

        t_star = cc.reconfiguration_break_even(ring, cost(0.0, False), 4)
        self.close(t_star, (167.375e-6 - 102.75e-6) / 4)                              # 16.16 μs
        self.close(cost(t_star, False), ring)
        # the overlapped schedule hides part of every rewiring: still ahead there, level at 21.28 μs
        self.assertLess(cost(t_star, True), ring)
        self.assertLess(cost(21.28e-6, True), ring)
        self.assertGreater(cost(21.29e-6, True), ring)

    def test_annotations_import_on_python_3_9(self):
        import ast
        tree = ast.parse(Path(cc.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                notes = [a.annotation for a in node.args.args + node.args.kwonlyargs] + [node.returns]
                for note in notes:
                    unions = [n for n in ast.walk(note) if isinstance(n, ast.BinOp)] if note is not None else []
                    self.assertFalse(unions, f"{node.name}: write Optional[...], 'X | Y' fails at import before 3.10")


class Registry(Close):
    """Every row of ``util.registry`` equals the closed form it is labelled with, at the default anchor."""

    R = 511 / 512
    ROWS = {
        # name: (n_α, n_β) at G = 512, dims = (8, 8, 8)
        "p2p_hop": (1, 1),
        "ring_broadcast": (511, 511), "ring_broadcast (pipelined)": (511, 1),
        "tree_broadcast": (9, 9), "tree_broadcast (pipelined)": (9, 1),
        "inc_broadcast": (2, 1),
        "torus_broadcast": (12, 12), "torus_broadcast (pipelined)": (12, 1), "torus_broadcast (mesh)": (21, 21),
        "ring_reduce": (511, 511), "ring_reduce (pipelined)": (511, 1),
        "tree_reduce": (9, 9), "tree_reduce (pipelined)": (9, 1),
        "inc_reduce": (2, 1),
        "torus_reduce": (12, 12), "torus_reduce (pipelined)": (12, 1),
        "ring_all_reduce": (1022, 2 * R),
        "tree_all_reduce": (18, 18), "tree_all_reduce (pipelined)": (18, 2),
        "tree_all_reduce (pipelined, multi-port)": (18, 1),
        "rabenseifner_all_reduce": (18, 2 * R), "inc_all_reduce": (2, 1), "torus_all_reduce": (42, 2 * R),
        "ring_all_gather": (511, R), "recursive_doubling_all_gather": (9, R), "pat_all_gather": (9, R),
        "inc_all_gather": (2, R), "torus_all_gather": (21, R),
        "ring_reduce_scatter": (511, R), "recursive_halving_reduce_scatter": (9, R), "pat_reduce_scatter": (9, R),
        "inc_reduce_scatter": (2, R), "torus_reduce_scatter": (21, R),
        "pairwise_a2a": (511, R), "ring_relay_a2a": (256, 64), "bruck_a2a": (9, 4.5), "inc_a2a": (2, R),
        "torus_a2a": (12, 1), "torus_a2a (mesh)": (21, 2),
        # ring on circuits driven both ways, whole budget (06_optical_circuit_switching.md §2.2)
        "two_way_ring_all_reduce": (512, 2 * R), "two_way_ring_all_gather": (256, R),
        "two_way_ring_reduce_scatter": (256, R),
        # torus driven both ways, a third of the budget per dimension (06_optical_circuit_switching.md §2.2)
        "two_way_torus_all_reduce": (24, 6 * R), "two_way_torus_all_gather": (12, 3 * R),
        "two_way_torus_reduce_scatter": (12, 3 * R),
        # wired mesh with the budget spread over G − 1 = 511 peers (06_optical_circuit_switching.md §2.3)
        "direct_exchange_broadcast": (2, 2 * R), "direct_exchange_reduce": (2, 2 * R),
        "direct_exchange_all_reduce": (2, 2 * 511 / 512), "direct_exchange_all_gather": (1, 511 / 512),
        "direct_exchange_reduce_scatter": (1, 511 / 512), "direct_exchange_a2a": (1, 511 / 512),
    }

    def test_rows(self):
        a = Anchors()
        rows = {r["name"]: r["t_us"] for r in run_all(a)}
        self.assertEqual(len(rows), len(PRIMITIVES), "row names must be unique")
        hier = (a.n_hier // a.R - 1) * a.alpha_inner + (a.R - 1) * a.alpha_outer \
            + (a.n_hier - a.R) / a.n_hier * a.M / a.bw_inner + (a.R - 1) / a.n_hier * a.M / a.bw_outer
        want = {name: n_alpha * a.alpha + n_beta * a.M / a.bw for name, (n_alpha, n_beta) in self.ROWS.items()}
        want.update({"hierarchical_all_reduce_ring_ring": 2 * hier, "hierarchical_all_gather_ring_ring": hier,
                     "hierarchical_reduce_scatter_ring_ring": hier})
        self.assertEqual(set(rows), set(want))
        for name, seconds in want.items():
            self.close(rows[name], seconds * 1e6, f"{name}: {rows[name]!r} != {seconds * 1e6!r}")

    def test_every_cost_function_is_registered(self):
        skip = {"apply_eta", "realistic_cost", "canonical_anchors",
                "hierarchical_all_reduce", "hierarchical_all_gather", "hierarchical_reduce_scatter",
                # circuit helpers: they need a port count or a reconfiguration time, which have no anchor
                "circuit_bw", "attach_time", "attach_break_even_bytes", "attach_win_range_bytes",
                "reconfigurations_needed",
                "rewired_cost", "reconfiguration_break_even", "exchange_rounds", "rotating_exchange"}
        public = {n for n, f in vars(cc).items() if callable(f) and not n.startswith("_") and f.__module__ == cc.__name__}
        registered = {spec.name.split(" (")[0] for spec in PRIMITIVES}
        self.assertEqual(public - skip, registered)

    def test_anchor_defaults(self):
        a = Anchors()
        self.assertEqual((a.M, a.G, a.alpha, a.bw, a.dims), (16e6, 512, 0.5e-6, 900e9, (8, 8, 8)))
        self.assertEqual((a.R, a.N_hier, a.n_hier, a.alpha_inner, a.bw_inner, a.alpha_outer, a.bw_outer),
                         (8, 0, 512, 0.5e-6, 900e9, 2.0e-6, 100e9))
        self.assertEqual(to_us(1.5e-6), 1.5)
        self.assertEqual(ETA_PROFILES["ideal"], (1.00, 1.00))

    def test_anchor_overrides_stay_consistent(self):
        self.assertEqual(Anchors(G=64, dims=(4, 4, 4)).n_hier, 64)
        self.assertEqual(dataclasses.replace(Anchors(), G=64, dims=(4, 4, 4)).n_hier, 64)
        self.assertEqual(Anchors(N_hier=144, R=2).n_hier, 144)
        with self.assertRaises(ValueError):
            Anchors(G=64)                      # dims still describe 512 ranks
        with self.assertRaises(ValueError):
            Anchors(G=100, dims=(10, 10))      # R = 8 does not divide 100
        with self.assertRaises(ValueError):
            dataclasses.replace(Anchors(), G=100, dims=(10, 10))
        a = Anchors()
        a.G, a.dims = 64, (4, 4, 4)
        self.assertEqual(a.n_hier, 64)
        a.G = 100                              # changed after construction: run_all re-validates
        with self.assertRaises(ValueError):
            run_all(a)


class Helpers(unittest.TestCase):
    def test_log_space(self):
        xs = log_space(1e3, 1e9, 61)
        self.assertEqual((len(xs), xs[0], xs[-1]), (61, 1e3, 1e9))
        self.assertAlmostEqual(xs[10] / xs[0], 10.0, places=9)
        self.assertAlmostEqual(xs[31] / xs[30], xs[1] / xs[0], places=9)
        self.assertEqual(log_space(5.0, 50.0, 1), [5.0])
        for bad in ((0.0, 1.0, 3), (1.0, -1.0, 3), (1.0, 2.0, 0)):
            with self.assertRaises(ValueError):
                log_space(*bad)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "sweep() returns a pandas DataFrame")
    def test_sweep(self):
        df = sweep({"a": lambda x: 2e-6 * x, "b": lambda x: 1e-6}, [1.0, 3.0], x_name="M_bytes")
        self.assertEqual(list(df.columns), ["M_bytes", "label", "t_us"])
        self.assertEqual(df["t_us"].tolist(), [2.0, 1.0, 6.0, 1.0])       # seconds in, microseconds out
        self.assertEqual(df["label"].tolist(), ["a", "b", "a", "b"])
        for clash in ("label", "t_us"):
            with self.assertRaises(ValueError):
                sweep({"a": lambda x: x}, [1.0], x_name=clash)

    def test_style_family(self):
        cases = {"ring AR": "ring", "pairwise A2A": "ring", "DBT AR (pipelined)": "tree", "rec-doubling / PAT AG": "tree",
                 "Bruck A2A": "tree", "INC AR": "inc", "star + NVLS": "inc", "hardware A2A": "inc",
                 "Rabenseifner AR": "rabenseifner", "torus 8³ dim-ring": "torus"}
        for label, want in cases.items():
            self.assertEqual(style.family(label), want, label)
        with self.assertRaises(ValueError):
            style.family("no algorithm here")


if __name__ == "__main__":
    unittest.main()
