"""Qwen prefetch policy and benchmark regression tests, CPU only."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import os

import torch

from bench_v013 import extract, plan, summarize
from frustum_runtime import ExpertRuntime, PrefetchGate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.gate = PrefetchGate()
        self.store = SimpleNamespace(resident=lambda key: False)

    def test_learns_rank_and_recovers_without_trial_reads(self):
        for _ in range(8):
            self.gate.select(1, [5, 6], self.store, None)
            self.gate.observe(1, [(1, 5)])
        self.assertEqual(self.gate.select(1, [9, 7], self.store, None), [(1, 9)])
        self.gate.observe(1, [(1, 7), (1, 9)])
        self.assertEqual(self.gate.stats()['skipped_hits'], 1)
        for _ in range(8):
            self.gate.select(1, [9, 7], self.store, None)
            self.gate.observe(1, [(1, 7), (1, 9)])
        self.assertEqual(len(self.gate.history[1, 1]), 8)
        self.assertEqual(self.gate.select(1, [9, 7], self.store, None), [(1, 9), (1, 7)])

    def test_cold_only_and_discontinuity(self):
        self.store.resident = lambda key: key[1] == 1
        self.assertEqual(self.gate.select(3, [1, 2, 3], self.store, {(3, 2): True}), [(3, 3)])
        self.gate.observe(3, [(3, 3)])
        self.assertEqual(list(self.gate.history), [(3, 2)])
        self.gate.select(3, [0], self.store, None)
        self.gate.observe(0, [])
        self.assertEqual(self.gate.stats()['allowed'], 1)
        self.assertIsNone(self.gate.pending)

    def test_weak_evidence_does_not_suppress_or_leak_between_layers(self):
        for _ in range(3):
            self.assertTrue(self.gate.select(1, [1], self.store, None))
            self.gate.observe(1, [])
        self.assertTrue(self.gate.select(1, [1], self.store, None))
        self.gate.observe(1, [])
        self.assertFalse(self.gate.select(1, [1], self.store, None))
        self.gate.observe(1, [])
        self.assertTrue(self.gate.select(2, [1], self.store, None))

    def test_prefetch_off_takes_priority(self):
        with patch.dict(os.environ, FRUSTUM_NEXT_PREFETCH='0', FRUSTUM_PREFETCH_GATE='1',
                        FRUSTUM_EXPERT_FP8='0'):
            model = ExpertRuntime()
            model.setup_runtime(1, 16)
            self.assertIsNone(model.prefetch_gate)

    def test_fp8_hits_skip_both_queues(self):
        model = ExpertRuntime()
        model.usage, model.packed_routes = Counter(), True
        model.top_k, model.norm_topk, model.next_prefetch = 2, True, True
        model.fp8 = {(0, 0): True, (1, 1): True}
        model.store = Mock(cache={}, ram={})
        model.store.resident.return_value = False
        model.expert_weights = lambda key: 1
        router = torch.tensor([[2.], [1.]])
        model.router_weight = lambda layer: router
        for gate in (None, PrefetchGate()):
            model.prefetch_gate = gate
            model.store.prefetch.reset_mock()
            model.route(torch.ones(1, 1), 0, router, lambda x, w: x * w)
            current, following = model.store.prefetch.call_args_list
            self.assertEqual(current.args[0], [(0, 1)])
            self.assertEqual(following.args[0], [(1, 0)])
            self.assertTrue(following.kwargs['speculative'])


class ComparisonTests(unittest.TestCase):
    def test_prefetch_comparison(self):
        modes = list(plan('qwen-next', 3, prefetch=True))
        self.assertEqual([m for i, m in modes[::3]], ['default', 'off', 'gated'])
        raw = dict(token_ids=[1, 2], first_token_seconds=3, decode_seconds_per_token=1,
                   host_policy='lru', disk_reads=2, payload_bytes_read=4, peak_reserved_GiB=1,
                   host_budget_bytes=12, gpu_budget_bytes=16, next_prefetch=True,
                   speculative=dict(speculative_issued=4, speculative_used=3, speculative_cancelled=0,
                                    speculative_wasted=1, speculative_wasted_bytes=64))
        base = extract(raw, 'default', 0)
        with self.assertRaises(ValueError):
            extract(raw, 'off', 0)
        with self.assertRaises(ValueError):
            extract(raw, 'gated', 0)
        gated = extract(dict(raw, prefetch_gate={'skipped': 2}), 'gated', 0)
        self.assertEqual(summarize([base, gated])['modes']['gated']['speculative_wasted_bytes'], 64)
