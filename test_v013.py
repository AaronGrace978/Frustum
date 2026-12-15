"""CPU regression tests for routing and paired benchmark reports."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from bench_v013 import extract, plan, summarize
from frustum_runtime import ExpertRuntime


class RouteTests(unittest.TestCase):
    @torch.inference_mode()
    def test_packed_matches_reference_without_where(self):
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            for dtype in (torch.float32, torch.bfloat16):
                for count in (1, 2, 17, 70):
                    for normalized in (False, True):
                        with self.subTest(device=device, dtype=dtype, count=count, normalized=normalized):
                            self.check_route(device, dtype, count, normalized)

    def check_route(self, device, dtype, count, normalized):
        rng = torch.Generator().manual_seed(17)
        x = torch.randn(count, 32, generator=rng).to(device, dtype)
        router = torch.randn(16, 32, generator=rng).to(device, dtype)
        model = ExpertRuntime()
        model.top_k, model.norm_topk = 5, normalized
        model.fp8, model.next_prefetch = None, False
        model.store = SimpleNamespace(cache={(0, i) for i in range(0, 16, 3)},
                                      ram={(0, i) for i in range(1, 16, 3)},
                                      begin_layer=lambda keys: None, prefetch=lambda keys: None)
        order = []
        model.expert_weights = lambda key: order.append(key) or (key[1] + 1)
        def run(packed):
            model.usage = Counter()
            model.packed_routes = packed
            order.clear()
            result = model.route(x, 0, router, lambda rows, scale: rows * scale)
            return result, list(order), model.usage
        expected, keys, usage = run(False)
        with patch.object(torch, 'where', side_effect=AssertionError('dynamic nonzero')):
            got, visited, counts = run(True)
        self.assertTrue(torch.equal(expected, got))
        self.assertEqual(keys, visited)
        self.assertEqual(usage, counts)


class BenchmarkTests(unittest.TestCase):
    def test_balanced_order(self):
        self.assertEqual(len(list(plan('deepseek', 4))), 8)
        self.assertEqual([mode for _, mode in list(plan('qwen4', 4))[::4]],
                         ['default', 'coverage', 'packed', 'both'])

    def test_reports(self):
        cache = dict(host_policy='lru', disk_reads=10, payload_bytes_read=100,
                     host_budget_bytes=1000, gpu_budget_bytes=200)
        data = dict(peak_reserved_GiB=1, token_ids=[0, 1])
        base = extract(dict(data, expert_cache=cache,
                            summary=dict(first_token_seconds=1, mean_decode_seconds=2)), 'default', 0)
        candidate = extract(dict(data, **cache, packed_routes=True, first_token_seconds=2,
                                 decode_seconds_per_token=1.5), 'packed', 0)
        report = summarize([base, candidate])
        self.assertEqual(report['modes']['packed']['paired_decode_reduction_pct'], 25)
        candidate['token_ids'] = [0, 3]
        report = summarize([base, candidate])
        self.assertFalse(report['identical_tokens'])
        self.assertIsNone(report['modes']['packed']['paired_decode_reduction_pct'])
        with self.assertRaises(ValueError):
            extract(dict(data, **cache), 'coverage', 0)
