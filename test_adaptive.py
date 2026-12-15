"""Exercise the same RAM policy in replay, real threaded CPU cache and benchmark reports."""
from itertools import groupby
import os
import random
import unittest
from unittest.mock import patch

from bench_v013 import extract, plan, summarize
from cache_policy import simulate
from coverage_replay import synthetic
from selftest_v07 import Fixture


def replay(steps, gpu, host, policy='lru'):
    sizes = {key: 1 for step in steps for key in step}
    return simulate(steps, sizes, gpu, host, policy, host_policy='adaptive', group=lambda key: key[0])


class AdaptiveTests(unittest.TestCase):
    def test_change_of_workload_both_directions(self):
        first = synthetic(0, 16)
        second = [[(i, 1000 + e) for i in range(32) for e in range(5)] for _ in range(16)]
        result = replay(first + second, 128, 256)
        self.assertEqual([r['active_policy'] for r in result[:4]], ['lru'] * 4)
        self.assertEqual(result[4]['active_policy'], 'coverage')
        self.assertEqual(result[-1]['active_policy'], 'lru')
        self.assertEqual(result[-1]['adaptive']['switches'], 2)
        self.assertEqual(result[-1]['disk_reads'], 0)
        # Future requests cannot change a decision made in the prefix.
        self.assertEqual(result[:16], replay(first, 128, 256))

    def test_no_ram_and_no_difference(self):
        steps = [[(i, 0) for i in range(16)]] * 12
        for host in (0, 16):
            last = replay(steps, 2, host)[-1]
            self.assertEqual(last['adaptive']['switches'], 0)
            self.assertEqual(last['disk_reads'], 0 if host else 16)

    def test_benchmark_verifies_switches_and_rotates(self):
        self.assertEqual([m for _, m in list(plan('qwen4', 3, True))[::3]],
                         ['default', 'coverage', 'adaptive'])
        raw = dict(token_ids=[1, 2], first_token_seconds=3, decode_seconds_per_token=1,
                   host_policy='lru', disk_reads=2, payload_bytes_read=4, peak_reserved_GiB=1,
                   host_budget_bytes=12, gpu_budget_bytes=16)
        with self.assertRaises(ValueError):
            extract(raw, 'adaptive', 0)
        base = extract(raw, 'default', 0)
        raw['adaptive'] = dict(windows=3, switches=2)
        with self.assertRaises(ValueError):
            extract(raw, 'default', 0)
        report = summarize([base, extract(raw, 'adaptive', 0)])
        self.assertEqual(report['modes']['adaptive']['switches'], 2)


class AdaptiveLiveTests(Fixture):
    def test_exact_replay_and_no_extra_reads(self):
        rng = random.Random(0)
        steps = [[(i, e) for i in range(4) for e in sorted(rng.sample(range(8), 2))]
                 for _ in range(40)]
        for policy in ('lru', 'lfu'):
            with patch.dict(os.environ, FRUSTUM_ADAPTIVE='1', FRUSTUM_COVERAGE='1'):
                cache = self.make(5, 11, gpu_policy=policy, io_threads=2, protect_layer=True)
            expected = replay(steps, 5, 11, policy)
            for step, record in zip(steps, expected):
                before = {k: id(v) for k, v in cache.ram.items()}
                cache.new_pass()
                self.assertEqual(before, {k: id(v) for k, v in cache.ram.items()})
                self.assertEqual(cache.host.policy, record['active_policy'])
                reads = cache.disk_reads
                for _, layer in groupby(step, lambda key: key[0]):
                    keys = list(layer)
                    cache.begin_layer(keys)
                    cache.prefetch(keys)
                    for key in keys:
                        self.check(cache, key, cache.get(key))
                self.assertEqual(cache.disk_reads - reads, record['disk_reads'])
                self.assertEqual(cache.reader.bytes_read, cache.disk_reads * 384)
            self.assertGreater(cache.stats()['adaptive']['switches'], 0)

    def test_budget_change_invalidates_shadow(self):
        free = [10000]
        cache = self.make(1, 4, host_policy='adaptive', ram_probe=lambda: free[0], ram_floor_bytes=2000)
        cache.new_pass()
        for i in range(4):
            cache.get((0, i))
        free[0] = 2000 - 2 * 384
        cache.new_pass()
        self.assertEqual(cache.adaptive.shadow.order, cache.host.order)
        self.assertEqual(cache.host.used, 2 * 384)
        self.assertEqual(cache.adaptive.stats()['budget_resets'], 1)
        self.assertEqual(cache.adaptive.requests, 0)
