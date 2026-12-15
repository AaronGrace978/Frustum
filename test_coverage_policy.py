"""CPU checks for the v0.13 cache, replay bound and state defaults."""
from functools import lru_cache
from itertools import groupby, product
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cache_policy import CoverageTier, Frequency, Tier
from coverage_replay import compare, minimum_reads, recorded_slots
from frustum_runtime import ExpertRuntime
from selftest_v07 import Fixture


class PolicyTests(unittest.TestCase):
    def test_slots_reserve_pinned_and_use_final_ram_budget(self):
        self.assertEqual(recorded_slots({}), (None, None))
        data = dict(checkpoint_sizes=dict(one_routed_expert=10, shared=22),
                    placement=dict(pin_shared=True),
                    expert_cache=dict(gpu_budget_bytes=100, host_budget_bytes=31))
        self.assertEqual(recorded_slots(data), (7, 3))

    def test_heap_matches_scan_under_promotions_and_evictions(self):
        rng = random.Random(13)
        gpu, f = Tier(8), Frequency()
        host = CoverageTier(16, gpu)
        for i in range(2000):
            if i % 7 == 0:
                f.tick()
            key = rng.randrange(30)
            f.touch(key)
            if key not in gpu:
                if key in host:
                    host.touch(key)
                elif host.admit(key, 1, f) is not None:
                    host.add(key, 1)
                gpu.make_room(1, f)
                gpu.add(key, 1)
            protected = set(rng.sample(range(30), 6))
            self.assertEqual(host.victim(f, protected), Tier.victim(host, f, protected))
            self.assertLessEqual(len(host._heap), 3 * len(host) + 64)

    def test_floor_matches_exhaustive_eviction(self):
        for capacity in (1, 2, 3):
            for sequence in product(range(3), repeat=6):
                @lru_cache(None)
                def opt(i, resident):
                    if i == len(sequence):
                        return 0
                    x = sequence[i]
                    if x in resident:
                        return opt(i + 1, resident)
                    if len(resident) < capacity:
                        return 1 + opt(i + 1, resident | {x})
                    return 1 + min(opt(i + 1, resident - {y} | {x}) for y in resident)
                self.assertEqual(minimum_reads(sequence, capacity), opt(0, frozenset()))

    def test_duplicate_discount_follows_gpu_and_respects_protection(self):
        gpu, f = Tier(1), Frequency()
        host = CoverageTier(2, gpu)
        for key in 'abc':
            f.touch(key)
        host.add('a', 1)
        host.add('b', 1)
        gpu.add('a', 1)
        self.assertEqual(host.victim(f), 'a')
        self.assertIsNone(host.admit('c', 1, f, {'a'}))
        gpu.remove('a')
        gpu.add('b', 1)
        self.assertEqual(host.admit('c', 1, f), ['b'])
        self.assertEqual(host.used, 1)


class LiveReplayTests(Fixture):
    def test_demand_replay_matches_bytes_and_counts(self):
        rng = random.Random(13)
        steps = [[(layer, e) for layer in range(4) for e in sorted(rng.sample(range(8), 2))]
                 for _ in range(30)]
        for policy in ('lru', 'lfu'):
            with patch.dict(os.environ, FRUSTUM_COVERAGE='1'):
                cache = self.make(5, 11, gpu_policy=policy, io_threads=2, protect_layer=True)
            self.assertEqual(cache.host.policy, 'coverage')
            for step in steps:
                cache.new_pass()
                for _, keys in groupby(step, lambda key: key[0]):
                    keys = list(keys)
                    cache.begin_layer(keys)
                    cache.prefetch(keys)
                    for key in keys:
                        self.check(cache, key, cache.get(key))
            report = compare(steps, 5, 11, policy)
            expected = report['ram_policies']['coverage']
            self.assertEqual(cache.disk_reads, expected['reads'])
            self.assertEqual(cache.upload_bytes, expected['uploads'] * 384)
            self.assertGreaterEqual(cache.disk_reads, report['pooled_min_reads'])


class StateTests(unittest.TestCase):
    def test_persistence_is_opt_in(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {'FRUSTUM_STATE_DIR': folder}, clear=True):
            model = ExpertRuntime()
            model.device = torch.device('cpu')
            model.MODEL_ID = 'fixture'
            model.tokens = [101, 102]
            model.kv, model.conv, model.state = {}, {}, {}
            model.reset = lambda: model.tokens.clear()
            model.setup_runtime(10, 100)
            model.usage[(1, 2)] = 3
            model.save_hot()
            self.assertIsNone(model.save_conversation())
            self.assertEqual(list(Path(folder).iterdir()), [])
            os.environ['FRUSTUM_SAVED_CHATS'] = '1'
            model.setup_runtime(10, 100)
            self.assertTrue(model.save_conversation().exists())
            model.tokens = []
            self.assertEqual(model.restore_conversation([101, 102, 103]), 2)
            self.assertEqual(model.tokens, [101, 102])
            os.environ['FRUSTUM_SAVED_CHATS'] = '0'
            model.setup_runtime(10, 100)
            model.tokens = []
            self.assertEqual(model.restore_conversation([101, 102, 103]), 0)
