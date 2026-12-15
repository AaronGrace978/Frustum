"""Compare RAM policies and a clairvoyant read floor without any model files.

Use routed expert slots AFTER reserving shared/dense weights. All routed
experts must be the same size. Each decode layer is one atomic request set.
"""
import argparse
import heapq
import json
from pathlib import Path
import random

from cache_policy import simulate
from decode_cache_replay import layers_of


def recorded_slots(evidence):
    sizes = evidence.get('checkpoint_sizes', {})
    cache = evidence.get('expert_cache', {})
    unit = sizes.get('one_routed_expert')
    if not unit or not evidence.get('placement', {}).get('pin_shared'):
        return None, None
    return ((cache['gpu_budget_bytes'] - sizes['shared']) // unit,
            cache['host_budget_bytes'] // unit)


def read_trace(evidence):
    return [[(layer, expert) for layer, experts in layers_of(step) for expert in sorted(experts)]
            for step in evidence['token_timings']
            if step.get('phase') != 'prefill' and ('layers' in step or 'routing' in step)]


def synthetic(seed, passes=64):
    """32 layers, 4/64 active. Mix eight popular experts with a long tail."""
    rng = random.Random(seed)
    steps = []
    for _ in range(passes):
        step = []
        for layer in range(32):
            chosen = set()
            while len(chosen) < 4:
                chosen.add(rng.randrange(8 if rng.random() < 0.65 else 64))
            step.extend((layer, e) for e in sorted(chosen))
        steps.append(step)
    return steps


def minimum_reads(requests, capacity):
    """Belady's MIN with one pooled cache, equal slots and mandatory insertion.

    Ignore copies, layer protection and transfer costs. A real demand cache
    must hold the requested key on GPU, so relaxing these constraints gives
    a lower bound. Heap entries from previous hits are discarded lazily.
    """
    n = len(requests)
    after = [n] * n
    future = {}
    for i in reversed(range(n)):
        key = requests[i]
        after[i] = future.get(key, n)
        future[key] = i
    resident, heap, reads = {}, [], 0
    for i, key in enumerate(requests):
        if key not in resident:
            reads += 1
            if len(resident) == capacity:
                while True:
                    _, stamp, victim = heapq.heappop(heap)
                    if resident.get(victim) == stamp:
                        del resident[victim]
                        break
        resident[key] = i
        heapq.heappush(heap, (-after[i], i, key))
    return reads


def compare(steps, gpu, host, gpu_policy='lru'):
    if gpu < 1 or host < 0 or not steps or not all(steps):
        raise ValueError('Need positive GPU slots, nonnegative RAM slots and nonempty passes')
    requests = [key for step in steps for key in step]
    sizes = dict.fromkeys(requests, 1)
    floor = minimum_reads(requests, gpu + host)
    rows = {}
    for policy in ('lru', 'lfu', 'coverage', 'adaptive'):
        result = simulate(steps, sizes, gpu, host, gpu_policy, host_policy=policy,
                          group=lambda key: key[0])
        reads = sum(r['disk_reads'] for r in result)
        rows[policy] = dict(reads=reads, rereads=reads - len(sizes),
                            above_floor=reads - floor, uploads=len(requests) - sum(
                                r['gpu_hits'] for r in result))
        if policy == 'adaptive':
            rows[policy].update(final_policy=result[-1]['active_policy'], **result[-1]['adaptive'])
    return dict(passes=len(steps), requests=len(requests), compulsory=len(sizes),
                pooled_min_reads=floor, gpu_slots=gpu, host_slots=host,
                gpu_policy=gpu_policy, ram_policies=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--trace', type=Path)
    source.add_argument('--synthetic', type=int, metavar='SEED')
    parser.add_argument('--gpu', type=int, help='routed GPU slots')
    parser.add_argument('--host', type=int, help='routed RAM slots')
    parser.add_argument('--gpu-policy', choices=('lru', 'lfu'))
    args = parser.parse_args()
    evidence = json.loads(args.trace.read_text(encoding='utf-8')) if args.trace else {}
    steps = read_trace(evidence) if args.trace else synthetic(args.synthetic)
    gpu, host = recorded_slots(evidence)
    gpu = args.gpu if args.gpu is not None else gpu
    host = args.host if args.host is not None else host
    if gpu is None or host is None:
        parser.error('Provide --gpu and --host in routed slots for synthetic or unbudgeted traces')
    policy = args.gpu_policy or evidence.get('expert_cache', {}).get('gpu_policy', 'lru')
    try:
        report = compare(steps, gpu, host, policy)
    except ValueError as exc:
        parser.error(str(exc))
    report['source'] = str(args.trace) if args.trace else f'synthetic seed {args.synthetic}'
    report['scope'] = 'Cold demand replay only. Excludes prefill, speculative reads and latency.'
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
