"""Paired, fresh-process benchmark. Requires a local checkpoint and CUDA.

    python bench_v013.py --engine deepseek --model PATH --runs 4 --tokens 48
    python bench_v013.py --engine qwen-next --model PATH --runs 4 --tokens 48
    python bench_v013.py --engine qwen4 --model PATH --runs 4 --tokens 48

Raw evidence includes prompts and output. Use the fixed public prompts here.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MODES = {'default': ('0', '0'), 'coverage': ('1', '0'), 'packed': ('0', '1'), 'both': ('1', '1'),
         'adaptive': ('0', '0'), 'off': ('0', '0'), 'gated': ('0', '0')}


def command(engine, model, tokens, output):
    if engine == 'deepseek':
        return [sys.executable, str(HERE / 'frustum_chat.py'), '--model', str(model),
                '--temperature', '0', '--max-new-tokens', str(tokens), '--trace-routing',
                '--prompt', 'Explain how a heat pump works in three paragraphs.', '--evidence', str(output)]
    return [sys.executable, str(HERE / 'bench_v012.py'), '--engine', 'new' if engine == 'qwen-next' else 'qwen4',
            '--model', str(model), '--tokens', str(tokens), '--out', str(output)]


def plan(engine, runs, adaptive=False, prefetch=False):
    modes = ['default', 'coverage']
    if prefetch:
        modes = ['default', 'off', 'gated']
    elif adaptive:
        modes.append('adaptive')
    elif engine != 'deepseek':
        modes.extend(['packed', 'both'])
    for i in range(runs):
        # Rotate first position. Each mode runs in every position over a full cycle.
        start = i % len(modes)
        for mode in modes[start:] + modes[:start]:
            yield i, mode


def extract(data, mode, repetition):
    cache = data.get('expert_cache', data)
    timing = data.get('summary', data)
    expected = 'coverage' if MODES[mode][0] == '1' else 'lru'
    if mode == 'adaptive':
        valid = cache.get('adaptive') is not None and cache['host_policy'] in ('lru', 'coverage')
    else:
        valid = cache.get('adaptive') is None and cache['host_policy'] == expected
    if 'next_prefetch' in data:
        valid &= data['next_prefetch'] == (mode != 'off')
        valid &= (data.get('prefetch_gate') is not None) == (mode == 'gated')
    if not valid or bool(data.get('packed_routes')) != (MODES[mode][1] == '1'):
        raise ValueError(f'{mode} switches did not take effect')
    return dict(mode=mode, repetition=repetition, token_ids=data['token_ids'],
                host_policy=cache['host_policy'], adaptive=cache.get('adaptive'),
                speculation=data.get('speculative'), prefetch_gate=data.get('prefetch_gate'),
                first_s=timing['first_token_seconds'],
                decode_s=timing.get('mean_decode_seconds', timing.get('decode_seconds_per_token')),
                reads=cache['disk_reads'], expert_bytes=cache['payload_bytes_read'],
                peak_gib=data['peak_reserved_GiB'], host_budget=cache['host_budget_bytes'],
                gpu_budget=cache['gpu_budget_bytes'])


def summarize(rows):
    identical = bool(rows[0]['token_ids']) and all(r['token_ids'] == rows[0]['token_ids'] for r in rows)
    report = dict(identical_tokens=identical, modes={})
    baseline = {r['repetition']: r for r in rows if r['mode'] == 'default'}
    for mode in MODES:
        group = [r for r in rows if r['mode'] == mode]
        if not group:
            continue
        stats = {}
        for field in ('first_s', 'decode_s', 'reads', 'expert_bytes', 'peak_gib'):
            values = [r[field] for r in group]
            stats[field] = median(values) if None not in values else None
        stats['runs'] = len(group)
        if all(r.get('speculation') for r in group):
            for field in ('issued', 'used', 'wasted', 'cancelled', 'wasted_bytes'):
                name = 'speculative_' + field
                stats[name] = median(r['speculation'][name] for r in group)
        if mode == 'adaptive':
            stats['windows'] = sum(r['adaptive']['windows'] for r in group)
            stats['switches'] = sum(r['adaptive']['switches'] for r in group)
        stats['paired_decode_reduction_pct'] = None
        if identical and all(r['decode_s'] and baseline[r['repetition']]['decode_s'] for r in group):
            stats['paired_decode_reduction_pct'] = round(median(
                100 * (1 - r['decode_s'] / baseline[r['repetition']]['decode_s']) for r in group), 2)
        report['modes'][mode] = stats
    report['budgets_changed'] = len({(r['gpu_budget'], r['host_budget']) for r in rows}) > 1
    report['ram_disabled'] = any(not r['host_budget'] for r in rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--engine', choices=('deepseek', 'qwen-next', 'qwen4'), required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--runs', type=int, default=4)
    parser.add_argument('--tokens', type=int, default=48)
    parser.add_argument('--output', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prefetch', action='store_true',
                       help='Compare Qwen prefetch on, off and rank-gated with RAM LRU')
    group.add_argument('--adaptive', action='store_true',
                        help='Compare LRU, coverage and adaptive RAM with packed routes off')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.prefetch and args.engine == 'deepseek':
        parser.error('--prefetch applies to Qwen engines only')
    if args.runs < 1 or args.tokens < 2:
        parser.error('Need at least one repetition and two tokens')
    model = args.model.resolve()
    folder = (args.output or HERE / 'bench_runs' / time.strftime('%Y%m%d_%H%M%S')).resolve()
    if not args.dry_run:
        if not model.is_dir():
            parser.error('Model directory is missing')
        folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, mode in plan(args.engine, args.runs, args.adaptive, args.prefetch):
        coverage, packed = MODES[mode]
        output = folder / f'{i}_{mode}.json'
        cmd = command(args.engine, model, args.tokens, output)
        print(f'{i + 1}/{args.runs} {mode} -> {output}', flush=True)
        if args.dry_run:
            continue
        env = dict(os.environ, FRUSTUM_ADAPTIVE='1' if mode == 'adaptive' else '0',
                   FRUSTUM_NEXT_PREFETCH='0' if mode == 'off' else '1',
                   FRUSTUM_PREFETCH_GATE='1' if mode == 'gated' else '0',
                   FRUSTUM_COVERAGE=coverage, FRUSTUM_PACKED_ROUTES=packed,
                   FRUSTUM_SAVED_CHATS='0', FRUSTUM_WARM_GIB='0', FRUSTUM_SAVE_HOT='0',
                   FRUSTUM_EXPERT_FP8='0', FRUSTUM_QWEN4_MTP='0', PYTHONUTF8='1')
        with output.with_suffix('.log').open('x', encoding='utf-8') as log:
            subprocess.run(cmd, env=env, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=True)
        rows.append(extract(json.loads(output.read_text(encoding='utf-8')), mode, i))
    if rows:
        report = summarize(rows)
        print(json.dumps(report, indent=2))
        (folder / 'report.json').write_text(json.dumps(dict(engine=args.engine, rows=rows, report=report),
                                                       indent=2), encoding='utf-8')
        if not report['identical_tokens']:
            raise SystemExit('Empty or different token sequences. Inspect raw evidence before comparing speed.')


if __name__ == '__main__':
    main()
