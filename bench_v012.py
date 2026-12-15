"""v0.12 A/B on a real checkpoint: one fresh process per run, greedy, same prompt.

    python bench_v012.py --engine new --tokens 24 --out v12_logs/run.json
    python bench_v012.py --engine old --old-module <path to v0.11 qwen_next_chat.py>

Feature switches come from the environment (FRUSTUM_NEXT_PREFETCH, FRUSTUM_EXPERT_FP8,
FRUSTUM_WARM_GIB, FRUSTUM_QWEN4_MTP), so each run records exactly what it used.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time

import torch

PROMPT = ('Here is a short story draft. Read it and then answer the question at the end.\n\n'
          'Mira kept a lighthouse on a rock two miles from the harbour. Every evening she climbed '
          'the hundred and twelve steps, trimmed the wick, wound the clockwork that turned the lens, '
          'and wrote the weather in a ledger that nobody had read for nine years. One night in late '
          'autumn the fog came in so thick that the beam stopped a few yards from the glass, and she '
          'heard, under the wind, the slow knock of oars. A rowing boat came out of the grey with a '
          'boy in it, soaked and furious, who said the harbour master had sent him to ask why the '
          'light had gone dark. It had not gone dark. She showed him the ledger, the lens, the '
          'clockwork, and the boy sat on the bottom step and laughed until he cried, because the '
          'harbour master was his father and had been asleep in his chair since supper. '
          'They wrote the night into the ledger together, and in the morning the fog lifted and the '
          'whole town could see the lighthouse standing exactly where it had always been.\n\n'
          'Question: In two sentences, what is the story about and what is its tone?')


def load(engine, old_module):
    if engine == 'old':
        spec = importlib.util.spec_from_file_location('qwen_next_old', old_module)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, module.QwenNext
    if engine == 'qwen4':
        import qwen4_chat
        return qwen4_chat, qwen4_chat.Qwen4
    import qwen_next_chat
    return qwen_next_chat, qwen_next_chat.QwenNext


@torch.inference_mode()
def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--engine', choices=('old', 'new', 'qwen4'), default='new')
    parser.add_argument('--old-module', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--tokens', type=int, default=24)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    module, Engine = load(args.engine, args.old_module)
    root = Path(os.environ.get('FRUSTUM_MODELS', 'G:/Models'))
    folder = args.model or root / ('Qwen4-35B-A3B' if args.engine == 'qwen4' else 'Qwen3-Next-80B-A3B-Instruct')
    free, total = torch.cuda.mem_get_info()
    cap, weights, host = module.budgets(free, total, 'auto')
    torch.cuda.set_per_process_memory_fraction(min(cap / total, 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    began = time.perf_counter()
    model = Engine(folder, weights, host, cap_bytes=cap)
    load_seconds = time.perf_counter() - began
    warmed, warm_seconds = 0, 0.0
    if hasattr(model, 'warm'):
        began = time.perf_counter()
        warmed = model.warm()
        warm_seconds = time.perf_counter() - began
    tok_path = folder / 'tokenizer.json'
    if args.engine == 'qwen4':
        tok_path = module.tokenizer_path(folder)
        prompt = module.qwen4_prompt([dict(role='user', content=PROMPT)])
    else:
        prompt = module.qwen_prompt([dict(role='user', content=PROMPT)])
    tok = Tokenizer.from_file(str(tok_path))
    ids = tok.encode(prompt, add_special_tokens=False).ids
    torch.cuda.synchronize()
    stamps = []
    began = time.perf_counter()
    if hasattr(model, 'generate'):
        from frustum_runtime import Sampler

        def on_token(out):
            torch.cuda.synchronize()
            stamps.append(time.perf_counter() - began)
        out, first = model.generate(ids, args.tokens, Sampler(), set(module.EOS), on_token=on_token)
    else:
        out, current = [], ids
        for _ in range(args.tokens):
            token = int(model.forward(current).argmax())
            torch.cuda.synchronize()
            stamps.append(time.perf_counter() - began)
            if token in module.EOS:
                break
            out.append(token)
            current = [token]
        first = stamps[0]
    decode = (stamps[-1] - stamps[0]) / max(1, len(stamps) - 1) if len(stamps) > 1 else None
    stats = model.metrics()
    record = dict(engine=args.engine, model=folder.name, prompt_tokens=len(ids), reply=tok.decode(out), token_ids=out,
                  load_seconds=round(load_seconds, 1), warmed_experts=warmed, warm_seconds=round(warm_seconds, 1),
                  first_token_seconds=round(first, 2), decode_seconds_per_token=round(decode, 3) if decode else None,
                  env={k: os.environ[k] for k in (
                      'FRUSTUM_PREFETCH_GATE', 'FRUSTUM_ADAPTIVE', 'FRUSTUM_COVERAGE',
                      'FRUSTUM_PACKED_ROUTES', 'FRUSTUM_NEXT_PREFETCH',
                      'FRUSTUM_EXPERT_FP8', 'FRUSTUM_WARM_GIB', 'FRUSTUM_QWEN4_MTP',
                      'FRUSTUM_READER', 'FRUSTUM_COALESCE', 'FRUSTUM_ASYNC_UPLOAD',
                      'FRUSTUM_PROTECT_LAYER') if k in os.environ},
                  adaptive=stats.get('adaptive'), next_prefetch=stats.get('next_prefetch'),
                  prefetch_gate=stats.get('prefetch_gate'),
                  packed_routes=stats.get('packed_routes'), host_policy=stats.get('host_policy'),
                  payload_bytes_read=stats.get('payload_bytes_read'),
                  host_budget_bytes=stats.get('host_budget_bytes'), gpu_budget_bytes=stats.get('gpu_budget_bytes'),
                  gpu_hits=stats.get('gpu_hits'), host_hits=stats.get('host_hits'), disk_reads=stats.get('disk_reads'),
                  fp8_hits=stats.get('fp8_hits'), speculative=stats.get('speculative'),
                  mtp_drafts=stats.get('mtp_drafts'), mtp_accepted=stats.get('mtp_accepted'),
                  peak_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 2))
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    if hasattr(model, 'save_hot'):
        model.save_hot()
    model.close()


if __name__ == '__main__':
    main()
