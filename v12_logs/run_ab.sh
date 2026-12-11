#!/bin/bash
# v0.12 A/B on Qwen3-Next-80B (greedy, 24 tokens, fresh process per run, warm start off unless noted).
set -u
cd "$(dirname "$0")/.."
P="C:/Users/AGrac/Documents/Codex/2026-11-13/new-chat-3/Frusium_loader/.venv-cuda/Scripts/python.exe"
# v0.11 engine for the A/B: git show acbce5c:qwen_next_chat.py > /tmp/qwen_next_chat_v011.py
OLD="${OLD_MODULE:?set OLD_MODULE to the v0.11 qwen_next_chat.py}"
export PYTHONUTF8=1 FRUSTUM_READER=unbuffered FRUSTUM_STATE_DIR="$PWD/v12_logs/state" FRUSTUM_WARM_GIB=0
run() { name=$1; shift; echo "== $name"; env "$@" "$P" bench_v012.py --tokens 24 --out "v12_logs/$name.json" > "v12_logs/$name.log" 2>&1; grep -E '"(first_token_seconds|decode_seconds_per_token|disk_reads|fp8_hits)"' "v12_logs/$name.json"; }
for round in 1 2; do
  :
    env "$P" bench_v012.py --engine old --old-module "$OLD" --tokens 24 --out "v12_logs/r${round}_old.json" > "v12_logs/r${round}_old.log" 2>&1
  echo "== r${round}_old"; grep -E '"(first_token_seconds|decode_seconds_per_token|disk_reads)"' "v12_logs/r${round}_old.json"
  run "r${round}_new_noprefetch" FRUSTUM_NEXT_PREFETCH=0
  run "r${round}_new_prefetch"   FRUSTUM_NEXT_PREFETCH=1
  run "r${round}_new_fp8"        FRUSTUM_NEXT_PREFETCH=1 FRUSTUM_EXPERT_FP8=1
done
run "warm_start" FRUSTUM_NEXT_PREFETCH=1 FRUSTUM_WARM_GIB=4
echo DONE
