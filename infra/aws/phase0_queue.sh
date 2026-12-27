#!/usr/bin/env bash
# Runs ON the instance, after the `poc` tmux session: the rest of Phase 0, one
# stage at a time (one GPU, and benchmarks must not share the CPU).
#   ec2.sh run queue "bash ~/fd-tools/infra/aws/phase0_queue.sh"
# A failed stage is recorded in results/queue/status.txt and the queue goes on.
# If the S/R smoke test fails, the fastdecode_sr arm is dropped everywhere.
set -uo pipefail
cd ~/fd-sr || exit 1
# shellcheck source=/dev/null
source .venv/bin/activate

THREADS=30
VICUNA=lmsys/vicuna-7b-v1.5
QWEN=Qwen/Qwen3-8B
R=results/queue
mkdir -p "$R"
note() { echo "$(date +%H:%M:%S) $*" | tee -a "$R/status.txt"; }

while tmux has-session -t poc 2>/dev/null; do sleep 10; done
note "queue start"

# stage <name> <timeout> <cmd...>: log to $R/<name>.log, record pass/fail.
stage() {
  local name="$1" limit="$2" rc; shift 2
  note "BEGIN $name"
  timeout -k 30 "$limit" "$@" >"$R/$name.log" 2>&1; rc=$?
  if [[ $rc -eq 0 ]]; then note "OK    $name"; else note "FAIL  $name (exit $rc; 124 = timeout, possible deadlock)"; fi
  pkill -f -- --_child 2>/dev/null; sleep 5   # free the GPU after a timeout
  return $rc
}

# bench <name> <model> <gpu_kv> <cpu_kv> <arms>: 4 sessions/arm, 1 run each.
bench() {
  stage "$1" 4h python scripts/bench.py --model "$2" --gpu-kv-gib "$3" --cpu-kv-gib "$4" \
    --arms "$5" --sessions 4 --runs-per-session 1 --cpu-threads "$THREADS" \
    --max-num-seqs 128 --num-prompts 128 --input-len 256 --output-len 512 --out "$R/$1.jsonl"
  local ref
  for ref in ${5//,/ }; do
    python scripts/analyze.py "$R/$1.jsonl" --ref "$ref"
  done >"$R/$1.analysis.txt" 2>&1
}

correct() {  # <name> <model> <arms> <limit> <max_tokens>
  stage "$1" 90m python scripts/check_correctness.py --task tokens --model "$2" \
    --ref baseline_eager --arms "$3" --limit "$4" --max-tokens "$5" \
    --gpu-kv-gib 0.25 --cpu-kv-gib 8 --cpu-threads "$THREADS" --outdir "$R/$1"
}

# Largest GPU KV (GiB) at which both arms survive a full 128-request load.
natural_kv() {  # <tag> <model> <candidates...>
  local tag="$1" model="$2" g; shift 2
  for g in "$@"; do
    if stage "natkv-$tag-$g" 20m python scripts/bench.py --model "$model" --arms baseline,fastdecode \
         --sessions 1 --runs-per-session 1 --gpu-kv-gib "$g" --cpu-kv-gib 32 --cpu-threads "$THREADS" \
         --max-num-seqs 128 --num-prompts 128 --input-len 256 --output-len 32 \
         --out "$R/natkv-$tag-$g.jsonl" >&2; then echo "$g"; return 0; fi
  done
  return 1
}

# --- PR #1 on vicuna (Task 5)
SR=,fastdecode_sr
correct sr-smoke "$VICUNA" fastdecode_sr 64 128
if grep -q "micro-batch runner enabled" "$R/sr-smoke.log" \
   && grep -qE "S/R: [1-9][0-9]* of the last 50 steps micro-batched" "$R/sr-smoke.log" \
   && grep -q "^OK\|OK    sr-smoke" "$R/status.txt"; then note "S/R smoke gate: pass"
else note "S/R smoke gate: FAIL, dropping fastdecode_sr"; SR=; fi
correct sr-correctness "$VICUNA" "baseline_alt,fastdecode_eager$SR" 128 256
bench sr-tiered "$VICUNA" 1.0 32 "baseline,baseline_eager,fastdecode_eager$SR"

# --- stock vLLM with all the GPU memory it can use (Task 4 Step 3)
if NAT="$(natural_kv vicuna "$VICUNA" 8 7 6 5 4)"; then
  note "vicuna natural GPU KV = $NAT GiB"
  bench natural "$VICUNA" "$NAT" 32 "baseline,fastdecode$SR"
fi

# --- GQA model
correct qwen-correctness "$QWEN" "baseline_alt,fastdecode_eager$SR" 128 256
bench qwen-tiered "$QWEN" 1.0 32 "baseline,baseline_eager,fastdecode_eager$SR"
if QNAT="$(natural_kv qwen "$QWEN" 5 4 3 2)"; then
  note "qwen natural GPU KV = $QNAT GiB"
  bench qwen-natural "$QWEN" "$QNAT" 32 "baseline,fastdecode$SR"
fi

# --- paper-like placement, overhead, performance-model sweep
[[ -n "$SR" ]] && bench sr-cpu-heavy "$VICUNA" 0.25 32 "fastdecode_eager$SR"
[[ -n "${NAT:-}" ]] && bench overhead "$VICUNA" "$NAT" 32 "baseline_pw,fd_c0"
if [[ -n "${NAT:-}" ]]; then
  for B in 8 16 32 64 128; do
    # 128 x (32 + output) tokens must fit in GPU KV, so keep outputs short.
    stage "sweep-$B" 20m python scripts/bench.py --model "$VICUNA" --arms fd_c0,baseline_eager \
      --sessions 1 --runs-per-session 3 --num-prompts "$B" --max-num-seqs "$B" \
      --input-len 32 --output-len 64 --gpu-kv-gib "$NAT" --cpu-threads "$THREADS" --out "$R/sweep.jsonl"
  done
fi
note "queue done"
