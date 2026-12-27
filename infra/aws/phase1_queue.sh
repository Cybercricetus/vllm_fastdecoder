#!/usr/bin/env bash
# Runs ON the instance: Phase 1 GPU checks, token parity, then the benchmarks.
#   ec2.sh run queue "bash ~/fd-036/infra/aws/phase1_queue.sh"
# A failed check stops the queue, so no benchmark time is spent on wrong output.
# The last status line is always "queue done" or "queue STOPPED: <why>".
set -uo pipefail
NEW=~/fd-036      # vLLM 0.36.0
OLD=~/fd-sr       # vLLM 0.31.0, as in Phase 0: the control
R="$NEW/results/queue"
THREADS=30
VICUNA=lmsys/vicuna-7b-v1.5
QWEN=Qwen/Qwen3-8B
SMOKE="$R/sr-smoke.log"
mkdir -p "$R"
note() { echo "$(date +%H:%M:%S) $*" | tee -a "$R/status.txt"; }
stop() { note "queue STOPPED: $*"; exit 1; }

use() { { cd "$1" && source .venv/bin/activate; } || stop "no environment in $1"; }

# stage <name> <timeout> <cmd...>: log to $R/<name>.log, record pass/fail.
stage() {
  local name="$1" limit="$2" rc; shift 2
  note "BEGIN $name"
  timeout -k 30 "$limit" "$@" >"$R/$name.log" 2>&1; rc=$?
  if [[ $rc -eq 0 ]]; then note "OK    $name"; else note "FAIL  $name (exit $rc; 124 = timeout, possible deadlock)"; fi
  pkill -f -- --_child 2>/dev/null; sleep 5   # free the GPU after a timeout
  return $rc
}

# correct <name> <model> <ref> <arms> <block_size> <limit> <max_tokens>
correct() {
  stage "$1" 40m python scripts/check_correctness.py --task tokens --model "$2" \
    --ref "$3" --arms "$4" --block-size "$5" --limit "$6" --max-tokens "$7" \
    --gpu-kv-gib 0.25 --cpu-kv-gib 8 --cpu-threads "$THREADS" --outdir "$R/$1" || stop "$1 did not finish"
  grep -E "exact [0-9]+/|^PASS|^CHECK" "$R/$1.log" | sed 's/^/         /' | tee -a "$R/status.txt"
  local arm
  for arm in ${4//,/ }; do
    [[ "$arm" == fastdecode* ]] || continue
    grep -qE "^ *$arm vs .*FAIL 0," "$R/$1.log" || stop "$1: $arm has wrong tokens or no result"
  done
}

# bench <name> <model> <gpu_kv> [extra args]: 4 sessions per arm, 1 run each.
bench() {
  local name="$1" model="$2" kv="$3" ref; shift 3
  stage "$name" 4h python scripts/bench.py --model "$model" --gpu-kv-gib "$kv" --cpu-kv-gib 32 \
    --arms baseline,fastdecode,fastdecode_sr --sessions 4 --runs-per-session 1 \
    --cpu-threads "$THREADS" --max-num-seqs 128 --num-prompts 128 \
    --input-len 256 --output-len 512 --out "$R/$name.jsonl" "$@"
  for ref in baseline fastdecode; do
    python scripts/analyze.py "$R/$name.jsonl" --ref "$ref"
  done >"$R/$name.analysis.txt" 2>&1
}

note "queue start"
use "$NEW"

# --- Task 6: the real CUDA kernels, the pipeline, and vLLM's default settings
for bs in 16 64; do
  for kvh in 32 8; do
    stage "selftest-b$bs-kvh$kvh" 10m python scripts/gpu_selftest.py --block-size "$bs" --kv-heads "$kvh" \
      || stop "GPU self-test, block size $bs, $kvh KV heads"
  done
done
correct sr-smoke "$VICUNA" baseline_eager fastdecode_sr 16 64 128
grep -q "micro-batch runner enabled" "$SMOKE" || stop "the micro-batch runner was never built"
grep -qE "S/R: [1-9][0-9]* of the last 50 steps micro-batched" "$SMOKE" || stop "no step was micro-batched"
FASTDECODE_CPU_KV_GB=16 FASTDECODE_CPU_THREADS=$THREADS FASTDECODE_STATS=1 \
  stage defaults 15m python infra/aws/phase1_defaults.py || stop "default settings"
grep -q "Disabling the extensible KV cache: FastDecode" "$R/defaults.log" || stop "extensible KV cache left on"
grep -q "block_size=64" "$R/defaults.log" || stop "default block size is not 64"
grep -E "SAMPLE|DEFAULTS" "$R/defaults.log" | cut -c1-200 | tee -a "$R/status.txt"

# --- Task 7: token parity
for bs in 16 64; do
  correct "parity-vicuna-b$bs" "$VICUNA" baseline_eager baseline_alt,fastdecode_eager,fastdecode_sr "$bs" 128 256
  correct "parity-qwen-b$bs" "$QWEN" baseline_eager baseline_alt,fastdecode_eager,fastdecode_sr "$bs" 128 256
done
correct parity-graphs-b64 "$VICUNA" baseline baseline_alt,fastdecode 64 128 256
note "parity done"

# --- Task 8: benchmarks, with 0.31.0 on the same machine as the control
bench natural "$QWEN" 5 --block-size 16
bench natural-64 "$QWEN" 5 --block-size 64
use "$OLD"
bench control-031 "$QWEN" 5
use "$NEW"
bench tiered "$VICUNA" 1.0 --block-size 16
note "queue done"
