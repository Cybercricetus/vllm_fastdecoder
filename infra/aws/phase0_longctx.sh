#!/usr/bin/env bash
# Runs ON the instance, after the `queue` tmux session: long-context runs on the
# GQA model (Qwen3-8B, 144 KiB of KV per token).
#   ec2.sh run longctx "bash ~/fd-tools/infra/aws/phase0_longctx.sh"
# Both lengths use the same GPU KV size, so only the context length changes.
# Always ends with "longctx done" in results/queue/status.txt, even on failure:
# the Mac-side waiter stops the instance when it sees that line.
set -uo pipefail
cd ~/fd-sr || exit 1
R=results/queue
mkdir -p "$R"
note() { echo "$(date +%H:%M:%S) $*" | tee -a "$R/status.txt"; }
trap 'note "longctx done"' EXIT

while tmux has-session -t queue 2>/dev/null; do sleep 10; done
# shellcheck source=/dev/null
source .venv/bin/activate
note "longctx start"

QWEN=Qwen/Qwen3-8B
ARMS=baseline,fastdecode
grep -q "S/R smoke gate: pass" "$R/status.txt" && ARMS+=,fastdecode_sr

# run <name> <timeout> <sessions> <gpu_kv> <prompts> <input_len> <output_len>
run() {
  local name="$1" limit="$2" rc
  note "BEGIN $name"
  timeout -k 30 "$limit" python scripts/bench.py --model "$QWEN" --arms "$ARMS" \
    --sessions "$3" --runs-per-session 1 --gpu-kv-gib "$4" --cpu-kv-gib 64 --cpu-threads 30 \
    --max-num-seqs 128 --num-prompts "$5" --input-len "$6" --output-len "$7" \
    --max-model-len $(($6 + $7 + 16)) --out "$R/$name.jsonl" >"$R/$name.log" 2>&1
  rc=$?
  if [[ $rc -eq 0 ]]; then note "OK    $name"; else note "FAIL  $name (exit $rc; 124 = timeout)"; fi
  pkill -f -- --_child 2>/dev/null; sleep 5
  return $rc
}

# Largest GPU KV at which every arm survives the 8K load (the larger prefill).
KV=
for g in 5 4 3 2; do
  if run "natkv-long-$g" 40m 1 "$g" 32 8192 32; then KV=$g; break; fi
done
[[ -n "$KV" ]] || { note "no GPU KV size works at 8K context"; exit 1; }
note "long-context GPU KV = $KV GiB"

for spec in "qwen-long-8k 32 8192" "qwen-long-2k 128 2048"; do
  read -r name prompts input <<<"$spec"
  run "$name" 4h 4 "$KV" "$prompts" "$input" 512
  for ref in ${ARMS//,/ }; do
    python scripts/analyze.py "$R/$name.jsonl" --ref "$ref"
  done >"$R/$name.analysis.txt" 2>&1
done
