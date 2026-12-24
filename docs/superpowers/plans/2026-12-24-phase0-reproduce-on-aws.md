# Phase 0: Reproduce and Validate on AWS — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find out whether the PoC's speedup reproduces on an AWS g6.16xlarge, validate PR #1's Figure 5 pipeline on a real GPU, and calibrate a first performance model. The output is a go/no-go for Phase 1.

**Architecture:**
- A Mac-side control script (`infra/aws/ec2.sh`) launches, syncs, stops and terminates one tagged instance. Code reaches the instance by rsync from the Mac, so the instance never needs git credentials.
- On the instance, a bootstrap script builds the vLLM 0.31.0 environment the PoC pins. The PoC's existing scripts then run unchanged: `run_all.sh` on `master` and `sr_spike.sh` on `feat/sr-split`.
- A small, dependency-free performance model (`scripts/perf_model.py`) is fitted to a CPU-kernel sweep and a GPU batch sweep. It predicts the benchmark arms, and its error is reported.

**Tech Stack:** bash, AWS CLI v2, Ubuntu 24.04 Deep Learning Base AMI (NVIDIA driver), uv, Python 3.12, vLLM 0.31.0 (torch 2.13 + cu130), and the PoC's C++/OpenMP kernel. The performance model uses only the Python standard library.

**Spec:** `docs/superpowers/specs/2026-12-04-vllm-fastdecode-plugin-design.md` (v4). Read §2, §4 (test hardware), §8 and §9 (Phase 0) before starting.

## Global Constraints

- vLLM is pinned to `vllm==0.31.0` for all of Phase 0. Don't port anything to 0.34 here; that's Phase 1.
- PoC code under test:
  - `master` at `a360916` (the unpipelined PoC);
  - `feat/sr-split` at `d6fd91d` or later (PR #1).
- Remotes in the Mac clone `/Users/jerrywu/Documents/Projects/vllm-fastdecode`: `poc` is https://github.com/Cybercricetus/vllm_fastdecoder; `origin` is the owner's near-empty repo. Push only to `poc`, and only when the owner says to.
- Branches:
  - Infra, performance-model and report commits go on `port-vllm-0.34`.
  - Fixes to PR #1 go on `feat/sr-split`, using a Mac worktree at `/Users/jerrywu/Documents/Projects/vllm-fastdecode-sr`.
- AWS:
  - region `us-east-2`; instance type `g6.16xlarge` (1× L4 24 GB, 64 vCPU EPYC 7R13, 256 GiB);
  - root volume 200 GiB gp3; tag `Project=vllm-fastdecode`;
  - SSH ingress only from the caller's current public IP /32.
- The vLLM 0.31.0 wheel needs an NVIDIA driver that supports CUDA 13, which means driver version 580 or later.
- Model for all Phase 0 runs: `lmsys/vicuna-7b-v1.5`, fp16. Its KV is 524,288 bytes per token (32 layers × 2 × 32 KV heads × 128 × 2 bytes).
- Commit or push only when the owner asks. Merging PR #1 needs the owner's go-ahead, and the owner coordinates with the co-author (Cybercricetus).
- Raw outputs go in `results/<run>/` on the instance. What gets committed goes in `results/final/phase0/` on the Mac; `.gitignore` already keeps `results/final/`.

## Review Focus

1. **An instance left running overnight** costs about $80 a day. `ec2.sh stop` must pull results first and then stop. `ec2.sh status` must show every instance tagged `Project=vllm-fastdecode` in any state other than terminated. (Task 1 tests.)
2. **The public IP changes after stop and start.** Each `ec2.sh` subcommand looks up the IP by tag. None of them caches it. (Task 1 tests.)
3. **An SSH drop mid-run** must not kill a 2-hour benchmark. Every long run is launched inside `tmux` on the instance, and `ec2.sh run` is non-blocking. (Task 1 tests.)
4. **CPU oversubscription:** if CPU attention threads fill every core, vLLM's own processes and the two micro-batch threads stall. Thread counts come from the probe sweep, capped at physical cores minus 2 for the S/R arms. (Task 4 step.)
5. **A driver too old for CUDA 13** has to fail fast with a clear message, not surface later as a confusing torch error. (Task 3 step.)

---

## Owner prerequisites (not agent tasks)

Check these before Task 3. Tasks 1–2 can run while waiting.

- [ ] The AWS quota "Running On-Demand G and VT instances" in us-east-2 is at least 64.
- [ ] The AWS CLI is installed (`brew install awscli`) and signed in (`aws configure sso` or `aws configure`). `aws sts get-caller-identity` prints the account.
- [ ] A monthly budget alert exists (Billing → Budgets). $150/month is suggested.

### Task 1: Instance control script

**Files:**
- Create: `infra/aws/ec2.sh`, `infra/aws/config.env.example`, `infra/aws/README.md`
- Modify: `.gitignore` (add `infra/aws/config.env`)

**Interfaces:**
- Produces: `infra/aws/ec2.sh <subcommand>`, which reads `infra/aws/config.env` (falling back to `config.env.example`) for `REGION`, `INSTANCE_TYPE`, `KEY_NAME=vllm-fastdecode`, `SG_NAME=vllm-fastdecode-ssh`, `VOLUME_GB=200` and `TAG=vllm-fastdecode`. Subcommands:
  - `launch [--dry-run]`: create the key pair if it's missing (private key at `~/.ssh/vllm-fastdecode.pem`, mode 600); create or update the security group (port 22 from `curl -s https://checkip.amazonaws.com`/32, and refuse if that lookup fails); pick the newest AMI named `Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*` owned by `amazon`; run the instance; wait until it's running; print its IP. Refuse if a non-terminated tagged instance already exists.
  - `status`: one line per tagged, non-terminated instance: `id state type ip launch-time`.
  - `ssh [cmd...]`: `ssh -i ~/.ssh/vllm-fastdecode.pem ubuntu@<ip>`, with the IP looked up fresh every time.
  - `sync <local_dir> <remote_dir>`: rsync excluding `.venv*/`, `results/`, `__pycache__/` and `.git/`.
  - `run <session> <cmd>`: start `<cmd>` in a detached tmux session on the instance, teeing to `~/logs/<session>.log`, and return immediately.
  - `pull`: rsync `~/fd-*/results/` and `~/logs/` from the instance to `results/aws/` locally.
  - `start`: start the instance and print its new IP.
  - `stop`: `pull`, then stop the instance.
  - `terminate`: ask for `yes`, then terminate the instance.

- [ ] **Step 1:** Write `ec2.sh` and `config.env.example` as specified. Use `set -euo pipefail`, and filter on `tag:Project` everywhere.
- [ ] **Step 2: Static check.** Run `bash -n infra/aws/ec2.sh && brew install shellcheck && shellcheck infra/aws/ec2.sh`. Expected: no output.
- [ ] **Step 3: Dry run** (needs the owner's AWS sign-in). Run `infra/aws/ec2.sh launch --dry-run`. Expected: the AWS response contains `DryRunOperation`, meaning the request would have succeeded. `UnauthorizedOperation` or a quota error means a prerequisite is missing.
- [ ] **Step 4: Write `infra/aws/README.md`** (about 30 lines): the prerequisites, the subcommands, and "always `stop` when done".
- [ ] **Step 5: Commit.**
  ```bash
  git add infra/aws .gitignore
  git commit -m "infra: AWS instance control script for Phase 0"
  ```

### Task 2: Performance model (pure Python, runs on the Mac)

**Files:**
- Create: `scripts/perf_model.py`, `scripts/probe_sweep.py`, `tests/test_perf_model.py`

**Interfaces:**
- Produces (in `scripts/perf_model.py`):
  ```python
  @dataclass(frozen=True)
  class Linear:            # t = intercept + slope * x, in seconds
      intercept: float
      slope: float
      def __call__(self, x: float) -> float: ...

  @dataclass(frozen=True)
  class Workload:
      num_prompts: int; input_len: int; output_len: int; max_num_seqs: int
      gpu_kv_tokens: int; cpu_kv_tokens: int

  def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, dtype_bytes: int) -> int
  def fit_linear(xs: list[float], ys: list[float]) -> Linear          # least squares
  def steady_state(w: Workload) -> tuple[int, int]                    # (B, cpu_tokens)
  def step_time(B: int, cpu_tokens: int, gpu: Linear, cpu: Linear, pipelined: bool) -> float
  def predict_tok_per_s(w: Workload, gpu: Linear, cpu: Linear, pipelined: bool) -> float
  ```
- The model, stated so it can be checked:
  - `L_avg = input_len + output_len / 2`.
  - `B = min(max_num_seqs, num_prompts, floor((gpu_kv_tokens + cpu_kv_tokens) / L_avg))`.
  - `cpu_tokens = max(0, round(B * L_avg) - gpu_kv_tokens)`.
  - `T_gpu = gpu(B)`; `T_cpu = cpu(cpu_tokens)` if `cpu_tokens > 0`, else 0.
  - Synchronous step = `T_gpu + T_cpu`. Pipelined step = `max(T_gpu, T_cpu)`.
  - Throughput = `B / step`. Prefill is ignored; the report states this.
- `scripts/perf_model.py` CLI:
  ```
  perf_model.py --probe probe.jsonl --gpu-sweep sweep.jsonl --bench bench.jsonl [--bench ...]
  ```
  It prints one row per (bench file, arm): `arm, predicted tok/s, measured mean tok/s, error %`.
  - It fits `cpu` from the probe file (x = `cpu_tokens`, y = `step_s`), using only the points whose `threads` equals the bench record's `config.cpu_threads`. If there are none, it uses the nearest thread count and says so in the row.
  - It fits two `gpu` lines from the sweep JSONL (x = B = `config.num_prompts`, y = B / `tok_per_s`): one from the `fd_c0` records, used for the `fastdecode` arm, and one from the `baseline_eager` records, used for the `_eager` and `_sr` arms. The `baseline` and `baseline_pw` arms use the `fd_c0` line.
  - It builds each `Workload` from the record's `config`. GPU KV tokens = `gpu_kv_gib · 2^30 / 524288`. CPU KV tokens are computed the same way from `cpu_kv_gib`, and are 0 for arms without a CPU tier (`baseline*`, `fd_c0`).
- Produces (`scripts/probe_sweep.py`): `--threads 8,16,24,30 --batch 16,64 --ctx 512,2048 --layers 32 --out probe.jsonl`. It calls the same kernel as `probe_cpu_attn.py` (`fastdecode.cpu_ops.load_ext().decode_attn`) and writes one JSON line per point with `threads, batch, ctx, layer_s, cpu_tokens = batch*ctx, step_s = layers*layer_s, gbps`.

- [ ] **Step 1: Write the failing tests** in `tests/test_perf_model.py`. Use only the standard library; import with `sys.path.insert(0, "scripts")`.
  ```python
  def test_vicuna_kv_bytes():
      assert kv_bytes_per_token(32, 32, 128, 2) == 524_288

  def test_fit_linear_exact():
      f = fit_linear([0, 1, 2], [1.0, 3.0, 5.0])
      assert f.intercept == pytest.approx(1.0) and f.slope == pytest.approx(2.0)

  def test_steady_state_gpu_only_is_kv_bound():
      w = Workload(128, 256, 512, 128, gpu_kv_tokens=2048, cpu_kv_tokens=0)
      assert steady_state(w) == (4, 0)

  def test_steady_state_with_cpu_tier():
      w = Workload(128, 256, 512, 128, gpu_kv_tokens=2048, cpu_kv_tokens=65536)
      assert steady_state(w) == (128, 128 * 512 - 2048)

  def test_step_time_sync_adds_pipelined_overlaps():
      gpu, cpu = Linear(0.05, 0.0), Linear(0.03, 0.0)
      assert step_time(10, 1000, gpu, cpu, pipelined=False) == pytest.approx(0.08)
      assert step_time(10, 1000, gpu, cpu, pipelined=True) == pytest.approx(0.05)

  def test_no_cpu_tokens_means_no_cpu_time():
      gpu, cpu = Linear(0.05, 0.0), Linear(0.03, 0.0)
      assert step_time(10, 0, gpu, cpu, pipelined=False) == pytest.approx(0.05)

  def test_predict_tok_per_s():
      w = Workload(128, 256, 512, 128, gpu_kv_tokens=2048, cpu_kv_tokens=65536)
      assert predict_tok_per_s(w, Linear(0.05, 0.0), Linear(0.03, 0.0), pipelined=True) \
          == pytest.approx(128 / 0.05)
  ```
  Also add `test_cli_end_to_end`. It writes a tiny `probe.jsonl`, `sweep.jsonl` and `bench.jsonl` to `tmp_path` in the record formats above, runs the CLI through `subprocess`, and asserts that the output has one row per arm with a numeric error %.
- [ ] **Step 2: Confirm the tests fail.** Run `uv run --with pytest pytest tests/test_perf_model.py -q`. Expected: FAIL (ImportError: no `perf_model`).
- [ ] **Step 3: Implement `scripts/perf_model.py`** to the interface above. Use `statistics.linear_regression` for the fit. Then implement `scripts/probe_sweep.py`; it can only be run on the instance, in Task 4.
- [ ] **Step 4: Confirm the tests pass.** Run `uv run --with pytest pytest tests/test_perf_model.py -q`. Expected: 8 passed.
- [ ] **Step 5: Commit.**
  ```bash
  git add scripts/perf_model.py scripts/probe_sweep.py tests/test_perf_model.py
  git commit -m "perf model: fit CPU and GPU step times, predict arm throughput"
  ```

### Task 3: Bootstrap the instance and pass the PoC's own checks

**Files:**
- Create: `infra/aws/bootstrap.sh` (it runs on the instance)

**Interfaces:**
- Consumes: `ec2.sh launch|sync|ssh|run|stop` (Task 1).
- Produces:
  - On the instance: `~/fd-master` (the `master` tree), `~/fd-sr` (the `feat/sr-split` tree), `~/fd-tools` (the `port-vllm-0.34` tree, for `scripts/perf_model.py`, `scripts/probe_sweep.py` and `infra/`).
  - One venv per PoC tree at `<tree>/.venv`, each with `vllm==0.31.0 ninja datasets scipy pytest` and the tree installed with `pip install -e . --no-deps`.
- `bootstrap.sh <tree_dir>` steps, in order:
  1. Exit with `driver <v> < 580: CUDA 13 wheels won't load; install cuda-compat-13-0 or a newer driver` if `nvidia-smi --query-gpu=driver_version` is below 580.
  2. Print `nproc`, the physical core count (`lscpu -p=core | grep -v '^#' | sort -u | wc -l`), and whether the `avx2` and `f16c` flags are present.
  3. Install `uv` and `tmux` if missing.
  4. Create `<tree>/.venv` with Python 3.12 and install the packages above.
  5. Run `python -m pytest tests -q` in the tree.
- Shorthand for Tasks 4–6: `[fd-X]` at the start of an `ec2.sh run` command means `cd ~/fd-X && source .venv/bin/activate &&`.

- [ ] **Step 1: Write `infra/aws/bootstrap.sh`.** Check it with `shellcheck infra/aws/bootstrap.sh` (expected: no output).
- [ ] **Step 2: Launch.** Run `infra/aws/ec2.sh launch`, then `infra/aws/ec2.sh status`. Expected: one `running g6.16xlarge` line.
- [ ] **Step 3: Sync the three trees.** On the Mac, run `git worktree add ../vllm-fastdecode-sr feat/sr-split` and `git worktree add ../vllm-fastdecode-master poc/master` (detached). Then run `ec2.sh sync` for each tree to `~/fd-sr`, `~/fd-master` and `~/fd-tools`.
- [ ] **Step 4: Bootstrap both PoC trees.** Run `ec2.sh run boot-sr "bash ~/fd-tools/infra/aws/bootstrap.sh ~/fd-sr"`, and the same for `~/fd-master`. Then check `ec2.sh ssh tail -5 logs/boot-sr.log`. Expected:
  - a driver of 580 or later;
  - `avx2=True f16c=True`;
  - 32 physical cores;
  - pytest all passed: 51 on master, and more on `fd-sr` (it adds `tests/test_sr.py`).
- [ ] **Step 5: GPU self-test on both trees.** Run `ec2.sh run selftest-sr "[fd-sr] python scripts/gpu_selftest.py"`, and the same for master. Expected: a final PASS line in both logs.
- [ ] **Step 6:** Commit `infra/aws/bootstrap.sh` on `port-vllm-0.34`. Run `ec2.sh stop` if nothing else runs today.

### Task 4: Reproduce the PoC (unpipelined, `master`)

**Files:**
- Create: `results/final/phase0/poc/` (probe, correctness, bench, analysis, logs from the instance)

**Interfaces:**
- Consumes: Task 3's `~/fd-master`; Task 2's `probe_sweep.py`.
- Produces:
  - `THREADS_SYNC`: the fastest thread count in the sweep at batch 64 and ctx 2048.
  - `THREADS_SR`: the fastest thread count that is at most physical cores minus 2.
  - `GPU_KV_NAT`: the largest `--gpu-kv-gib` at which the `baseline` arm starts. Try 7, 6, 5, 4 in that order.
  - Task 5 uses `THREADS_SR`. Task 6 uses all of the bench outputs.

- [ ] **Step 1: Probe sweep.** Run `ec2.sh run probe "cd ~ && fd-master/.venv/bin/python fd-tools/scripts/probe_sweep.py --threads 8,16,24,30 --batch 16,64 --ctx 512,2048 --out fd-master/results/probe.jsonl"`. Expected: 16 JSON lines. Record `THREADS_SYNC`, `THREADS_SR`, and the peak `gbps`.
- [ ] **Step 2: The PoC's own pipeline at its own settings.** Run `ec2.sh run poc "[fd-master] THREADS=$THREADS_SYNC GPU_KV=1.0 CPU_KV=32 OUT=results/poc bash scripts/run_all.sh"`. This takes about 1.5 h. Expected:
  - pytest and `gpu_selftest` pass;
  - the correctness report shows no `CHECK` beyond the noise floor;
  - `analysis.txt` reports `fastdecode vs baseline`.
- [ ] **Step 3: Natural GPU KV.** In `[fd-master]`, find `GPU_KV_NAT` with one-session `bench.py --arms baseline --sessions 1 --runs-per-session 1`. Then run:
  ```bash
  bench.py --arms baseline,fastdecode --sessions 4 --gpu-kv-gib $GPU_KV_NAT --cpu-kv-gib 32 \
    --cpu-threads $THREADS_SYNC --max-num-seqs 128 --num-prompts 128 --input-len 256 --output-len 512 \
    --max-model-len 1024 --out results/natural/bench.jsonl
  ```
  followed by `analyze.py`. Expected: an analysis table. Whichever side wins, record it.
- [ ] **Step 4: Overhead check (anti-goal).** Run `bench.py --arms baseline_pw,fd_c0 --sessions 4 --gpu-kv-gib $GPU_KV_NAT` (same workload), then `analyze.py --ref baseline_pw`. Expected: a ratio whose 95% CI includes 1.0. If it doesn't, record it as a Phase 1 issue.
- [ ] **Step 5: Pull results.** Run `ec2.sh pull` and copy `results/aws/fd-master/results/{probe.jsonl,poc,natural,overhead}` into `results/final/phase0/poc/`. Commit on `port-vllm-0.34`: `git commit -m "results: Phase 0 PoC reproduction on g6.16xlarge"`.

### Task 5: Validate PR #1 on the GPU (`feat/sr-split`)

**Files:**
- Modify (only if a check fails): `fastdecode/sr.py`, `fastdecode/backend.py`, `fastdecode/state.py`, `tests/test_sr.py` in the worktree `/Users/jerrywu/Documents/Projects/vllm-fastdecode-sr`
- Create: `results/final/phase0/sr/`

**Interfaces:**
- Consumes: Task 3's `~/fd-sr`; Task 4's `THREADS_SR`.
- Pass criteria (spec §9, Phase 0):
  - The smoke stage prints `micro-batch runner enabled` and at least one `FastDecode S/R: N of the last 50 steps micro-batched` line with N ≥ 1, with no timeout.
  - Token correctness: `fastdecode_sr` and `fastdecode_eager` are within the noise floor measured by `baseline_alt` against the `baseline_eager` reference.
  - `analysis_tiered.txt` and `analysis_cpu_heavy.txt` report `fastdecode_sr vs fastdecode_eager`. Speed is recorded either way; it isn't a pass/fail criterion.

- [ ] **Step 1: Run the spike.** Run `ec2.sh run sr "[fd-sr] THREADS=$THREADS_SR OUT=results/sr bash scripts/sr_spike.sh"`. It takes about 2 h. Check progress with `ec2.sh ssh tail -20 logs/sr.log`.
- [ ] **Step 2: Judge it** against the pass criteria. If everything passes, go to Step 5.
- [ ] **Step 3: On a failure, use superpowers:systematic-debugging.**
  - Reproduce the failure with the smallest `check_correctness.py` call that shows it.
  - Write a CPU-only regression test in `tests/test_sr.py` if the cause can be reached without a GPU.
  - Fix it in the Mac worktree, `ec2.sh sync` it to `~/fd-sr`, and re-run just the failing stage.
- [ ] **Step 4:** Commit each fix on `feat/sr-split` with the failing case described in the message. Re-run `sr_spike.sh` in full once all fixes are in.
- [ ] **Step 5: Pull and commit results.** Run `ec2.sh pull` and copy `results/sr` into `results/final/phase0/sr/` on `port-vllm-0.34`. Commit with `results: Phase 0 S/R spike on g6.16xlarge`.
- [ ] **Step 6: Ask the owner** whether to push the `feat/sr-split` fixes and merge PR #1. Don't merge without that answer; the owner coordinates with Cybercricetus.

### Task 6: Calibrate the performance model

**Files:**
- Create: `results/final/phase0/model/` (GPU sweeps and model output)

**Interfaces:**
- Consumes: Task 2's CLI; Task 4's `probe.jsonl` and bench files; Task 5's `bench_tiered.jsonl` and `bench_cpu_heavy.jsonl`.

- [ ] **Step 1: GPU batch sweeps.** Run these in `[fd-sr]`, for each B in 8, 16, 32, 64, 128, all appending to `--out results/model/sweep.jsonl`:
  ```bash
  bench.py --arms fd_c0,baseline_eager --sessions 1 --runs-per-session 3 --num-prompts $B --max-num-seqs $B \
    --input-len 32 --output-len 256 --gpu-kv-gib $GPU_KV_NAT
  ```
  Expected: 15 records per arm in `sweep.jsonl`.
- [ ] **Step 2: Run the model.** Run `perf_model.py --probe probe.jsonl --gpu-sweep sweep.jsonl --bench <every Task 4 and 5 bench file>` and save the output to `results/final/phase0/model/predictions.txt`.
- [ ] **Step 3: Record the error.** The target is within ±25% for the `fastdecode`, `fastdecode_eager` and `fastdecode_sr` arms. Missing the target doesn't block Phase 0. If it's missed, write down which term is off (GPU fit, CPU fit, or the steady-state concurrency) for Phase 2.
- [ ] **Step 4: Commit.** `git commit -m "results: Phase 0 performance-model calibration"`.

### Task 7: Phase 0 report and go/no-go

**Files:**
- Create: `docs/phase0-results.md`
- Modify: `docs/superpowers/specs/2026-12-04-vllm-fastdecode-plugin-design.md` (§2 "Limits of the evidence so far", §13 question 1)

- [ ] **Step 1: Write `docs/phase0-results.md`.** Keep it to about one page:
  - **Hardware:** instance, GPU, CPU, driver, physical cores, probe GB/s.
  - **Software:** vLLM, torch, and the commits tested.
  - **Table of every comparison:** ratio, 95% CI, significance, TPOT.
  - **Overhead:** `fd_c0` against `baseline_pw`.
  - **PR #1:** each pass criterion and its result; the fixes made.
  - **Model:** predictions against measurements.
  - **Go/no-go**, using this rule: **GO** if `fastdecode vs baseline` at the PoC's settings (Task 4 Step 2) has a 95% CI lower bound above 1.0 and is significant. Otherwise **NO-GO**, and the owner decides what happens next (spec §9).
  - **Cost:** instance-hours and approximate dollars.
- [ ] **Step 2: Update the spec:**
  - Replace §2's "Limits of the evidence" with the measured g6 result.
  - Mark §13 question 1 as partly answered by the AWS run.
  - Bump the status line to v5.
- [ ] **Step 3:** Run `ec2.sh status`. Expected: the instance is `stopped`, or no lines at all. Ask the owner whether to terminate it (this deletes its disk) or keep it stopped for Phase 1.
- [ ] **Step 4: Commit and report.** Commit on `port-vllm-0.34` with `docs: Phase 0 results and go/no-go`. Give the owner the go/no-go and the headline table, and ask whether to push.
