# AWS test instance

`ec2.sh` controls the single GPU instance used for Phase 0, from the Mac. Every
resource it touches is tagged `Project=vllm-fastdecode`.

## Prerequisites (once)

1. Quota "Running On-Demand G and VT instances" ≥ 64 in `us-east-2`.
2. `brew install awscli`, then `aws configure sso` (or `aws configure`).
   `aws sts get-caller-identity` must print your account.
3. A monthly budget alert in Billing → Budgets ($150 suggested).
4. Optional: `cp config.env.example config.env` to change region, type or disk size.

Check permissions without creating anything: `infra/aws/ec2.sh launch --dry-run`
should print `DryRunOperation`.

## Commands

| Command | What it does |
|---|---|
| `launch` | Creates the key pair (`~/.ssh/vllm-fastdecode.pem`) and an SSH-only security group for your current IP, starts a g6.16xlarge from the newest Ubuntu 24.04 Deep Learning Base AMI, prints its IP. Refuses if one already exists. |
| `status` | Lists tagged instances that aren't terminated. |
| `ssh [cmd...]` | Opens a shell, or runs `cmd`, on the instance. |
| `sync <local> <remote>` | Rsyncs a source tree up (skips `.venv*`, `results/`, `.git/`). |
| `run <session> <cmd>` | Runs `cmd` in a detached tmux session; output goes to `~/logs/<session>.log`. Survives SSH drops. |
| `pull` | Copies `~/fd-*/results/` and `~/logs/` to `results/aws/` here. |
| `start` | Starts a stopped instance and prints its new IP (it changes every start). |
| `stop` | Pulls results, then stops the instance. The disk is kept (about $16/month). |
| `terminate` | Asks for `yes`, then deletes the instance and its disk. |
| `allow-my-ip` | After changing networks: updates the security group to allow SSH only from your new IP. |

**Always run `ec2.sh stop` when you're done.** A running g6.16xlarge costs about
$3.40 an hour, about $80 a day.
