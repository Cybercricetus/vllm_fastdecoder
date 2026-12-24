#!/usr/bin/env bash
# Control the one Phase 0 GPU instance from the Mac. See infra/aws/README.md.
#   ec2.sh launch [--dry-run] | status | ssh [cmd...] | sync <local> <remote>
#   ec2.sh run <session> <cmd> | pull | start | stop | terminate | allow-my-ip
# Every lookup filters on the tag Project=$TAG, and the IP is looked up fresh
# each time because it changes after stop/start.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
if [[ -f "$HERE/config.env" ]]; then
  # shellcheck source=/dev/null
  source "$HERE/config.env"
else
  # shellcheck source=/dev/null
  source "$HERE/config.env.example"
fi
KEY_FILE="$HOME/.ssh/$KEY_NAME.pem"
SSH_OPTS=(-i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

aws_() { aws --region "$REGION" --output text "$@"; }
die() { echo "ec2.sh: $*" >&2; exit 1; }

# Non-terminated instances carrying our tag: "id state type ip launch-time".
list_instances() {
  aws_ ec2 describe-instances \
    --filters "Name=tag:Project,Values=$TAG" \
              "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[].[InstanceId,State.Name,InstanceType,PublicIpAddress,LaunchTime]'
}

instance_id() {
  local ids
  ids="$(list_instances | awk '{print $1}')"
  [[ -n "$ids" ]] || die "no instance tagged Project=$TAG"
  [[ "$(wc -l <<<"$ids")" -eq 1 ]] || die "more than one tagged instance: $ids"
  echo "$ids"
}

instance_ip() {
  local ip
  ip="$(aws_ ec2 describe-instances --instance-ids "$(instance_id)" \
        --query 'Reservations[0].Instances[0].PublicIpAddress')"
  [[ -n "$ip" && "$ip" != "None" ]] || die "instance has no public IP (is it running?)"
  echo "$ip"
}

ensure_key() {
  if ! aws_ ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
    [[ ! -e "$KEY_FILE" ]] || die "$KEY_FILE exists but AWS has no key $KEY_NAME; move it aside first"
    mkdir -p "$HOME/.ssh"
    (umask 077; aws_ ec2 create-key-pair --key-name "$KEY_NAME" \
       --query KeyMaterial >"$KEY_FILE")
    chmod 600 "$KEY_FILE"
    echo "created key pair $KEY_NAME -> $KEY_FILE" >&2
  fi
  [[ -f "$KEY_FILE" ]] || die "AWS has key $KEY_NAME but $KEY_FILE is missing"
}

# Security group allowing SSH from this machine's current public IP only.
ensure_sg() {
  local my_ip sg
  my_ip="$(curl -fsS --max-time 10 https://checkip.amazonaws.com | tr -d '[:space:]')" \
    || die "could not determine this machine's public IP; refusing to open SSH"
  [[ "$my_ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "bad public IP: '$my_ip'"
  sg="$(aws_ ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" \
        --query 'SecurityGroups[0].GroupId')"
  if [[ -z "$sg" || "$sg" == "None" ]]; then
    sg="$(aws_ ec2 create-security-group --group-name "$SG_NAME" \
          --description "SSH for $TAG from the owner's IP" \
          --tag-specifications "ResourceType=security-group,Tags=[{Key=Project,Value=$TAG}]" \
          --query GroupId)"
  fi
  # Replace any old SSH rule so only the current IP is allowed.
  local old
  # shellcheck disable=SC2016  # backticks are JMESPath literals, not shell
  old="$(aws_ ec2 describe-security-groups --group-ids "$sg" \
         --query 'SecurityGroups[0].IpPermissions[?FromPort==`22`].IpRanges[].CidrIp')"
  for cidr in $old; do
    [[ "$cidr" == "$my_ip/32" ]] && continue
    aws_ ec2 revoke-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$cidr" >/dev/null
  done
  if ! grep -qw "$my_ip/32" <<<"$old"; then
    aws_ ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 \
      --cidr "$my_ip/32" >/dev/null
  fi
  echo "$sg"
}

cmd_launch() {
  local dry=0
  [[ "${1:-}" == "--dry-run" ]] && dry=1
  if [[ -n "$(list_instances)" ]]; then
    die "a tagged instance already exists; use start/stop/terminate:
$(list_instances)"
  fi
  local ami root
  read -r ami root < <(aws_ ec2 describe-images --owners amazon \
    --filters "Name=name,Values=$AMI_NAME" "Name=state,Values=available" \
    --query 'sort_by(Images,&CreationDate)[-1].[ImageId,RootDeviceName]')
  [[ -n "$ami" && "$ami" != "None" ]] || die "no AMI matches '$AMI_NAME' in $REGION"
  echo "AMI $ami (root $root)" >&2

  local args=(ec2 run-instances --image-id "$ami" --instance-type "$INSTANCE_TYPE" --count 1
    --block-device-mappings "DeviceName=$root,Ebs={VolumeSize=$VOLUME_GB,VolumeType=gp3,DeleteOnTermination=true}"
    --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=$TAG},{Key=Name,Value=$TAG}]"
                         "ResourceType=volume,Tags=[{Key=Project,Value=$TAG}]"
    --query 'Instances[0].InstanceId')
  if [[ $dry -eq 1 ]]; then
    # Checks permissions only; creates nothing (no key pair, no security group).
    aws_ "${args[@]}" --dry-run 2>&1 || true
    return
  fi
  ensure_key
  local sg id
  sg="$(ensure_sg)"
  id="$(aws_ "${args[@]}" --key-name "$KEY_NAME" --security-group-ids "$sg")"
  echo "launched $id; waiting for it to run..." >&2
  aws_ ec2 wait instance-running --instance-ids "$id"
  instance_ip
}

cmd_status() { list_instances; }

# After moving networks: let SSH in from the new public IP only.
cmd_allow-my-ip() { echo "security group $(ensure_sg) now allows only this IP" >&2; }

cmd_ssh() {
  local ip
  ip="$(instance_ip)"
  # shellcheck disable=SC2029  # the command is meant to run remotely as given
  ssh "${SSH_OPTS[@]}" "$SSH_USER@$ip" "$@"
}

cmd_sync() {
  [[ $# -eq 2 ]] || die "usage: sync <local_dir> <remote_dir>"
  local ip
  ip="$(instance_ip)"
  rsync -az --delete -e "ssh ${SSH_OPTS[*]}" \
    --exclude '.venv*/' --exclude 'results/' --exclude '__pycache__/' --exclude '.git/' \
    "${1%/}/" "$SSH_USER@$ip:${2%/}/"
}

cmd_run() {
  [[ $# -ge 2 ]] || die "usage: run <session> <cmd>"
  local session="$1"; shift
  local remote_cmd="$*"
  # Runs detached in tmux so an SSH drop can't kill it; output goes to ~/logs.
  cmd_ssh "command -v tmux >/dev/null || sudo apt-get install -y -q tmux >/dev/null; \
    mkdir -p ~/logs && tmux new-session -d -s $(printf %q "$session") \
    bash -lc $(printf %q "set -o pipefail; ( $remote_cmd ) 2>&1 | tee ~/logs/$session.log")"
  echo "started tmux session '$session'; log: ~/logs/$session.log" >&2
}

cmd_pull() {
  local ip dest="$REPO/results/aws"
  ip="$(instance_ip)"
  mkdir -p "$dest/logs"
  local trees
  trees="$(ssh "${SSH_OPTS[@]}" "$SSH_USER@$ip" 'for d in ~/fd-*/; do [ -d "$d/results" ] && basename "$d"; done; true')"
  for t in $trees; do
    mkdir -p "$dest/$t/results"
    rsync -az -e "ssh ${SSH_OPTS[*]}" "$SSH_USER@$ip:$t/results/" "$dest/$t/results/"
  done
  rsync -az -e "ssh ${SSH_OPTS[*]}" "$SSH_USER@$ip:logs/" "$dest/logs/" 2>/dev/null || true
  echo "pulled results to $dest" >&2
}

cmd_start() {
  local id
  id="$(instance_id)"
  aws_ ec2 start-instances --instance-ids "$id" >/dev/null
  aws_ ec2 wait instance-running --instance-ids "$id"
  instance_ip
}

cmd_stop() {
  local id
  id="$(instance_id)"
  if [[ "$(aws_ ec2 describe-instances --instance-ids "$id" \
          --query 'Reservations[0].Instances[0].State.Name')" == "running" ]]; then
    cmd_pull
  fi
  aws_ ec2 stop-instances --instance-ids "$id" >/dev/null
  echo "stopping $id (its disk is kept and still billed, about \$16/month for ${VOLUME_GB} GiB)" >&2
}

cmd_terminate() {
  local id ans
  id="$(instance_id)"
  read -r -p "terminate $id and delete its disk? type yes: " ans
  [[ "$ans" == "yes" ]] || die "not terminated"
  aws_ ec2 terminate-instances --instance-ids "$id" >/dev/null
  echo "terminating $id" >&2
}

sub="${1:-}"; shift || true
case "$sub" in
  launch|status|ssh|sync|run|pull|start|stop|terminate|allow-my-ip) "cmd_$sub" "$@" ;;
  *) sed -n '2,6p' "$0" >&2; exit 2 ;;
esac
