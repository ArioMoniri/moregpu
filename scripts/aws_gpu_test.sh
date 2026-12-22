#!/usr/bin/env bash
# aws_gpu_test.sh — run the pod tests on ONE temporary AWS GPU machine, then delete everything it created.
#
#   bash scripts/aws_gpu_test.sh run [git-ref]     # default: the pushed HEAD of this checkout
#   bash scripts/aws_gpu_test.sh cleanup           # delete anything an interrupted run left behind
#   bash scripts/aws_gpu_test.sh status            # list what exists
#
# The machine runs k3s; the pods are the ones in deploy/k8s/gpu-shared. It accepts NO inbound connections and has no
# IAM role; results come back through the serial console. Three independent things stop the bill:
#   1. this script terminates the machine on exit, including on error and Ctrl-C, and then verifies nothing is left;
#   2. the machine powers itself off after MAX_MINUTES (default 60), and power-off means terminate;
#   3. `cleanup` finds leftovers by tag.
# Env: AWS_REGION (us-east-2), INSTANCE_TYPES ("g4dn.xlarge g5.xlarge g6.xlarge"), MAX_MINUTES,
#      EXTRA_TAGS ("Key=Value Key=Value") for accounts whose policy requires certain tags,
#      TEST_ARGS (options for modal_live.py), REPO_URL.
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_REGION="${AWS_REGION:-us-east-2}" AWS_PAGER=""; export AWS_DEFAULT_REGION="$AWS_REGION"
MAX_MINUTES="${MAX_MINUTES:-60}"; TYPES="${INSTANCE_TYPES:-g4dn.xlarge g5.xlarge g6.xlarge}"
REPO_URL="${REPO_URL:-https://github.com/ArioMoniri/moregpu.git}"
APP_TAG="moregpu-gpu-test"                       # every resource carries App=$APP_TAG; cleanup trusts only this tag
FILTER="Name=tag:App,Values=$APP_TAG"
LIVE="Name=instance-state-name,Values=pending,running,stopping,stopped"

instances() { aws ec2 describe-instances --filters "$FILTER" "$LIVE" "$@" --query 'Reservations[].Instances[].InstanceId' --output text; }
groups() { aws ec2 describe-security-groups --filters "$FILTER" --query 'SecurityGroups[].GroupId' --output text; }
volumes() { aws ec2 describe-volumes --filters "$FILTER" --query 'Volumes[].VolumeId' --output text; }

status() { echo "instances: $(instances)"; echo "security groups: $(groups)"; echo "volumes: $(volumes)"; }

cleanup() {
  local ids sg; ids="$(instances)"
  if [ -n "$ids" ]; then
    # shellcheck disable=SC2086
    aws ec2 terminate-instances --instance-ids $ids --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text
    # shellcheck disable=SC2086
    aws ec2 wait instance-terminated --instance-ids $ids
  fi
  for sg in $(groups); do aws ec2 delete-security-group --group-id "$sg" >/dev/null && echo "deleted $sg"; done
  for _ in $(seq 12); do [ -z "$(volumes)" ] && break; sleep 5; done
  if [ -n "$(instances)$(groups)$(volumes)" ]; then echo "LEFTOVERS — run: bash scripts/aws_gpu_test.sh cleanup" >&2; status >&2; return 1; fi
  echo "cleanup verified: no instance, security group or volume tagged App=$APP_TAG is left in $AWS_REGION"
}

user_data() { # $1 = commit
  cat <<UD
#!/bin/bash
shutdown -P +$MAX_MINUTES
exec > >(tee /var/log/moregpu-test.log) 2>&1
say() { echo "MGTEST \$*" > /dev/console; }
finish() { rc=\$?; say "END exit=\$rc"; sleep 600; shutdown -P now; }
trap finish EXIT
set -euxo pipefail
export HOME=/root DEBIAN_FRONTEND=noninteractive
say "START $1"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | while read -r l; do say "GPU \$l"; done
command -v nvidia-ctk || { apt-get update; apt-get install -y nvidia-container-toolkit; }
git init -q /opt/moregpu; cd /opt/moregpu
git fetch -q --depth 1 $REPO_URL $1; git checkout -q FETCH_HEAD
docker build -q -t moregpu-coordinator . & a=\$!
docker build -q -f Dockerfile.worker -t moregpu-worker . & b=\$!
curl -sfL https://get.k3s.io | INSTALL_K3S_EXEC="--disable traefik --disable metrics-server" sh -
wait \$a; wait \$b; say "IMAGES built"
docker save moregpu-coordinator moregpu-worker | k3s ctr images import -; docker system prune -af >/dev/null
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
until kubectl get runtimeclass nvidia; do sleep 2; done
python3 -c 'import numpy' || apt-get install -y python3-numpy
say "PODS deploying"
set +e
bash deploy/k8s/deploy.sh gpu-shared bash scripts/pod_tests.sh ${TEST_ARGS:-} 2>&1 | tee /tmp/out; rc=\${PIPESTATUS[0]}
kubectl -n moregpu get pods -o wide | while read -r l; do say "POD \$l"; done
grep -aE '^(==|  \[|\[PASS|\[FAIL|REPORT|RESULT|only )' /tmp/out | cut -c1-900 | while IFS= read -r l; do say "\$l"; done
[ \$rc = 0 ] || tail -n 40 /tmp/out | cut -c1-300 | while IFS= read -r l; do say "LOG \$l"; done
exit \$rc
UD
}

run() {
  local ref sha ami vpc sg="" iid="" type subnet tags t err out line seen=0 rc=1
  ref="${1:-$(git rev-parse HEAD)}"
  sha="$(git rev-parse "$ref")"
  git fetch -q "$REPO_URL" "$sha" 2>/dev/null || { echo "$sha is not on $REPO_URL — push it first" >&2; exit 2; }
  [ -z "$(instances)" ] || { echo "a test machine already exists: $(instances) — run cleanup first" >&2; exit 2; }
  trap 'echo; echo "== closing everything"; cleanup' EXIT
  trap 'exit 130' INT TERM

  tags="{Key=App,Value=$APP_TAG},{Key=Name,Value=$APP_TAG}"
  for t in ${EXTRA_TAGS:-}; do tags="$tags,{Key=${t%%=*},Value=${t#*=}}"; done
  ami="$(aws ec2 describe-images --owners amazon --filters 'Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*' \
    Name=state,Values=available Name=architecture,Values=x86_64 --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)"
  vpc="$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)"
  sg="$(aws ec2 create-security-group --group-name "$APP_TAG-$(date +%s)" --description "MoreGPU GPU test, no inbound" --vpc-id "$vpc" \
    --tag-specifications "ResourceType=security-group,Tags=[$tags]" --query GroupId --output text)"
  echo "== $sha · $ami · $sg (no inbound rules)"
  for type in $TYPES; do
    for subnet in $(aws ec2 describe-subnets --filters "Name=vpc-id,Values=$vpc" Name=default-for-az,Values=true --query 'Subnets[].SubnetId' --output text); do
      if iid="$(user_data "$sha" | aws ec2 run-instances --image-id "$ami" --instance-type "$type" --count 1 \
        --network-interfaces "DeviceIndex=0,SubnetId=$subnet,Groups=$sg,AssociatePublicIpAddress=true" \
        --instance-initiated-shutdown-behavior terminate --metadata-options HttpTokens=required,HttpPutResponseHopLimit=1 \
        --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=120,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}' \
        --tag-specifications "ResourceType=instance,Tags=[$tags]" "ResourceType=volume,Tags=[$tags]" "ResourceType=network-interface,Tags=[$tags]" \
        --user-data file:///dev/stdin --query 'Instances[0].InstanceId' --output text 2>/tmp/mg-aws-err.$$)"; then break 2; fi
      err="$(tr '\n' ' ' </tmp/mg-aws-err.$$)"; rm -f /tmp/mg-aws-err.$$; iid=""
      case "$err" in *InsufficientInstanceCapacity*|*Unsupported*) echo "   $type in $subnet: no capacity, trying the next" ;; *) echo "$err" | cut -c1-400 >&2; return 1 ;; esac
    done
  done
  rm -f /tmp/mg-aws-err.$$
  [ -n "$iid" ] || { echo "no GPU capacity in $AWS_REGION" >&2; return 1; }
  echo "== $type $iid launched; it terminates itself after $MAX_MINUTES minutes whatever happens here"

  local deadline=$((SECONDS + MAX_MINUTES * 60))
  while [ $SECONDS -lt $deadline ]; do
    sleep "${POLL_SECONDS:-15}"
    out="$(aws ec2 get-console-output --instance-id "$iid" --latest --query Output --output text 2>/dev/null | tr -d '\r' | grep -a 'MGTEST ' | sed 's/^.*MGTEST //' || true)"
    line="$(printf '%s\n' "$out" | tail -n +$((seen + 1)))"
    if [ -n "$out" ] && [ -n "$line" ]; then printf '%s\n' "$line"; seen="$(printf '%s\n' "$out" | wc -l)"; fi
    case "$out" in *"END exit=0"*) rc=0; break ;; *"END exit="*) break ;; esac
    [ -n "$(instances "Name=instance-id,Values=$iid")" ] || { echo "the machine is gone" >&2; break; }
  done
  return $rc
}

case "${1:-}" in run) shift; run "$@" ;; cleanup) cleanup ;; status) status ;; *) sed -n '2,20p' "$0"; exit 2 ;; esac
