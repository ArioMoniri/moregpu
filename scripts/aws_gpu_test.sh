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
#      REPLICAS (worker pods, 2), VOLUME_GB (120), WIDE (options for wide_live.py, "--large" for a 24+ GB GPU), CLIENTS (16),
#      EXTRA_TAGS ("Key=Value Key=Value") for accounts whose policy requires certain tags,
#      TEST_ARGS (options for modal_live.py), REPO_URL.
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_REGION="${AWS_REGION:-us-east-2}" AWS_PAGER=""; export AWS_DEFAULT_REGION="$AWS_REGION"
VOLUME_GB="${VOLUME_GB:-120}"; MAX_MINUTES="${MAX_MINUTES:-60}"; TYPES="${INSTANCE_TYPES:-g4dn.xlarge g5.xlarge g6.xlarge}"
REPO_URL="${REPO_URL:-https://github.com/ArioMoniri/moregpu.git}"
APP_TAG="moregpu-gpu-test"                       # every resource carries App=$APP_TAG; cleanup trusts only this tag
FILTER="Name=tag:App,Values=$APP_TAG"
LIVE="Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down"

instances() { aws ec2 describe-instances --filters "$FILTER" "$LIVE" "$@" --query 'Reservations[].Instances[].InstanceId' --output text; }
volumes() { aws ec2 describe-volumes --filters "$FILTER" --query 'Volumes[].VolumeId' --output text; }
groups() { aws ec2 describe-security-groups --filters "$FILTER" --query 'SecurityGroups[].GroupId' --output text; }
subnets() { aws ec2 describe-subnets --filters "$FILTER" --query 'Subnets[].SubnetId' --output text; }
tables() { aws ec2 describe-route-tables --filters "$FILTER" --query 'RouteTables[].RouteTableId' --output text; }
gateways() { aws ec2 describe-internet-gateways --filters "$FILTER" --query 'InternetGateways[].InternetGatewayId' --output text; }
vpcs() { aws ec2 describe-vpcs --filters "$FILTER" --query 'Vpcs[].VpcId' --output text; }

# Prints whatever still exists. Fails if AWS does not answer: "could not look" must never read as "nothing there".
leftovers() {
  local kind ids all=""
  for kind in instances volumes groups subnets tables gateways vpcs; do ids="$("$kind")" || return 1; all="$all $ids"; done
  # shellcheck disable=SC2086
  echo $all
}

status() { local l; l="$(leftovers)" || { echo "could not ask AWS what exists" >&2; return 1; }; echo "still there: ${l:-nothing}"; }

cleanup_once() {
  local ids id net l
  ids="$(instances)" || return 1
  if [ -n "$ids" ]; then
    # shellcheck disable=SC2086
    aws ec2 terminate-instances --instance-ids $ids --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text || return 1
    # shellcheck disable=SC2086
    aws ec2 wait instance-terminated --instance-ids $ids || return 1
  fi
  # then the network, in dependency order
  ids="$(groups)" || return 1; for id in $ids; do aws ec2 delete-security-group --group-id "$id" >/dev/null || return 1; done
  ids="$(subnets)" || return 1; for id in $ids; do aws ec2 delete-subnet --subnet-id "$id" || return 1; done
  ids="$(tables)" || return 1; for id in $ids; do aws ec2 delete-route-table --route-table-id "$id" || return 1; done
  net="$(vpcs)" || return 1
  ids="$(gateways)" || return 1
  for id in $ids; do
    for l in $net; do aws ec2 detach-internet-gateway --internet-gateway-id "$id" --vpc-id "$l" 2>/dev/null || true; done
    aws ec2 delete-internet-gateway --internet-gateway-id "$id" || return 1
  done
  for id in $net; do aws ec2 delete-vpc --vpc-id "$id" || return 1; done
  for _ in $(seq 12); do l="$(leftovers)" || return 1; [ -z "$l" ] && return 0; sleep "${POLL_SECONDS:-5}"; done
  return 1
}

cleanup() {
  for _ in 1 2 3; do
    if cleanup_once; then
      echo "cleanup verified: no machine, disk or network tagged App=$APP_TAG is left in $AWS_REGION"; return 0
    fi
    sleep "${POLL_SECONDS:-10}"
  done
  echo "CLEANUP NOT CONFIRMED — run: bash scripts/aws_gpu_test.sh cleanup" >&2; status >&2 || true
  return 1
}

user_data() { # $1 = commit
  cat <<UD
#!/bin/bash
shutdown -P +$MAX_MINUTES
exec > >(tee /var/log/moregpu-test.log) 2>&1
say() { echo "MGTEST \$*" > /dev/console; }
finish() { rc=\$?; say "END exit=\$rc"; sleep 600; shutdown -P now; }
trap finish EXIT
set -euo pipefail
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
export REPLICAS=${REPLICAS:-2} CLIENTS=${CLIENTS:-16} WIDE="${WIDE:-}" OP_SWEEP=cuda
(while sleep 2; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; done >/tmp/smi) &
set +e
bash deploy/k8s/deploy.sh gpu-shared bash scripts/pod_tests.sh ${TEST_ARGS:-} 2>&1 | tee /tmp/out; rc=\${PIPESTATUS[0]}
kubectl -n moregpu get pods -o wide | while read -r l; do say "POD \$l"; done
grep -aE '^(==|  \[|\[PASS|\[FAIL|REPORT|RESULT|only |  differs)' /tmp/out | cut -c1-900 | while IFS= read -r l; do say "\$l"; done
say "GPU peak \$(sort -n /tmp/smi | tail -1 | cut -d, -f1) MiB in use, busy in \$(awk -F, '\$2>0{b++} END{printf "%d%%", 100*b/NR}' /tmp/smi) of samples"
[ \$rc = 0 ] || tail -n 40 /tmp/out | cut -c1-300 | while IFS= read -r l; do say "LOG \$l"; done
exit \$rc
UD
}

make() { # make <resource type> <aws ec2 create-…> args: create a tagged resource, print its id
  local kind="$1"; shift
  aws ec2 "$@" --tag-specifications "ResourceType=$kind,Tags=[$TAGS]" --output text
}

run() {
  local ref sha ami vpc igw rt sg zones zone nets="" n=0 iid="" type subnet t err out line seen=0 rc=1
  ref="${1:-$(git rev-parse HEAD)}"
  sha="$(git rev-parse "$ref")"
  git fetch -q "$REPO_URL" "$sha" 2>/dev/null || { echo "$sha is not on $REPO_URL — push it first" >&2; exit 2; }
  local existing; existing="$(leftovers)" || { echo "could not ask AWS what exists; not starting anything" >&2; exit 2; }
  [ -z "$existing" ] || { echo "left over from an earlier run: $existing — run cleanup first" >&2; exit 2; }
  trap 'rc=$?; echo; echo "== closing everything"; cleanup || rc=1; exit $rc' EXIT
  trap 'exit 130' INT TERM

  TAGS="{Key=App,Value=$APP_TAG},{Key=Name,Value=$APP_TAG}"
  for t in ${EXTRA_TAGS:-}; do TAGS="$TAGS,{Key=${t%%=*},Value=${t#*=}}"; done
  ami="$(aws ec2 describe-images --owners amazon --filters 'Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*' \
    Name=state,Values=available Name=architecture,Values=x86_64 --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)"
  # A network of its own: isolated from everything else in the account, and allowed by policies that only permit tagged networks.
  vpc="$(make vpc create-vpc --cidr-block 10.87.0.0/16 --query Vpc.VpcId)"
  igw="$(make internet-gateway create-internet-gateway --query InternetGateway.InternetGatewayId)"
  aws ec2 attach-internet-gateway --internet-gateway-id "$igw" --vpc-id "$vpc"
  rt="$(make route-table create-route-table --vpc-id "$vpc" --query RouteTable.RouteTableId)"
  aws ec2 create-route --route-table-id "$rt" --destination-cidr-block 0.0.0.0/0 --gateway-id "$igw" >/dev/null
  sg="$(make security-group create-security-group --group-name "$APP_TAG" --description "MoreGPU GPU test, no inbound" --vpc-id "$vpc" --query GroupId)"
  zones="$(aws ec2 describe-availability-zones --filters Name=opt-in-status,Values=opt-in-not-required --query 'AvailabilityZones[].ZoneName' --output text)"
  for zone in $zones; do
    subnet="$(make subnet create-subnet --vpc-id "$vpc" --availability-zone "$zone" --cidr-block "10.87.$n.0/24" --query Subnet.SubnetId)"
    aws ec2 associate-route-table --route-table-id "$rt" --subnet-id "$subnet" >/dev/null
    nets="$nets $subnet"; n=$((n + 1))
  done
  echo "== $sha · $ami · own network $vpc, no inbound rules"
  for type in $TYPES; do
    for subnet in $nets; do
      if iid="$(user_data "$sha" | aws ec2 run-instances --image-id "$ami" --instance-type "$type" --count 1 \
        --network-interfaces "DeviceIndex=0,SubnetId=$subnet,Groups=$sg,AssociatePublicIpAddress=true" \
        --instance-initiated-shutdown-behavior terminate --metadata-options HttpTokens=required,HttpPutResponseHopLimit=1 \
        --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize='"$VOLUME_GB"',VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}' \
        --tag-specifications "ResourceType=instance,Tags=[$TAGS]" "ResourceType=volume,Tags=[$TAGS]" "ResourceType=network-interface,Tags=[$TAGS]" \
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
    out="$(aws ec2 get-console-output --instance-id "$iid" --latest --query Output --output text 2>&1)" || case "$out" in
      *UnauthorizedOperation*|*AccessDenied*) echo "these credentials may not call ec2:GetConsoleOutput, so the results could never be read: stopping" >&2; return 1 ;;
      *) continue ;;
    esac
    out="$(printf '%s\n' "$out" | tr -d '\r' | grep -a 'MGTEST ' | sed 's/^.*MGTEST //' || true)"
    line="$(printf '%s\n' "$out" | tail -n +$((seen + 1)))"
    if [ -n "$out" ] && [ -n "$line" ]; then printf '%s\n' "$line"; seen="$(printf '%s\n' "$out" | wc -l)"; fi
    case "$out" in *"END exit=0"*) rc=0; break ;; *"END exit="*) break ;; esac
    if out="$(instances "Name=instance-id,Values=$iid")" && [ -z "$out" ]; then echo "the machine is gone" >&2; break; fi
  done
  return $rc
}

case "${1:-}" in run) shift; run "$@" ;; cleanup) cleanup ;; status) status ;; *) sed -n '2,20p' "$0"; exit 2 ;; esac
