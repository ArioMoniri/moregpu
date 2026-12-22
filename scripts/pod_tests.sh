#!/usr/bin/env bash
# pod_tests.sh — everything we run against a deployed pool. Used by the kind CI job and by the AWS GPU test.
#   bash deploy/k8s/deploy.sh base bash scripts/pod_tests.sh [modal_live.py options]
# Env: WIDE="--small|--large" (options for wide_live.py), CLIENTS (parallel clients while a pod is killed),
#      OP_SWEEP=cuda (every tensor operation, inside a worker pod).
set -uo pipefail
rc=0
python3 tests/live/modal_live.py "$@" || rc=1
# shellcheck disable=SC2086
python3 tests/live/wide_live.py ${WIDE---small} || rc=1
python3 tests/live/pod_failover.py || rc=1
if [ -n "${OP_SWEEP:-}" ]; then
  { kubectl -n moregpu exec deploy/moregpu-worker -- pip install -q --user expecttest hypothesis scipy &&
    kubectl -n moregpu exec -i deploy/moregpu-worker -- python - "$OP_SWEEP" <tests/op_sweep.py; } || rc=1
fi
exit "$rc"
