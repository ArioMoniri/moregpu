#!/usr/bin/env bash
# pod_tests.sh — everything we run against a deployed pool. Used by the kind CI job and by the AWS GPU test.
#   bash deploy/k8s/deploy.sh base bash scripts/pod_tests.sh [modal_live.py options]
set -uo pipefail
rc=0
python3 tests/live/modal_live.py "$@" || rc=1
python3 tests/live/pod_failover.py || rc=1
exit "$rc"
