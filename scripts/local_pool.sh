#!/usr/bin/env bash
# local_pool.sh — start a throwaway loopback pool (coordinator + N torch workers), run a command against it, tear down.
#   bash scripts/local_pool.sh python3 tests/live/modal_live.py
# The command gets MOREGPU_BASE and MOREGPU_ADMIN_TOKEN. Env: WORKERS (1), PORT (8793), WORKER_ARGS (--cpu).
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8793}"; TMP="$(mktemp -d)"; PIDS=()
cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$TMP"; }
trap cleanup EXIT
PORT="$PORT" MOREGPU_BIND=127.0.0.1 MOREGPU_CONFIG="$TMP/pool.json" MOREGPU_INSECURE=1 \
  deno run --allow-net --allow-env --allow-read --allow-write apps/coordinator/server.ts >"$TMP/coord.log" 2>&1 & PIDS+=($!)
for _ in $(seq 60); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 0.5; done
field() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$TMP/pool.json" "$1"; }
export MOREGPU_BASE="http://127.0.0.1:$PORT" MOREGPU_ADMIN_TOKEN; MOREGPU_ADMIN_TOKEN="$(field adminToken)"
for i in $(seq "${WORKERS:-1}"); do
  # shellcheck disable=SC2086  # WORKER_ARGS is a word list on purpose
  python3 apps/worker/worker_torch.py --server "ws://127.0.0.1:$PORT/ws" --token "$(field joinToken)" --name "w$i" \
    ${WORKER_ARGS---cpu} >"$TMP/w$i.log" 2>&1 & PIDS+=($!)
done
for _ in $(seq 120); do
  [ "$(curl -sf "$MOREGPU_BASE/health" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("fleet",0))' 2>/dev/null || echo 0)" -ge "${WORKERS:-1}" ] && break
  sleep 0.5
done
rc=0; "$@" || rc=$?
[ "$rc" = 0 ] || tail -n 20 "$TMP"/*.log
exit "$rc"
