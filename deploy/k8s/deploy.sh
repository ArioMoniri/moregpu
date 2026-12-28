#!/usr/bin/env bash
# deploy.sh — deploy a MoreGPU pool to the current kubectl context, optionally run a command against it.
#   bash deploy/k8s/deploy.sh base|gpu|gpu-shared [command…]
# REPLICAS=N in the environment changes the number of workers.
# The images `moregpu-coordinator` and `moregpu-worker` must be available to the cluster (see docs/DEPLOY.md).
# The first run creates the moregpu-pool Secret (tokens, sealing key, self-signed certificate); later runs keep it.
# The command gets MOREGPU_BASE, MOREGPU_ADMIN_TOKEN and SSL_CERT_FILE through a temporary port-forward.
set -euo pipefail
cd "$(dirname "$0")"
VARIANT="${1:?usage: deploy.sh base|gpu|gpu-shared [command…]}"; shift
[ -f "$VARIANT/kustomization.yaml" ] || { echo "no such variant: $VARIANT" >&2; exit 2; }
NS=moregpu; PORT="${PORT:-18787}"
TMP="$(mktemp -d)"; chmod 700 "$TMP"; PF=""
trap '[ -z "$PF" ] || kill "$PF" 2>/dev/null || true; rm -rf "$TMP"' EXIT

kubectl get namespace "$NS" >/dev/null 2>&1 || kubectl create namespace "$NS"
if ! kubectl -n "$NS" get secret moregpu-pool >/dev/null 2>&1; then
  openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 365 -subj "/CN=moregpu-coordinator" \
    -addext "subjectAltName=DNS:moregpu-coordinator,DNS:localhost,IP:127.0.0.1" \
    -keyout "$TMP/tls.key" -out "$TMP/tls.crt" 2>/dev/null
  openssl x509 -in "$TMP/tls.crt" -outform DER | sha256sum | cut -d' ' -f1 | tr -d '\n' >"$TMP/pin"
  python3 - "$TMP" <<'PY'
import base64, datetime, json, os, secrets, sys
d = sys.argv[1]
cfg = {"adminToken": secrets.token_urlsafe(24), "joinToken": secrets.token_urlsafe(18),
       "tenantKeyB64": base64.b64encode(os.urandom(32)).decode(),
       "created": datetime.datetime.now(datetime.timezone.utc).isoformat(), "keyEpoch": 0, "removedPubkeys": []}
json.dump(cfg, open(f"{d}/pool.json", "w"))
open(f"{d}/join-token", "w").write(cfg["joinToken"]); open(f"{d}/admin-token", "w").write(cfg["adminToken"])
PY
  kubectl -n "$NS" create secret generic moregpu-pool --from-file="$TMP"
fi
kubectl apply -k "$VARIANT"
[ -z "${REPLICAS:-}" ] || kubectl -n "$NS" scale deploy/moregpu-worker --replicas="$REPLICAS"
kubectl -n "$NS" rollout status deploy/moregpu-coordinator --timeout=180s
kubectl -n "$NS" rollout status deploy/moregpu-worker --timeout=600s
[ $# -gt 0 ] || { echo "pool is up in namespace $NS"; exit 0; }

secret() { kubectl -n "$NS" get secret moregpu-pool -o "jsonpath={.data.$1}" | base64 -d; }
secret 'tls\.crt' >"$TMP/ca.crt"
export MOREGPU_BASE="https://127.0.0.1:$PORT" SSL_CERT_FILE="$TMP/ca.crt" MOREGPU_ADMIN_TOKEN; MOREGPU_ADMIN_TOKEN="$(secret admin-token)"
kubectl -n "$NS" port-forward svc/moregpu-coordinator "$PORT:8787" >"$TMP/port-forward.log" 2>&1 & PF=$!
WANT="$(kubectl -n "$NS" get deploy moregpu-worker -o 'jsonpath={.spec.replicas}')"
fleet() { curl -sf --cacert "$TMP/ca.crt" "$MOREGPU_BASE/health" | python3 -c 'import json,sys;print(json.load(sys.stdin)["fleet"])' 2>/dev/null || echo 0; }
for _ in $(seq 90); do [ "$(fleet)" -ge "$WANT" ] && break; sleep 1; done
[ "$(fleet)" -ge "$WANT" ] || { echo "only $(fleet) of $WANT workers joined" >&2; kubectl -n "$NS" logs -l app=moregpu-worker --tail=30 >&2; exit 1; }
cd ../..; rc=0; "$@" || rc=$?
if [ "$rc" != 0 ]; then
  # only event lines from the coordinator: its start-up banner prints the pool's tokens
  { kubectl -n "$NS" logs deploy/moregpu-coordinator -c coordinator --tail=200 | grep -a '\[coord:' | tail -n 40
    kubectl -n "$NS" logs -l app=moregpu-worker --tail=20 --prefix; } >&2 || true
fi
exit "$rc"
