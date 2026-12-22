#!/usr/bin/env python3
"""
pod_failover.py — kill a worker POD that serves a replica and check that requests keep working, then that the
replacement pod joins. Run through deploy/k8s/deploy.sh (needs kubectl and at least two workers).
"""
import os, subprocess, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "clients", "python"))
from moregpu import MoreGPU  # noqa: E402

pool = MoreGPU(os.environ["MOREGPU_BASE"], os.environ["MOREGPU_ADMIN_TOKEN"], timeout=300)
before = {w["id"] for w in pool.workers()}
r = pool.model_load("openai-community/gpt2", id="ha", replicas=2)
prompt = [464, 3139, 286, 4881, 318]  # "The capital of France is"
want = pool.generate(prompt, 12, id="ha")
victim = pool._req("/model/generate", "POST", {"id": "ha", "input_ids": prompt, "max_new_tokens": 12})["worker"]
print(f"replicas on {r['workers']}; deleting pod {victim}", flush=True)
subprocess.run(["kubectl", "-n", "moregpu", "delete", "pod", victim, "--grace-period=0", "--force"], check=True)
got = [pool._req("/model/generate", "POST", {"id": "ha", "input_ids": prompt, "max_new_tokens": 12}) for _ in range(5)]
ok = all(g["tokens"] == want and g["worker"] != victim for g in got)
print(f"[{'PASS' if ok else 'FAIL'}] 5 requests after the kill: same tokens, served by {sorted({g['worker'] for g in got})}")
back = False
for _ in range(120):
    now = {w["id"] for w in pool.workers()} - {victim}
    if len(now) >= len(before): back = True; break
    time.sleep(1)
print(f"[{'PASS' if back else 'FAIL'}] Kubernetes replaced the pod and it joined the pool")
pool.model_unload("ha")
sys.exit(0 if ok and back else 1)
