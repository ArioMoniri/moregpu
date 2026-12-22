#!/usr/bin/env python3
"""
pod_failover.py — kill a worker POD that serves a replica and check that requests keep working, then that the
replacement pod joins. Run through deploy/k8s/deploy.sh (needs kubectl and at least two workers).
"""
import os, subprocess, sys, threading, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "clients", "python"))
from moregpu import MoreGPU  # noqa: E402

pool = MoreGPU(os.environ["MOREGPU_BASE"], os.environ["MOREGPU_ADMIN_TOKEN"], timeout=300)
before = {w["id"] for w in pool.workers()}
r = pool.model_load("openai-community/gpt2", id="ha", replicas=2)
prompt = [464, 3139, 286, 4881, 318]  # "The capital of France is"
want = pool.generate(prompt, 12, id="ha")
ask = lambda: pool._req("/model/generate", "POST", {"id": "ha", "input_ids": prompt, "max_new_tokens": 12})
pool.retries = 1  # the pool must hide the failure, not the client
victim = ask()["worker"]
print(f"replicas on {r['workers']}; deleting pod {victim}", flush=True)
# CLIENTS threads ask from before the pod is deleted until a few seconds after it has left the pool
bad, served, gone, stop, end = [], [], False, False, time.time() + 90
def client():
    while time.time() < end and not stop:
        try: g = ask(); served.append(g["worker"]); g["tokens"] == want or bad.append(g)
        except Exception as e: bad.append(repr(e))
clients = [threading.Thread(target=client) for _ in range(int(os.environ.get("CLIENTS", 4)))]
for c in clients: c.start()
time.sleep(3); load = len(served); start = time.time()
kill = subprocess.Popen(["kubectl", "-n", "moregpu", "delete", "pod", victim])
while time.time() < start + 60 and not gone: gone = victim not in {w["id"] for w in pool.workers()}; time.sleep(0.05)
left_after = time.time() - start
time.sleep(3); stop = True
for c in clients: c.join()
after = [ask() for _ in range(5)] if gone else []
kill.wait()
checks = [(gone and left_after < 20, f"the deleted pod left the pool after {left_after:.1f} s"),
          (not bad and load > 0 and len(served) > load, f"all {len(served)} requests from {len(clients)} clients around the shutdown succeeded with the same tokens {bad[:2] or ''}"),
          (len(after) == 5 and all(g["tokens"] == want and g["worker"] != victim for g in after), "5 requests afterwards: same tokens, from the other replica")]
back = False
for _ in range(int(os.environ.get("REJOIN_SECONDS", 120))):
    if len({w["id"] for w in pool.workers()} - {victim}) >= len(before): back = True; break
    time.sleep(1)
checks.append((back, "Kubernetes replaced the pod and it joined the pool"))
for ok, label in checks: print(f"[{'PASS' if ok else 'FAIL'}] {label}")
pool.model_unload("ha")
sys.exit(0 if all(ok for ok, _ in checks) else 1)
