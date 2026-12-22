"""scripts/aws_gpu_test.sh must never leave anything running. Driven against a fake `aws` that keeps its state in a file."""
import json, os, signal, subprocess, sys, time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FAKE = r'''#!%s
import json, os, sys
p = os.environ["FAKE_AWS"]; s = json.load(open(p)); a = sys.argv[1:]; op = a[1]; arg = " ".join(a); have = s["have"]
s["calls"].append(arg)
def save(): json.dump(s, open(p, "w"))
if s["deny"] and ("instances" in have or not s["deny_after_launch"]) and op in s["deny"]: save(); sys.exit("UnauthorizedOperation")
KIND = {"vpc": "vpcs", "subnet": "subnets", "route-table": "route-tables", "internet-gateway": "internet-gateways", "security-group": "security-groups"}
if op == "describe-images": print("ami-1")
elif op == "describe-availability-zones": print("za\tzb")
elif op == "run-instances":
    s["user_data"] = sys.stdin.read(); err = s["launch"].pop(0) if s["launch"] else ""
    if err: save(); sys.exit(err)
    have["instances"] = ["i-1"]; have["volumes"] = ["vol-1"]; print("i-1")
elif op == "terminate-instances": s["stopping"] = True; print("i-1 shutting-down")
elif op == "wait": s["stopping"] = False; have.pop("instances", 0); have.pop("volumes", 0)
elif op == "describe-instances" and s.get("stopping") and "shutting-down" not in arg: print("")
elif op == "get-console-output": print(s["console"])
elif op.startswith("create-") and op[7:] in KIND:
    k = KIND[op[7:]]; have.setdefault(k, []).append("%%s-%%d" %% (op[7:], len(have.get(k, [])))); print(have[k][-1])
elif op.startswith("delete-"):
    k = KIND[op[7:]]
    if "instances" in have or (k == "route-tables" and have.get("subnets")) or (k == "vpcs" and set(have) != {"vpcs"}): sys.exit("DependencyViolation")
    have[k].remove(a[-1]); have[k] or have.pop(k)
elif op.startswith("describe-"): print("\t".join(have.get(op[9:], [])))
save()
''' % sys.executable


@pytest.fixture
def aws(tmp_path):
    (tmp_path / "aws").write_text(FAKE); (tmp_path / "aws").chmod(0o755)
    state = tmp_path / "state.json"

    def start(console="", launch=(), deny=(), deny_after_launch=True, **env):
        state.write_text(json.dumps({"calls": [], "have": {}, "console": console, "launch": list(launch), "deny": list(deny), "deny_after_launch": deny_after_launch}))
        return subprocess.Popen(["bash", "scripts/aws_gpu_test.sh", "run"], cwd=REPO, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
                                "FAKE_AWS": str(state), "REPO_URL": REPO, "POLL_SECONDS": "0.2", **env})
    start.state = lambda: json.loads(state.read_text())
    return start


def finish(p, aws):
    out = p.communicate(timeout=30)[0]; s = aws.state()
    assert s["have"] == {}, out
    return p.returncode, out, s


def test_success_reports_and_cleans_up(aws):
    rc, out, s = finish(aws("[ 1.0] MGTEST GPU T4\n[ 2.0] MGTEST RESULT: 9/9 checks passed\n[ 3.0] MGTEST END exit=0", EXTRA_TAGS="Team=ml"), aws)
    assert rc == 0 and "RESULT: 9/9" in out and "cleanup verified" in out
    launch = next(c for c in s["calls"] if "run-instances" in c)
    assert "--instance-initiated-shutdown-behavior terminate" in launch and "HttpTokens=required" in launch and "DeleteOnTermination=true" in launch
    assert all("{Key=Team,Value=ml}" in c for c in s["calls"] if "ec2 create-" in c and "create-route " not in c)
    assert "{Key=Team,Value=ml}" in launch and "{Key=App,Value=moregpu-gpu-test}" in launch
    assert not any("authorize-security-group-ingress" in c for c in s["calls"])
    assert s["user_data"].splitlines()[1] == "shutdown -P +60"  # the self-destruct timer is armed before anything can fail
    assert subprocess.run(["bash", "-n"], input=s["user_data"], text=True).returncode == 0


def test_failed_tests_fail_the_run_and_clean_up(aws):
    rc, out, _ = finish(aws("MGTEST [FAIL] x\nMGTEST END exit=1"), aws)
    assert rc != 0 and "cleanup verified" in out


def test_no_capacity_tries_the_next_place(aws):
    rc, _, s = finish(aws("MGTEST END exit=0", ["InsufficientInstanceCapacity"] * 2), aws)
    assert rc == 0 and [("g5.xlarge" in c) for c in s["calls"] if "run-instances" in c] == [False, False, True]


def test_refused_launch_stops_and_removes_the_security_group(aws):
    rc, out, s = finish(aws("", ["UnauthorizedOperation: explicit deny"]), aws)
    assert rc != 0 and "UnauthorizedOperation" in out and sum("run-instances" in c for c in s["calls"]) == 1


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_interrupt_cleans_up(aws, sig):
    p = aws("MGTEST START")
    for _ in range(100):
        time.sleep(0.1)
        try:
            if "instances" in aws.state()["have"]: break
        except json.JSONDecodeError: pass
    p.send_signal(sig)
    rc, out, _ = finish(p, aws)
    assert rc == 130 and "cleanup verified" in out


def test_never_claims_clean_when_aws_does_not_answer(aws):
    out = (p := aws("MGTEST END exit=0", deny=["describe-instances"])).communicate(timeout=30)[0]
    assert p.returncode != 0 and "cleanup verified" not in out and "CLEANUP NOT CONFIRMED" in out


def test_starts_nothing_without_permission_to_look(aws):
    out = (p := aws(deny=["describe-instances"], deny_after_launch=False)).communicate(timeout=30)[0]
    assert p.returncode == 2 and "not starting anything" in out
    assert not any(" create-" in c or "run-instances" in c for c in aws.state()["calls"])


def test_stops_at_once_when_results_cannot_be_read(aws):
    rc, out, _ = finish(aws(deny=["get-console-output"]), aws)
    assert rc != 0 and "ec2:GetConsoleOutput" in out and "cleanup verified" in out


def test_cleanup_waits_for_a_machine_that_is_already_shutting_down(aws, tmp_path):
    p = aws("MGTEST END exit=0"); finish(p, aws)
    state = aws.state(); state.update(have={"instances": ["i-1"], "volumes": ["vol-1"], "vpcs": ["vpc-0"]}, stopping=True)
    (tmp_path / "state.json").write_text(json.dumps(state))
    r = subprocess.run(["bash", "scripts/aws_gpu_test.sh", "cleanup"], cwd=REPO, text=True, capture_output=True, timeout=30,
                       env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "FAKE_AWS": str(tmp_path / "state.json"), "POLL_SECONDS": "0.1"})
    assert r.returncode == 0 and aws.state()["have"] == {}, r.stdout + r.stderr
