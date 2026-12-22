"""scripts/aws_gpu_test.sh must never leave anything running. Driven against a fake `aws` that keeps its state in a file."""
import json, os, signal, subprocess, sys, time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FAKE = r'''#!%s
import json, os, sys
p = os.environ["FAKE_AWS"]; s = json.load(open(p)); a = sys.argv[1:]; op = a[1]; arg = " ".join(a)
s["calls"].append(arg)
def out(x): print(x)
if op == "describe-images": out("ami-1")
elif op == "describe-vpcs": out("vpc-1")
elif op == "describe-subnets": out("subnet-a\tsubnet-b")
elif op == "create-security-group": s["sg"] = "sg-1"; out("sg-1")
elif op == "describe-security-groups": out(s["sg"])
elif op == "delete-security-group":
    assert not s["instance"], "security group deleted while an instance still uses it"
    s["sg"] = ""
elif op == "run-instances":
    s["user_data"] = sys.stdin.read()
    if s["launch"]: err = s["launch"].pop(0)
    else: err = ""
    if err: json.dump(s, open(p, "w")); sys.exit(err)
    s["instance"] = "i-1"; out("i-1")
elif op == "describe-instances": out(s["instance"])
elif op == "terminate-instances": s["instance"] = ""; out("i-1 shutting-down")
elif op == "describe-volumes": out("vol-1" if s["instance"] else "")
elif op == "get-console-output": out(s["console"])
json.dump(s, open(p, "w"))
''' % sys.executable


@pytest.fixture
def aws(tmp_path):
    (tmp_path / "aws").write_text(FAKE); (tmp_path / "aws").chmod(0o755)
    state = tmp_path / "state.json"

    def start(console="", launch=(), **env):
        state.write_text(json.dumps({"calls": [], "sg": "", "instance": "", "console": console, "launch": list(launch)}))
        return subprocess.Popen(["bash", "scripts/aws_gpu_test.sh", "run"], cwd=REPO, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
                                "FAKE_AWS": str(state), "REPO_URL": REPO, "POLL_SECONDS": "0.2", **env})
    start.state = lambda: json.loads(state.read_text())
    return start


def finish(p, aws):
    out = p.communicate(timeout=30)[0]; s = aws.state()
    assert s["instance"] == "" and s["sg"] == "", out
    return p.returncode, out, s


def test_success_reports_and_cleans_up(aws):
    rc, out, s = finish(aws("[ 1.0] MGTEST GPU T4\n[ 2.0] MGTEST RESULT: 9/9 checks passed\n[ 3.0] MGTEST END exit=0", EXTRA_TAGS="Team=ml"), aws)
    assert rc == 0 and "RESULT: 9/9" in out and "cleanup verified" in out
    launch = next(c for c in s["calls"] if "run-instances" in c)
    assert "--instance-initiated-shutdown-behavior terminate" in launch and "HttpTokens=required" in launch and "DeleteOnTermination=true" in launch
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
            if aws.state()["instance"]: break
        except json.JSONDecodeError: pass
    p.send_signal(sig)
    rc, out, _ = finish(p, aws)
    assert rc == 130 and "cleanup verified" in out
