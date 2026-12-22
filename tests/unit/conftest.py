import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "apps", "worker"))
sys.path.insert(0, os.path.join(REPO, "tests"))
sys.argv = [sys.argv[0], "--cpu"]  # worker_torch parses argv at import; keep it on CPU and away from pytest's flags
