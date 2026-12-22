"""Deployment manifests: mistakes that only show up on a cluster otherwise."""
import glob, os, re

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "deploy", "k8s", "base")


def test_every_container_can_use_a_locally_loaded_image():
    # an untagged image defaults to imagePullPolicy Always, so one container without the setting makes the pod pull from a registry
    for f in glob.glob(os.path.join(BASE, "*.yaml")):
        s = open(f).read()
        for m in re.finditer(r"^( +)(?:- )?image: .*\n(.*)\n", s, re.M):
            assert m[2] == m[1] + "imagePullPolicy: IfNotPresent", f"{os.path.basename(f)}: {m[0]}"
