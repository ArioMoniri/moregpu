# Deploying the pool as pods

| Variant | Workers | Needs |
|---|---|---|
| `base` | 2 CPU pods | any cluster |
| `gpu` | 2 pods, one whole NVIDIA GPU each | the NVIDIA device plugin (managed GPU node pools have it) |
| `gpu-shared` | 2 pods sharing one GPU, no isolation | k3s with the NVIDIA container toolkit; test machines only |

```bash
docker build -t moregpu-coordinator .
```

```bash
docker build -f Dockerfile.worker -t moregpu-worker .
```

Push the images to a registry your cluster can read and set their names with `kustomize edit set image`, or load them straight
into a local cluster (`kind load docker-image …`, `k3s ctr images import …`). Then, on the cluster `kubectl` points at:

```bash
bash deploy/k8s/deploy.sh gpu
```

The first run creates the `moregpu-pool` Secret: tokens, the sealing key and a self-signed certificate that workers pin. Later runs
keep it. The pool is reachable inside the cluster only; use `kubectl port-forward` or your own ingress. Remove everything with
`kubectl delete namespace moregpu`.

## Testing a deployment

```bash
bash deploy/k8s/deploy.sh base bash scripts/pod_tests.sh --skip vjepa
```

This runs real checkpoints through the pods (speech round trip, LeWM planning), then deletes a worker pod that is serving and checks
that requests continue and the replacement joins. CI does the same on every pull request, in a [kind](https://kind.sigs.k8s.io) cluster.

## Testing on an AWS GPU

```bash
bash scripts/aws_gpu_test.sh run
```

It starts one GPU machine in a temporary network of its own, runs k3s and the pods above on it, prints the results and deletes everything. The commit must be pushed
first. The machine accepts no inbound connections and has no IAM role; results arrive through its serial console.

**Nothing is left running:** the script terminates the machine on success, error and Ctrl-C, then checks that no machine, disk
or network remains. If your computer goes offline, the machine still terminates itself after `MAX_MINUTES` (60). To check or
clean up by hand:

```bash
bash scripts/aws_gpu_test.sh cleanup
```

The credentials must allow `ec2:GetConsoleOutput`; without it the script stops at once, because it could never read the results.
The AWS account needs quota for "Running On-Demand G and VT instances" (4 vCPU). If its policy requires certain tags, pass
`EXTRA_TAGS="Key=Value"`. The *AWS GPU pods* workflow runs the same script from GitHub; it is manual and needs the `AWS_ROLE_ARN`
repository variable.
