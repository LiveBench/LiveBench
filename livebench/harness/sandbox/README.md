# harness/sandbox

The harness's side of the sandbox. The image and the server inside it are in `sandbox/` at the repository root.

| File | What |
|------|------|
| `client.py` | `SandboxClient`: the HTTP client for the sandbox API, size-capped reads, and `assert_sealed`, the probe that refuses a sandbox that can reach cloud credentials |
| `docker_backend.py` | `--docker`: one container per task on this machine, API port published on 127.0.0.1 only |
| `k8s_backend.py` | `--kubeconfig`: one pod per task on a Kubernetes node, with a NetworkPolicy that blocks the metadata service |
