# sandbox

The container a task runs in, and the HTTP API server inside it (`server.py`: standard library, plus Playwright for the
browser and PyMuPDF for PDF reads, in the server's own venv). `tools/` holds programs installed for the model, and
`app/` the image for the app tasks; each has its own README.

```bash
docker build -t livebench-sandbox:dev sandbox/
docker build -t livebench-sandbox:sudo --build-arg AGENT_SUDO=1 sandbox/   # agent gets passwordless sudo
```

## API

All POSTs need `X-Sandbox-Auth: $SANDBOX_AUTH`; replies are JSON with some of `success`, `output`, `error`, `system`,
`base64_image`.

| Endpoint | Body | Does |
|----------|------|------|
| `GET /test` | none | Liveness (no auth). The Docker HEALTHCHECK and the k8s readiness probe use it. |
| `POST /executeCommand` | `command`, `timeout`, `isolated` (default true), `restart` | Runs `bash -lc` as the agent user. `isolated: false` uses one persistent shell (cwd and env carry over); `restart: true` replaces it. |
| `POST /performFileOperation` | `path`, `command` (`view_raw`, `view`, `overwrite`, `create`, `str_replace`), `file_text`, `old_str`, `new_str` | File I/O with the agent user's permissions. `str_replace` needs exactly one match. `view` converts PDF/DOCX to text. |
| `POST /performAction` | `action`, `coordinate`, `start_coordinate`, `text`, `scroll_direction`, `scroll_amount`, `display_dims`, `url` | Drives headless Chromium and returns a screenshot. Coordinates are rescaled from `display_dims` to the viewport. `execute_javascript` (`javascript`, optional `url` opened first) runs `page.evaluate` and returns the result as JSON in `output`. Unknown actions answer `Unknown action`. |
| `POST /scrapeUrls` | `urls`, `include_links` | Fetches each page with Crawl4AI, run as the agent user so the sandbox's egress policy applies, and returns `{success: true, output: [...]}`: one markdown string per URL, in request order, empty for a page that failed. |

Any image that implements this API works with the harness, which makes it easy to build a task-specific image (a
database, a language toolchain) `FROM` this one. `app/` is one.

## Security model

- The server runs as root. The model's commands and files run as `ubuntu`, with no sudo by default. Build with
  `--build-arg AGENT_SUDO=1` to give the agent passwordless sudo (tasks that apt-get install); none of the example
  tasks need it.
- `SANDBOX_AUTH` is removed from the server's environment at start-up. It stops *other* sandboxes on the same host from
  driving this one. It does not hide anything from the model inside this container: the model owns the box.
- Request bodies are never logged. The harness's setup commands (fixture pushes, grader paths) must not be readable by
  the model afterwards.
- **The isolation that matters is outside the container.** Run sandboxes where they cannot reach cloud credentials:
  block the instance metadata service (169.254.169.254) and pass no credentials in. The Kubernetes backend applies a
  NetworkPolicy for this. With the Docker backend on a cloud VM, block it on the host, for example:
  `iptables -I DOCKER-USER -d 169.254.169.254 -j REJECT`. Either way the harness probes from inside the sandbox before
  every task and refuses to run in one that is not sealed.
- **Sandboxes cannot reach each other.** With `--concurrency` above 1, tasks run side by side, and each task's fixture
  database and app answer without a per-sandbox secret. So the Docker backend puts every sandbox on `livebench-sandbox`,
  a bridge network with inter-container traffic off, and the Kubernetes backend's NetworkPolicy blocks egress to
  private addresses (other pods and node ports) except DNS. The fixture database listens on loopback only. If you pass
  your own `--docker-network`, keep inter-container traffic off on it. Podman cannot turn it off on a bridge, so
  under podman pass `--docker-network slirp4netns` (each sandbox gets its own network stack); the harness refuses to
  start otherwise.
- **Network.** The model needs outbound internet only for tasks that browse or search live (`browser`, `research`
  with a live provider). The harness reaches the sandbox through its API port, which the Docker backend publishes on
  127.0.0.1 only, so `--docker-network none` and `--internal` networks do not work (they drop the published port).
  To cut egress for the other categories, filter on the host instead, for example a `DOCKER-USER` rule that rejects
  traffic from the sandbox subnet to anything but the internet ranges you allow. The Kubernetes backend's
  NetworkPolicy is the place to do the same on a cluster.
- **Do not publish the API port yourself.** The server listens on port 2200 inside the container and checks
  `X-Sandbox-Auth` only when `SANDBOX_AUTH` is set. Anyone who can reach that port runs commands in the sandbox, so
  keep it on 127.0.0.1 (as the harness does) or behind a cluster network.
- **Known vulnerabilities.** The image pins the toolbox the scored runs use (a Debian 12 base without `apt-get
  upgrade`, fixed Python and npm package versions), so a scanner such as trivy reports many known CVEs in it. That is
  expected: it is built to be reproducible and to run isolated as above, not to be exposed as a service.

## Podman

Under rootful podman without a working bridge (netavark errors on `docker run`), pass `--docker-network slirp4netns`.
The harness waits on `GET /test`, not the image's HEALTHCHECK, because podman can leave the health status empty.
