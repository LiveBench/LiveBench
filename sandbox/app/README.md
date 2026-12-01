# sandbox/app

`Dockerfile` for `livebench-sandbox-app`, the image the browser and long_agentic (app) tasks run in. It is built `FROM`
the base sandbox image and adds a warmed Yarn cache and the Next.js settings those suites expect. The Postgres an app
task uses runs beside the sandbox (a `postgres:16` container or pod started by the backend), not in this image. Build it
from the repository root, after the base image:

```bash
docker build -t livebench-sandbox:dev sandbox/
docker build -f sandbox/app/Dockerfile -t livebench-sandbox-app:dev .
```
