"""HTTP client for the sandbox image's API server.

Every call is a plain JSON POST/GET with the X-Sandbox-Auth header (sandbox/server.py). Responses are dicts with
`output`, `error`, `system` (and `base64_image`) keys.
"""
from __future__ import annotations

import logging
import time

import requests

DEFAULT_TIMEOUT = 300


class SandboxError(RuntimeError):
    pass


class SandboxNotSealed(RuntimeError):
    """The sandbox can reach cloud credentials, so the model could read the benchmark's own fixtures. Never run a task
    there: the row ends in `error` (unmeasured, to be rerun) instead of a score that may be a leak."""


# Prints one line per credential source the model could use. IMDS: any HTTP status means reachable (a sealed pod times
# out, curl prints 000). Env and ~/.aws cover credentials handed to the pod some other way.
SANDBOX_CREDENTIAL_PROBE = (
    "c=$(curl -s -m 3 -o /dev/null -w '%{http_code}' -X PUT http://169.254.169.254/latest/api/token "
    "-H 'X-aws-ec2-metadata-token-ttl-seconds: 10'); [ \"$c\" = 000 ] || echo \"imds http $c\"; "
    "env | grep -oE '^AWS_(ACCESS_KEY_ID|SECRET_ACCESS_KEY|SESSION_TOKEN|PROFILE|CONTAINER_CREDENTIALS[A-Z_]*)=' ; "
    "for f in ~/.aws/credentials ~/.aws/config /root/.aws/credentials; do [ -e \"$f\" ] && echo \"file $f\"; done; "
    "echo PROBE_DONE")



def is_unreachable(exc: BaseException) -> bool:
    """True when the exception says the sandbox ITSELF could not be reached.

    Deliberately narrow. `requests.ConnectionError` is a connection that was never established --
    the pod is gone, OOMKilled, or its proxy is dead -- and `ConnectTimeout` is a subclass of it.
    A `ReadTimeout` is NOT unreachable: a long but legitimate command times out that way, and a
    guard that counted those would abort healthy runs. Nor is a `SandboxError`: the server
    answered, it just answered badly.
    """
    return isinstance(exc, requests.ConnectionError)


class SandboxClient:
    def __init__(self, base_url: str, auth_str: str):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        self.session.headers['X-Sandbox-Auth'] = auth_str

    def wait_until_ready(self, timeout: int = 300):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = self.session.get(f'{self.base_url}/test', timeout=5)
                if r.ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(2)
        raise SandboxError(f'sandbox at {self.base_url} not ready after {timeout}s')

    def post(self, endpoint: str, data: dict | None = None, timeout: int = DEFAULT_TIMEOUT) -> dict:
        url = f'{self.base_url}/{endpoint}'
        r = self.session.post(url, json=data or {}, timeout=timeout)
        if r.status_code != 200:
            raise SandboxError(f'{endpoint} -> {r.status_code}: {r.text[:500]}')
        try:
            return r.json()
        except ValueError:
            return {'output': r.text}

    def get(self, endpoint: str, timeout: int = 60):
        r = self.session.get(f'{self.base_url}/{endpoint}', timeout=timeout)
        if r.status_code != 200:
            raise SandboxError(f'{endpoint} -> {r.status_code}: {r.text[:500]}')
        return r

    # --- thin wrappers over the endpoints the tools use ---

    def execute_command(self, command: str, timeout: int = 120, isolated: bool = True, **extra) -> dict:
        data = {'command': command, 'timeout': timeout, 'isolated': isolated, **extra}
        http_timeout = timeout + 30 if timeout >= 300 else DEFAULT_TIMEOUT
        if timeout >= 300:
            data['allow_large_timeout'] = True
        return self.post('executeCommand', data, timeout=http_timeout)

    def file_operation(self, **data) -> dict:
        return self.post('performFileOperation', data)

    def assert_sealed(self):
        """Raise SandboxNotSealed if anything in the pod can obtain cloud credentials (see SANDBOX_CREDENTIAL_PROBE)."""
        out = self.run(SANDBOX_CREDENTIAL_PROBE, timeout=30)
        if 'PROBE_DONE' not in out:
            raise SandboxNotSealed(f'credential probe did not complete: {out[-300:]!r}')
        found = [ln for ln in out.splitlines() if ln.strip() and ln.strip() != 'PROBE_DONE']
        if found:
            raise SandboxNotSealed(f'sandbox can reach cloud credentials ({"; ".join(found)}); refusing to run the task')


    def run(self, command: str, timeout: int = 120) -> str:
        """Convenience for harness-side setup: raise on a failed command, return stdout."""
        res = self.execute_command(command, timeout=timeout)
        if res.get('error'):
            logging.debug(f'sandbox command stderr: {res["error"][:2000]}')
        return res.get('output', '') or ''
