"""Sandbox backend: one Docker container per task on this machine.

The same interface as K8sSandboxBackend (create / attach / delete / logs, SandboxSpec in, SandboxHandle out), so
livebench/harness/run.py treats the two alike: `--docker` instead of `--kubeconfig`. Ports are published on 127.0.0.1 only; the
fixture database (Suite.needs_fixture_db) is a second container sharing the sandbox's network namespace, so the task
reaches it at 127.0.0.1:5432 exactly as in a pod.

Isolation between sandboxes: by default every sandbox joins one dedicated bridge network, SANDBOX_NETWORK, created with
inter-container traffic off (enable_icc=false), so a sandbox cannot open a connection to another sandbox's database, app
or API; the fixture database also listens on loopback only. `--docker-network` overrides the network. Podman's bridge has no such option, so under
podman pass `--docker-network slirp4netns`, which gives each sandbox its own network stack (it reaches the internet, not
the other sandboxes or the host's loopback). An override that puts sandboxes on a shared bridge with inter-container
traffic on lets them reach each other.

Isolation from the host: what the k8s backend's NetworkPolicy does (no instance-metadata egress) is the host's job here. On a cloud VM,
either run with no instance role or set the metadata hop limit to 1 (IMDSv2), which already keeps bridge-networked
containers from reaching it. livebench/harness/run.py refuses any sandbox that can reach credentials (SandboxClient.assert_sealed),
whatever the backend.
"""
from __future__ import annotations

import json
import logging
import secrets
import subprocess
import time
import urllib.request
import uuid

from livebench.harness.sandbox.k8s_backend import (COMPUTER_API_PORT, FIXTURE_DB_IMAGE, SANDBOX_POD_LABEL, SandboxHandle,
                                                  SandboxSpec)

SANDBOX_NETWORK = 'livebench-sandbox'
SANDBOX_NETWORK_OPTS = ('-o', 'com.docker.network.bridge.enable_icc=false')


def _docker(*args: str, check: bool = True, timeout: int = 600) -> str:
    r = subprocess.run(['docker', *args], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f'docker {args[0]} failed: {r.stderr.strip()[:500]}')
    return r.stdout.strip()


def _api_up(port: int) -> bool:
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/test', timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def _mem(q: str) -> str:
    """A k8s quantity (9Gi, 512Mi) as a docker size (9g, 512m)."""
    q = q.strip()
    for suf, d in (('Gi', 'g'), ('Mi', 'm'), ('G', 'g'), ('M', 'm')):
        if q.endswith(suf):
            return q[:-len(suf)] + d
    return q


class DockerSandboxBackend:
    def __init__(self, network: str | None = None):
        _docker('version', '--format', '{{.Server.Version}}', timeout=30)
        self.network = network or self.ensure_network()
        self.namespace = 'docker'

    @staticmethod
    def ensure_network() -> str:
        """SANDBOX_NETWORK, created on first use with inter-container traffic off; refuses an existing network of that name
        that lets containers reach each other (made by hand or by another tool)."""
        found = _docker('network', 'ls', '--filter', f'name=^{SANDBOX_NETWORK}$', '--format', '{{.Name}}')
        if not found:
            try:
                _docker('network', 'create', '--driver', 'bridge', *SANDBOX_NETWORK_OPTS, SANDBOX_NETWORK)
            except RuntimeError as e:   # podman: its bridge has no enable_icc option
                raise RuntimeError('this container engine cannot turn off traffic between containers on a bridge network, so '
                                   'sandboxes could reach each other: pass --docker-network slirp4netns (podman: each sandbox '
                                   f'gets its own network stack) or a network you have isolated yourself ({e})') from e
        opts = json.loads(_docker('network', 'inspect', '--format', '{{json .Options}}', SANDBOX_NETWORK) or '{}') or {}
        if opts.get('com.docker.network.bridge.enable_icc') != 'false':
            raise RuntimeError(f'docker network {SANDBOX_NETWORK} lets containers reach each other (enable_icc is not false): '
                               f'remove it (docker network rm {SANDBOX_NETWORK}) so the harness recreates it, or pass --docker-network')
        return SANDBOX_NETWORK

    def create(self, spec: SandboxSpec, name_prefix: str = 'sbx', ready_timeout: int = 600) -> SandboxHandle:
        name = f'{name_prefix}-{uuid.uuid4().hex[:10]}'.lower().replace('_', '-')
        auth = secrets.token_hex(16)
        labels = {**spec.labels, 'app': SANDBOX_POD_LABEL}
        args = ['run', '-d', '--name', name, '--network', self.network, '--memory', _mem(spec.memory_limit),
                '--shm-size', '1g', '--tmpfs', '/tmp:exec,size=8g',
                '-e', f'SANDBOX_AUTH={auth}', '-e', f'SANDBOX_PORT={COMPUTER_API_PORT}',
                '-p', f'127.0.0.1::{COMPUTER_API_PORT}']
        for k, v in spec.extra_env.items():
            args += ['-e', f'{k}={v}']
        for port in spec.publish_ports.values():
            args += ['-p', f'127.0.0.1::{port}']
        for k, v in labels.items():
            args += ['--label', f'{k}={v}']
        try:
            _docker(*args, spec.image)
            if spec.fixture_db:
                _docker('run', '-d', '--name', f'{name}-db', '--network', f'container:{name}', '--label', f'sandbox={name}',
                        '-e', 'POSTGRES_USER=postgres', '-e', 'POSTGRES_PASSWORD=postgres', '-e', 'POSTGRES_DB=fixture',
                        FIXTURE_DB_IMAGE, '-c', 'fsync=off', '-c', 'synchronous_commit=off', '-c', 'full_page_writes=off',
                        '-c', 'listen_addresses=127.0.0.1')   # loopback only: the task reaches it at localhost
            ports = json.loads(_docker('inspect', '--format', '{{json .NetworkSettings.Ports}}', name))
            host_port = int(ports[f'{COMPUTER_API_PORT}/tcp'][0]['HostPort'])
            published = {n: int(ports[f'{p}/tcp'][0]['HostPort']) for n, p in spec.publish_ports.items()}
            self._wait_ready(name, host_port, spec.fixture_db, ready_timeout)
        except Exception:
            self._remove(name)
            raise
        handle = SandboxHandle(pod_name=name, namespace=self.namespace, node_ip='127.0.0.1', host_port=host_port,
                               auth_str=auth, published=published)
        logging.info(f'sandbox {name} ready at {handle.base_url}')
        return handle

    def _wait_ready(self, name: str, host_port: int, fixture_db: bool, timeout: int):
        """The API's own /test through the published port, not the image's HEALTHCHECK: podman (and Docker with an OCI-format
        image) can leave the health status empty for good."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            state = _docker('inspect', '--format', '{{.State.Status}}', name)
            if state.startswith(('exited', 'dead')):
                raise RuntimeError(f'sandbox {name} exited: {_docker("logs", "--tail", "50", name, check=False)[-1500:]}')
            db_ok = not fixture_db or subprocess.run(['docker', 'exec', f'{name}-db', 'pg_isready', '-U', 'postgres', '-d', 'fixture'],
                                                     capture_output=True).returncode == 0
            if state.startswith('running') and db_ok and _api_up(host_port):
                return
            time.sleep(1)
        raise TimeoutError(f'sandbox {name} not ready after {timeout}s')

    def attach(self, pod_name: str) -> SandboxHandle:
        info = json.loads(_docker('inspect', pod_name))[0]
        if info['State']['Status'] != 'running':
            raise RuntimeError(f'sandbox {pod_name} is not resumable (state {info["State"]["Status"]})')
        env = dict(e.split('=', 1) for e in info['Config']['Env'])
        ports = {k.split('/')[0]: int(v[0]['HostPort']) for k, v in info['NetworkSettings']['Ports'].items() if v}
        host_port = ports.pop(str(COMPUTER_API_PORT))
        return SandboxHandle(pod_name=pod_name, namespace=self.namespace, node_ip='127.0.0.1', host_port=host_port,
                             auth_str=env['SANDBOX_AUTH'], published={})

    def _remove(self, name: str):
        _docker('rm', '-f', f'{name}-db', check=False)
        _docker('rm', '-f', name, check=False)

    def delete(self, handle: SandboxHandle):
        self._remove(handle.pod_name)

    def logs(self, handle: SandboxHandle, tail: int = 200) -> str:
        return _docker('logs', '--tail', str(tail), handle.pod_name, check=False)
