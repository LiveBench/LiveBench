"""Sandbox backend: one sandbox pod per task on a Kubernetes (k3s) node.

The pod runs the pinned sandbox image with a per-pod auth string (SANDBOX_AUTH), emptyDir
/tmp and /var/log, and no home-dir mount. The container's API port is
exposed through a unique hostPort so a harness running anywhere on the VPC can reach it at
<node-ip>:<host-port> without cluster networking.
"""
from __future__ import annotations

import logging
import secrets
import time
import uuid
from dataclasses import dataclass, field

from kubernetes import client, config
from kubernetes.client.rest import ApiException

COMPUTER_API_PORT = 2200
HOST_PORT_RANGE = (31000, 31999)
# Fully qualified: podman resolves no short names unless registries.conf lists a search registry (containerd and Docker
# default to docker.io, so this is the same image there).
FIXTURE_DB_IMAGE = 'docker.io/library/postgres:16-alpine'
SANDBOX_POD_LABEL = 'livebench-sandbox'
# Egress policy on every sandbox pod. (1) No cloud instance metadata service: a sandbox that reaches IMDS holds the
# node's instance role, and if that role can read the benchmark's private fixtures (graders, answer keys) the model can
# download and replay them. (2) No private addresses: the other sandboxes (pod IPs, and their published ports on the
# node's IP) are there, and a task's fixture database and app answer without a per-sandbox secret, so one task's model
# could read or rewrite another's graded state. DNS in kube-system is the one private destination a sandbox needs; the
# harness still reaches the sandbox (ingress, and its replies). A node-level iptables rule is lost on reboot; this policy
# lives in the cluster API and the CNI's policy controller enforces it on any node. livebench/harness/run.py still probes
# from inside the pod (SandboxClient.assert_sealed), because a cluster without a policy controller accepts the object and
# enforces nothing. The name is kept so an update replaces the earlier policy: policies add up.
SANDBOX_NO_IMDS_POLICY_NAME = 'livebench-sandbox-no-imds'
SANDBOX_IMDS_CIDR = '169.254.169.254/32'
SANDBOX_PRIVATE_CIDRS = ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '100.64.0.0/10')


def _fixture_db_container() -> list:
    """The per-task Postgres sidecar (Suite.needs_fixture_db): the task's fixtures talk to 127.0.0.1:5432 with these
    exact credentials, identical in the Docker backend. fsync off and friends are safe here -- the data lives for one
    task and is thrown away with the pod."""
    env = {'POSTGRES_USER': 'postgres', 'POSTGRES_PASSWORD': 'postgres',
           'POSTGRES_DB': 'fixture', 'PGDATA': '/tmp/pgdata'}
    return [client.V1Container(
        name='fixture-db',
        image=FIXTURE_DB_IMAGE,
        image_pull_policy='IfNotPresent',
        env=[client.V1EnvVar(name=k, value=v) for k, v in env.items()],
        # loopback only: the task reaches it at localhost in the pod; nothing outside the pod may
        args=['-c', 'fsync=off', '-c', 'synchronous_commit=off', '-c', 'full_page_writes=off', '-c', 'listen_addresses=127.0.0.1'],
        volume_mounts=[client.V1VolumeMount(name='scratch', mount_path='/tmp', sub_path='pg')],
        startup_probe=client.V1Probe(
            _exec=client.V1ExecAction(command=['pg_isready', '-U', 'postgres', '-d', 'fixture']),
            failure_threshold=60, period_seconds=2),
        resources=client.V1ResourceRequirements(requests={'cpu': '250m', 'memory': '512Mi'},
                                                limits={'memory': '2Gi'}),
    )]


@dataclass
class SandboxSpec:
    """Defaults: an idle sandbox is ~220MB RSS and CPU is bursty, so pods are memory-bound (2.5Gi
    request, 9Gi limit) with a small CPU request."""
    image: str
    cpu: str = '250m'
    memory_request: str = '2.5Gi'
    memory_limit: str = '9Gi'
    ephemeral_storage: str = '40Gi'
    labels: dict = field(default_factory=dict)
    extra_env: dict = field(default_factory=dict)
    # Extra container ports to publish on the node, as {name: container_port}. The sandbox API
    # is always published; this is for a suite that serves something the HARNESS or a JUDGE must
    # reach from outside the pod -- app serves the built app and its 1.0-weight judge
    # drives a browser against it from the runner. A suite whose server is only reached from inside
    # the pod (browser talks to its fixture over loopback) needs nothing here.
    # Port names are k8s IANA_SVC_NAME: <=15 chars, lowercase alphanumeric and '-'.
    publish_ports: dict = field(default_factory=dict)
    # Add the per-task Postgres sidecar (_fixture_db_container). Off by default -- a pod that needs no database should
    # not pay 512Mi for one.
    fixture_db: bool = False


@dataclass
class SandboxHandle:
    pod_name: str
    namespace: str
    node_ip: str
    host_port: int
    auth_str: str
    # {name: host_port} for each SandboxSpec.publish_ports entry, assigned at create time.
    published: dict = field(default_factory=dict)

    @property
    def base_url(self) -> str:
        return f'http://{self.node_ip}:{self.host_port}'

    def published_url(self, name: str) -> str:
        """Externally reachable URL for a published port, e.g. the URL a judge drives."""
        if name not in self.published:
            raise KeyError(f'port {name!r} was not published; spec.publish_ports had {sorted(self.published)}')
        return f'http://{self.node_ip}:{self.published[name]}'


class K8sSandboxBackend:
    def __init__(self, kubeconfig_path: str, namespace: str = 'livebench'):
        config.load_kube_config(config_file=kubeconfig_path)
        self.core = client.CoreV1Api()
        self.namespace = namespace
        self.ensure_no_imds_policy()

    def ensure_no_imds_policy(self):
        """Create (or reset) the namespace's sandbox egress policy; see SANDBOX_NO_IMDS_POLICY_NAME. Idempotent, and
        run when the backend connects, before it creates any pod. run.py's probe still checks the result inside the
        pod, because a cluster without a policy controller accepts the object and enforces nothing."""
        policy = client.V1NetworkPolicy(
            metadata=client.V1ObjectMeta(name=SANDBOX_NO_IMDS_POLICY_NAME),
            spec=client.V1NetworkPolicySpec(
                pod_selector=client.V1LabelSelector(match_labels={'app': SANDBOX_POD_LABEL}),
                policy_types=['Egress'],
                egress=[
                    client.V1NetworkPolicyEgressRule(to=[client.V1NetworkPolicyPeer(ip_block=client.V1IPBlock(
                        cidr='0.0.0.0/0', _except=[SANDBOX_IMDS_CIDR, *SANDBOX_PRIVATE_CIDRS]))]),
                    client.V1NetworkPolicyEgressRule(
                        to=[client.V1NetworkPolicyPeer(namespace_selector=client.V1LabelSelector(
                            match_labels={'kubernetes.io/metadata.name': 'kube-system'}))],
                        ports=[client.V1NetworkPolicyPort(protocol=pr, port=53) for pr in ('UDP', 'TCP')]),
                ]))
        net = client.NetworkingV1Api()
        try:
            net.create_namespaced_network_policy(self.namespace, policy)
        except ApiException as e:
            if e.status != 409:
                raise
            net.replace_namespaced_network_policy(SANDBOX_NO_IMDS_POLICY_NAME, self.namespace, policy)

    def _used_host_ports(self) -> set[int]:
        used = set()
        for pod in self.core.list_namespaced_pod(self.namespace).items:
            for c in pod.spec.containers:
                for p in (c.ports or []):
                    if p.host_port:
                        used.add(p.host_port)
        return used

    def _pick_host_ports(self, count: int = 1) -> list[int]:
        """Distinct free host ports, allocated together.

        Together matters: _used_host_ports reads the API, and a port picked for THIS pod is not in
        the API until the pod is created. Calling a single-port picker twice could therefore hand
        the same port to two containers in the same pod, which k8s rejects at admission -- so the
        ports chosen so far are held locally and excluded.
        """
        used = self._used_host_ports()
        lo, hi = HOST_PORT_RANGE
        picked: list[int] = []
        for _ in range(count):
            for _attempt in range(200):
                port = secrets.randbelow(hi - lo + 1) + lo
                if port not in used:
                    used.add(port)
                    picked.append(port)
                    break
            else:
                raise RuntimeError('no free host port in range')
        return picked

    def _pick_host_port(self) -> int:
        return self._pick_host_ports(1)[0]

    def create(self, spec: SandboxSpec, name_prefix: str = 'sbx', ready_timeout: int = 600) -> SandboxHandle:
        pod_name = f'{name_prefix}-{uuid.uuid4().hex[:10]}'.lower().replace('_', '-')
        auth_str = secrets.token_hex(16)
        extra_names = sorted(spec.publish_ports)
        all_ports = self._pick_host_ports(1 + len(extra_names))
        host_port, extra_host_ports = all_ports[0], all_ports[1:]
        published = dict(zip(extra_names, extra_host_ports))
        env = {
            'SANDBOX_PORT': str(COMPUTER_API_PORT),
            'SANDBOX_AUTH': auth_str,
            **spec.extra_env,
        }
        pod = client.V1Pod(
            metadata=client.V1ObjectMeta(name=pod_name, labels={**spec.labels, 'app': SANDBOX_POD_LABEL}),
            spec=client.V1PodSpec(
                restart_policy='Never',
                enable_service_links=False,
                termination_grace_period_seconds=15,
                dns_config=client.V1PodDNSConfig(options=[client.V1PodDNSConfigOption(name='ndots', value='1')]),
                containers=[client.V1Container(
                    name='sandbox',
                    image=spec.image,
                    image_pull_policy='IfNotPresent',
                    env=[client.V1EnvVar(name=k, value=v) for k, v in env.items()],
                    ports=[client.V1ContainerPort(container_port=COMPUTER_API_PORT, host_port=host_port, name='api')] + [
                        client.V1ContainerPort(container_port=spec.publish_ports[n], host_port=published[n], name=n)
                        for n in extra_names],
                    resources=client.V1ResourceRequirements(
                        requests={'cpu': spec.cpu, 'memory': spec.memory_request, 'ephemeral-storage': '4Gi'},
                        limits={'memory': spec.memory_limit, 'ephemeral-storage': spec.ephemeral_storage}),
                    startup_probe=client.V1Probe(
                        http_get=client.V1HTTPGetAction(path='/test', port=COMPUTER_API_PORT),
                        failure_threshold=300, initial_delay_seconds=3, period_seconds=2),
                    volume_mounts=[
                        client.V1VolumeMount(name='scratch', mount_path='/tmp', sub_path='tmp'),
                        client.V1VolumeMount(name='scratch', mount_path='/var/log', sub_path='varlog'),
                    ],
                ),
                ] + (_fixture_db_container() if spec.fixture_db else []),
                volumes=[client.V1Volume(name='scratch', empty_dir=client.V1EmptyDirVolumeSource())],
            ),
        )
        self.core.create_namespaced_pod(self.namespace, pod)
        try:
            node_ip = self._wait_ready(pod_name, ready_timeout)
        except Exception:
            # The caller holds no handle yet, so its own `finally: if handle: delete(handle)` cannot
            # fire and the pod is leaked. A slow pod usually goes Running shortly after the wait
            # gives up, then holds a node slot and its memory request for the rest of the run.
            self._delete_pod(pod_name)
            raise
        handle = SandboxHandle(pod_name=pod_name, namespace=self.namespace, node_ip=node_ip, host_port=host_port,
                               auth_str=auth_str, published=published)
        logging.info(f'sandbox {pod_name} ready at {handle.base_url}')
        return handle

    def _pod_diagnosis(self, pod) -> str:
        """Why the pod never became ready, carried in the exception itself.

        create() deletes the pod the moment the wait gives up, so whatever is not captured here is
        gone with it -- the message is the only record that survives. Unschedulable ('0/1 nodes are
        available: 1 node(s) didn't have free ports for the requested pod ports'), ImagePullBackOff
        and a crash-looping sidecar all otherwise arrive as an identical bare 'not ready after 600s'.
        """
        if pod is None or pod.status is None:
            return ' (pod was never read)'
        parts = []
        for cond in (pod.status.conditions or []):
            if cond.status != 'True' and (cond.reason or cond.message):
                parts.append(f'{cond.type}={cond.reason or cond.status}: {(cond.message or "")[:300]}'.strip())
        for cs in (pod.status.container_statuses or []) + (pod.status.init_container_statuses or []):
            waiting = cs.state.waiting if cs.state else None
            if waiting is not None:
                parts.append(f'container {cs.name} waiting: {waiting.reason or ""} {(waiting.message or "")[:300]}'.strip())
            elif not cs.ready:
                parts.append(f'container {cs.name} not ready')
        return f' (phase={pod.status.phase}' + (('; ' + '; '.join(parts)) if parts else '') + ')'

    def _wait_ready(self, pod_name: str, timeout: int) -> str:
        deadline = time.time() + timeout
        last_phase = None
        pod = None  # a non-positive timeout never enters the loop; the diagnosis must not NameError
        while time.time() < deadline:
            pod = self.core.read_namespaced_pod(pod_name, self.namespace)
            phase = pod.status.phase
            if phase != last_phase:
                logging.info(f'sandbox {pod_name}: phase={phase}')
                last_phase = phase
            if phase in ('Failed', 'Succeeded'):
                raise RuntimeError(f'sandbox pod {pod_name} ended in phase {phase}{self._pod_diagnosis(pod)}')
            statuses = pod.status.container_statuses or []
            if phase == 'Running' and statuses and all(s.ready for s in statuses):
                return pod.status.host_ip
            time.sleep(2)
        raise TimeoutError(f'sandbox pod {pod_name} not ready after {timeout}s{self._pod_diagnosis(pod)}')

    def attach(self, pod_name: str) -> SandboxHandle:
        """The handle of a sandbox this harness created earlier, rebuilt from the live pod (run.py --resume).

        Everything create() returned is on the pod itself: the auth string in its env, the API and published host
        ports on the container, the node ip in its status. So a checkpoint names only the pod, and carries no secret.
        Refuses a pod that is gone or not Running with every container ready: its workspace is not the one the
        checkpoint describes, and a resumed conversation must continue in the same sandbox or not at all.
        """
        pod = self.core.read_namespaced_pod(pod_name, self.namespace)   # ApiException 404 when it is gone
        statuses = pod.status.container_statuses or []
        if pod.status.phase != 'Running' or not statuses or not all(s.ready for s in statuses):
            raise RuntimeError(f'sandbox pod {pod_name} is not resumable{self._pod_diagnosis(pod)}')
        c = next(c for c in pod.spec.containers if c.name == 'sandbox')
        env = {e.name: e.value for e in (c.env or [])}
        ports = {p.name: p.host_port for p in (c.ports or []) if p.host_port}
        return SandboxHandle(pod_name=pod_name, namespace=self.namespace, node_ip=pod.status.host_ip, host_port=ports.pop('api'),
                             auth_str=env['SANDBOX_AUTH'], published=ports)

    def delete(self, handle: SandboxHandle):
        self._delete_pod(handle.pod_name, handle.namespace)

    def _delete_pod(self, pod_name: str, namespace: str | None = None):
        """Delete by NAME, so a pod that never produced a handle can still be cleaned up."""
        try:
            self.core.delete_namespaced_pod(pod_name, namespace or self.namespace, grace_period_seconds=5)
        except ApiException as e:
            if e.status != 404:
                raise

    def logs(self, handle: SandboxHandle, tail: int = 200) -> str:
        return self.core.read_namespaced_pod_log(handle.pod_name, handle.namespace, tail_lines=tail)
