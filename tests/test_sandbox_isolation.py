"""Sandboxes cannot reach each other: Kubernetes egress policy, Docker network, fixture database on loopback."""
from __future__ import annotations

import json

import pytest

from livebench.harness.sandbox import docker_backend as db
from livebench.harness.sandbox import k8s_backend as kb


def test_k8s_policy_blocks_imds_and_private_addresses_but_allows_dns():
    created = []

    class Net:
        def create_namespaced_network_policy(self, ns, policy):
            created.append(policy)

    backend = kb.K8sSandboxBackend.__new__(kb.K8sSandboxBackend)
    backend.namespace = 'livebench'
    orig, kb.client.NetworkingV1Api = kb.client.NetworkingV1Api, Net
    try:
        backend.ensure_no_imds_policy()
    finally:
        kb.client.NetworkingV1Api = orig
    (pol,) = created
    assert pol.spec.policy_types == ['Egress']   # ingress (the harness reaching the API port) is untouched
    internet, dns = pol.spec.egress
    (peer,) = internet.to
    assert peer.ip_block.cidr == '0.0.0.0/0' and internet.ports is None
    assert set(peer.ip_block._except) == {'169.254.169.254/32', '10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '100.64.0.0/10'}
    (dpeer,) = dns.to
    assert dpeer.namespace_selector.match_labels == {'kubernetes.io/metadata.name': 'kube-system'}
    assert sorted((p.protocol, p.port) for p in dns.ports) == [('TCP', 53), ('UDP', 53)]


def test_k8s_fixture_db_listens_on_loopback_only():
    (c,) = kb._fixture_db_container()
    assert c.args[c.args.index('listen_addresses=127.0.0.1') - 1] == '-c'


@pytest.mark.parametrize('exists, icc, ok', [(False, 'false', True), (True, 'false', True), (True, None, False), (True, 'true', False)])
def test_docker_network_has_inter_container_traffic_off(monkeypatch, exists, icc, ok):
    calls = []

    def fake(*args, **kw):
        calls.append(args)
        if args[:2] == ('network', 'ls'):
            return db.SANDBOX_NETWORK if exists else ''
        if args[:2] == ('network', 'inspect'):
            return json.dumps({} if icc is None else {'com.docker.network.bridge.enable_icc': icc})
        return ''

    monkeypatch.setattr(db, '_docker', fake)
    if ok:
        assert db.DockerSandboxBackend.ensure_network() == db.SANDBOX_NETWORK
    else:
        with pytest.raises(RuntimeError, match='reach each other'):
            db.DockerSandboxBackend.ensure_network()
    made = [a for a in calls if a[:2] == ('network', 'create')]
    assert made == ([('network', 'create', '--driver', 'bridge', *db.SANDBOX_NETWORK_OPTS, db.SANDBOX_NETWORK)] if not exists else [])


def test_docker_engine_without_icc_option_is_refused_with_a_way_out(monkeypatch):
    """podman: `network create -o com.docker.network.bridge.enable_icc=false` fails; say what to pass instead."""
    def fake(*args, **kw):
        if args[:2] == ('network', 'ls'):
            return ''
        if args[:2] == ('network', 'create'):
            raise RuntimeError('docker network failed: unsupported bridge network option com.docker.network.bridge.enable_icc')
        return ''

    monkeypatch.setattr(db, '_docker', fake)
    with pytest.raises(RuntimeError, match='--docker-network slirp4netns'):
        db.DockerSandboxBackend.ensure_network()
