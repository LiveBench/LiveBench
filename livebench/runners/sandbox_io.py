"""Moving files between the runner and a sandbox, for suites: seed a directory in, hash a tree, read files out.

Everything goes through the sandbox API's executeCommand, as base64, in chunks small enough that no single request is
large. Files read out of a sandbox are untrusted input: callers cap what they read (`max_bytes`) and never execute it
on the runner.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import shlex
import tarfile
import uuid
from pathlib import Path

from livebench.harness.sandbox.client import SandboxClient

CHUNK = 60_000
READ_CHUNK = 1 << 20
# Never part of a tree's identity: VCS metadata, caches, bytecode.
IGNORED_PARTS = frozenset({'.git', '__pycache__', '.pytest_cache', 'node_modules', '.mypy_cache', '.ruff_cache'})


def _push_b64(sandbox: SandboxClient, b64: str) -> str:
    tmp = f'/tmp/push-{uuid.uuid4().hex}.b64'
    sandbox.run(f': > {tmp}')
    for i in range(0, len(b64), CHUNK):
        sandbox.run(f"printf %s '{b64[i:i + CHUNK]}' >> {tmp}")
    return tmp


def push_dir(sandbox: SandboxClient, local: Path, remote: str, owner: str | None = None) -> None:
    """Copy a local directory's contents into `remote` in the sandbox (created if missing)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for p in sorted(local.rglob('*')):
            if IGNORED_PARTS & set(p.relative_to(local).parts):
                continue
            tar.add(p, arcname=str(p.relative_to(local)), recursive=False)
    tmp = _push_b64(sandbox, base64.b64encode(buf.getvalue()).decode())
    r = shlex.quote(remote)
    chown = f' && chown -R {owner} {r}' if owner else ''
    sandbox.run(f'mkdir -p {r} && base64 -d {tmp} | tar -xz -C {r} && rm -f {tmp}{chown}')


def push_files(sandbox: SandboxClient, files: dict[str, bytes], remote: str) -> None:
    """Write {relative path: bytes} under `remote` in the sandbox."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for rel, data in sorted(files.items()):
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    tmp = _push_b64(sandbox, base64.b64encode(buf.getvalue()).decode())
    sandbox.run(f'mkdir -p {shlex.quote(remote)} && base64 -d {tmp} | tar -xz -C {shlex.quote(remote)} && rm -f {tmp}')


def local_manifest(root: Path) -> dict[str, str]:
    """{relative path: sha256} of every regular file under `root`, ignoring IGNORED_PARTS."""
    out = {}
    for p in sorted(root.rglob('*')):
        rel = p.relative_to(root)
        if p.is_file() and not p.is_symlink() and not (IGNORED_PARTS & set(rel.parts)):
            out[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# Runs in the sandbox with the image's python3. Prints one JSON object; symlinks are listed, never followed.
_MANIFEST_PY = r'''
import hashlib, json, os, sys
root, ignored = sys.argv[1], set(json.loads(sys.argv[2]))
out = {}
for d, dirs, files in os.walk(root):
    dirs[:] = [x for x in dirs if x not in ignored]
    for f in files:
        p = os.path.join(d, f)
        rel = os.path.relpath(p, root)
        if os.path.islink(p):
            out[rel] = 'symlink:' + os.readlink(p)
        elif os.path.isfile(p):
            h = hashlib.sha256()
            with open(p, 'rb') as fh:
                for b in iter(lambda: fh.read(1 << 20), b''):
                    h.update(b)
            out[rel] = h.hexdigest()
print(json.dumps(out))
'''


def remote_manifest(sandbox: SandboxClient, root: str) -> dict[str, str]:
    """{relative path: sha256 (or 'symlink:<target>')} of the tree under `root` in the sandbox."""
    cmd = (f'python3 -c {shlex.quote(_MANIFEST_PY)} {shlex.quote(root)} {shlex.quote(json.dumps(sorted(IGNORED_PARTS)))}')
    res = sandbox.execute_command(cmd, timeout=300)
    out = (res.get('output') or '').strip().splitlines()
    if not out:
        raise RuntimeError(f'manifest of {root} failed: {(res.get("error") or "")[-500:]}')
    return json.loads(out[-1])


def diff_manifests(base: dict[str, str], now: dict[str, str]) -> tuple[list[str], list[str]]:
    """(changed or added paths, deleted paths)."""
    changed = sorted(p for p, h in now.items() if base.get(p) != h)
    deleted = sorted(p for p in base if p not in now)
    return changed, deleted


def read_file(sandbox: SandboxClient, path: str, max_bytes: int = 5_000_000) -> bytes | None:
    """A file's bytes from the sandbox, or None if it is missing, not a regular file, or larger than max_bytes."""
    q = shlex.quote(path)
    size = (sandbox.execute_command(f'[ -f {q} ] && [ ! -L {q} ] && stat -c %s {q} || echo MISSING', timeout=60)
            .get('output') or '').strip()
    if not size.isdigit() or int(size) > max_bytes:
        return None
    parts = []
    # The server keeps the last 2 MB of a command's output: read 1 MiB per call.
    for i in range(0, max(1, -(-int(size) // READ_CHUNK))):
        res = sandbox.execute_command(f'dd if={q} bs={READ_CHUNK} skip={i} count=1 status=none | base64 -w0', timeout=300)
        parts.append(base64.b64decode((res.get('output') or '').strip()))
    data = b''.join(parts)
    return data if len(data) == int(size) else None
