"""Fail if the tree carries anything that must not be published: internal names, infra ids, credentials, private task names.

Run before every push:  LIVEBENCH_SCRUB_TERMS=<your denylist> python scripts/scrub_check.py
The built-in list covers credentials and cloud ids; add your own terms with LIVEBENCH_SCRUB_TERMS. A hit in a file that
legitimately needs the word goes in ALLOW below, with a reason.
"""
from __future__ import annotations

import os
import re
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.git', '__pycache__', 'node_modules', '.venv', 'venv', 'runs', 'livebench.egg-info', 'build', 'dist'}
# LiveBench v1, frozen in v1/: published before 2.0 and never changed since, so it is not checked again.
FROZEN_DIR = 'v1'
# The tag v1's history ends at. Commits up to it were public before 2.0, so the identity check never reads them.
FROZEN_TAG = 'v1-final'
SKIP_SUFFIXES = {'.png', '.jpg', '.jpeg', '.gif', '.pdf', '.pyc'}
# Archives are opened and every member is checked: its path and, when it is text, its contents.
ARCHIVE_SUFFIXES = ('.tar.gz', '.tgz', '.tar', '.zip')

DENY = [
    # Cloud ids and secrets.
    r'\b\d{12}\b', r'\bvpc-[0-9a-f]{8,}', r'\bsubnet-[0-9a-f]{8,}', r'\bsg-[0-9a-f]{8,}', r'\bami-[0-9a-f]{8,}',
    r'dkr\.ecr\.', r'AKIA[0-9A-Z]{16}', r'sk-[A-Za-z0-9_-]{20,}', r'sk-ant-', r'xox[bpa]-', r'ghp_[A-Za-z0-9]{20,}',
    r'-----BEGIN [A-Z ]*PRIVATE KEY-----',
]
# A maintainer's own denylist (internal names, hosts, unreleased models, private task names): one regex per line in the
# file this names. It is kept out of the repository, since listing the words would publish them.
TERMS_FILE_ENV = 'LIVEBENCH_SCRUB_TERMS'
if os.environ.get(TERMS_FILE_ENV):
    DENY += [ln.strip() for ln in Path(os.environ[TERMS_FILE_ENV]).read_text().splitlines()
             if ln.strip() and not ln.lstrip().startswith('#')]
ALLOW: dict[str, set[str]] = {
    'scripts/scrub_check.py': {'*'},   # its own patterns (generic only; the private terms live outside the repo)
    # The browser fixture's own /board/<id> route, exempted from the fixture's scrub test by name.
    'tests/test_browser.py': {'board/'},
    'tasks/browser/c28_atlas_workload_rollup/fixture/atlas.tar.gz': {'board/'},   # the same route inside the fixture
    'tasks/long_agentic/giftaid/baseline/baseline.tar.gz': {'board/'},   # its /api/dashboard/ route
    # A public DeepSeek API model id: the Responses API autodetect.
    'livebench/harness/config.py': {'deepseek-flash'},
    # Example configs of models on the public leaderboard: their public names and API model ids.
    'models/example-gpt-6.3-astra.json': {'gpt-6', 'astra'},
    'models/example-deepseek-v4.1-flash-1214.json': {'deepseek-flash'},
    'models/README.md': {'gpt-6', 'astra', 'GPT-6', 'Astra'},
}
# Whole lines exempt by pattern: the paper's published author list in the README's citation.
ALLOW_LINES: dict[str, re.Pattern] = {'README.md': re.compile(r'^\s*author=\{')}
# Every commit you are about to push must use this address (set it with git config user.email).
ALLOWED_GIT_EMAIL = '@users.noreply.github.com>'
# Maintainers who commit under their own GitHub account: exempt from the denylist, which may match their names.
ALLOWED_GIT_IDENTITIES = {'anandnara-abacus <220672162+anandnara-abacus@users.noreply.github.com>'}
PATTERN = re.compile('|'.join(f'(?:{p})' for p in DENY), re.I)


def check_git_identity() -> int:
    """Commit authors and committers are published too: no personal or company addresses. Checks the commits of the
    current branch that are not on any remote yet, since those are the ones a push would publish. Commits already
    published (merges GitHub records with the merger's address, contributors' own commits) are not checked."""
    import subprocess
    git = ['git', '-C', str(ROOT)]
    try:
        tagged = subprocess.run(git + ['rev-parse', '-q', '--verify', f'refs/tags/{FROZEN_TAG}'],
                                capture_output=True).returncode == 0
        since = ['--not', '--remotes'] + ([FROZEN_TAG] if tagged else [])
        out = subprocess.run(git + ['log', 'HEAD', '--format=%an <%ae>%n%cn <%ce>'] + since,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return 0
    bad = sorted({ln for ln in out.splitlines() if ln and ln not in ALLOWED_GIT_IDENTITIES
                  and (PATTERN.search(ln) or not ln.endswith(ALLOWED_GIT_EMAIL))})
    for ln in bad:
        print(f'git identity: {ln} (allowed: *{ALLOWED_GIT_EMAIL})')
    return len(bad)


def archive_texts(path: Path) -> Iterator[tuple[str, str]]:
    """(member, text) for every regular member of a tar or zip archive; the member's path is checked as text too."""
    def decode(data: bytes) -> str:
        try:
            return data.decode()
        except UnicodeDecodeError:
            return ''
    if path.name.endswith('.zip'):
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                yield name, name + '\n' + ('' if name.endswith('/') else decode(zf.read(name)))
        return
    with tarfile.open(path) as tf:
        for m in tf:
            data = tf.extractfile(m).read() if m.isreg() else b''
            yield m.name, m.name + '\n' + decode(data)


def file_texts(path: Path, rel: str) -> Iterator[tuple[str, str]]:
    """(label, text) to check for one file: the file itself, or each member of an archive."""
    if path.name.endswith(ARCHIVE_SUFFIXES):
        for member, text in archive_texts(path):
            yield f'{rel}!{member}', text
        return
    if path.suffix in SKIP_SUFFIXES or path.suffix == '.gz':
        return
    try:
        yield rel, path.read_text()
    except UnicodeDecodeError:
        return


def main() -> int:
    hits = 0
    for path in sorted(ROOT.rglob('*')):
        parts = path.relative_to(ROOT).parts
        if not path.is_file() or SKIP_DIRS & set(parts) or parts[0] == FROZEN_DIR:
            continue
        rel = str(path.relative_to(ROOT))
        allow = ALLOW.get(rel, set())
        if '*' in allow:
            continue
        for label, text in file_texts(path, rel):
            for n, line in enumerate(text.splitlines(), 1):
                if rel in ALLOW_LINES and ALLOW_LINES[rel].match(line):
                    continue
                for m in PATTERN.finditer(line):
                    if m.group(0).lower() in allow:
                        continue
                    hits += 1
                    print(f'{label}:{n}: {m.group(0)!r}: {line.strip()[:160]}')
    hits += check_git_identity()
    print(f'{hits} hit(s)', file=sys.stderr)
    return 1 if hits else 0


if __name__ == '__main__':
    sys.exit(main())
