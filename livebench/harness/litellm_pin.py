"""The litellm version harness model calls run on: the pin in constraints.txt, the single source of truth.

The harness patches litellm internals (Responses replay, the Gemini continuation client, the stream clients) and the
request litellm builds differs by version: on an older litellm a Gemini request carried every thought signature twice
and asked for a different thinking budget than the labelled effort, so a run made off the pin is not comparable with
one made on it. Install with `pip install -e . -c constraints.txt`.

`check()` returns what a run records about it (manifest.json, row provenance) and raises UnpinnedLitellm on any other
version, unless the run says, with a reason, that it is a deliberate experiment (run.py --allow-unpinned-litellm, or
OVERRIDE_ENV for an entry point without the flag). The override is recorded next to the version.

Both versions are read once per process (_STARTUP), at the first check, which harness.run makes before any work: a
process keeps the litellm it imported, so what is on disk later must not fail it.
"""
from __future__ import annotations

import importlib.metadata
import os
import re
from pathlib import Path
from typing import Optional

CONSTRAINTS = Path(__file__).resolve().parents[2] / 'constraints.txt'
# Set by run.py --allow-unpinned-litellm (to its reason) so LitellmModel's own check, and any child process, sees the
# same deliberate override; set it by hand only for an entry point that has no flag. Its value is the recorded reason.
OVERRIDE_ENV = 'LIVEBENCH_ALLOW_UNPINNED_LITELLM'


# {'pinned', 'running'}: what this process started with (see the module docstring), filled by the first check; and
# 'verdict' once check_resume() has accepted a resumed run's process.
_STARTUP: dict = {}


class UnpinnedLitellm(RuntimeError):
    """The installed litellm is not the pinned one and no override was given (or the pin cannot be read)."""


def pinned() -> str:
    """The `litellm==<version>` line of constraints.txt, as it is on disk now."""
    try:
        text = CONSTRAINTS.read_text()
    except OSError as e:
        raise UnpinnedLitellm(f'cannot read the litellm pin: {CONSTRAINTS} ({e.strerror}). Install from '
                              f'it (-c constraints.txt).') from e
    for ln in text.splitlines():
        m = re.match(r'litellm==(\S+)', ln.strip())
        if m:
            return m.group(1)
    raise UnpinnedLitellm(f'{CONSTRAINTS}: no litellm== pin')


def installed() -> Optional[str]:
    """The installed distribution's version (litellm 1.105 has no __version__ attribute), or None."""
    try:
        return importlib.metadata.version('litellm')
    except importlib.metadata.PackageNotFoundError:
        return None


def _startup() -> tuple[str, Optional[str]]:
    """(pin, installed litellm) as this process first read them; later reads return the same."""
    if 'pinned' not in _STARTUP:
        _STARTUP['pinned'] = pinned()
    if 'running' not in _STARTUP:
        _STARTUP['running'] = installed()
    return _STARTUP['pinned'], _STARTUP['running']


def check(override: Optional[str] = None, what: str = 'this run') -> dict:
    """{'version', 'pinned'} plus 'unpinned_override' (the reason) when the litellm this process runs is not the pin it
    started with and an override was given (`override`, else OVERRIDE_ENV). Raises UnpinnedLitellm when it is not the
    pin and none was. Both are read once per process (_STARTUP)."""
    if 'verdict' in _STARTUP:      # check_resume() accepted this process for its run: every later check agrees
        return dict(_STARTUP['verdict'])
    want, have = _startup()
    rec = {'version': have, 'pinned': want}
    if have == want:
        return rec
    reason = (override or os.environ.get(OVERRIDE_ENV) or '').strip()
    if not reason:
        raise UnpinnedLitellm(
            f'{what} needs litellm=={want} (constraints.txt); this python has '
            f'{have or "no litellm"}. Another version builds different requests (Gemini: duplicated thought signatures and '
            f'a different thinking config), so its numbers are not comparable. Install the pin:\n'
            f'    pip install -e . -c constraints.txt\n'
            f'or, for a deliberate experiment on this version, pass --allow-unpinned-litellm "<reason>" '
            f'(or set {OVERRIDE_ENV}="<reason>"); it is recorded in manifest.json and every row\'s provenance.')
    return {**rec, 'unpinned_override': reason}


def check_resume(recorded: Optional[dict], override: Optional[str] = None, what: str = 'this run') -> dict:
    """check() for a process that resumes a run (run.py --resume), given the `litellm` record of the run's manifest.

    The question on a resume is consistency within the run, not the pin on disk now: a runner restart or a resume after
    the job was killed relaunches the job on its OLD code in a new process, while a pin bump has meanwhile installed the
    new litellm and pin into the shared python. So:
      - installed == the version the run recorded: proceed. When that is not the current pin, the record says so with
        `resumed_on_run_version` (a flag, not an override; the run's own override reason, if it had one, is carried);
      - installed != the recorded version: check() as for a fresh start (rc 4 off the pin unless overridden);
      - no recorded version (a run started before the field): check(), flagged `run_version_unknown`.
    The verdict holds for the rest of the process (LitellmModel's own check returns it)."""
    want, have = _startup()
    if recorded and recorded.get('version') and recorded['version'] == have:
        rec = {'version': have, 'pinned': want}
        if have != want:
            rec['resumed_on_run_version'] = True
            if recorded.get('unpinned_override'):
                rec['unpinned_override'] = recorded['unpinned_override']
    elif recorded and recorded.get('version'):
        rec = check(override, what)
    else:
        rec = {**check(override, what), 'run_version_unknown': True}
    _STARTUP['verdict'] = rec
    return dict(rec)
