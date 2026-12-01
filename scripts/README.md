# scripts

Maintainers' tools, not needed to run the benchmark.

- `scrub_check.py`: fails (non-zero exit) if the tree carries anything that must not be published, such as internal
  names, infrastructure ids, credentials or private task names. It reads an extra private denylist from the file
  named by `LIVEBENCH_SCRUB_TERMS`. Run it before every commit and gate on its exit code; its summary goes to stderr.
  It skips the frozen `v1/` folder, and checks commit identities only after the tag `v1-final`: both were public
  before 2.0.
