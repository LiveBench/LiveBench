# Security policy

## Reporting a problem

Report security problems privately, through GitHub's
[private vulnerability reporting](https://github.com/LiveBench/LiveBench/security/advisories/new) on this repository.
Do not open a public issue.

Useful to include: what you found, how to reproduce it, and what it lets someone do.

## What counts

The model under test controls a shell, so the harness treats the sandbox as hostile. A way for code inside the sandbox
to reach credentials, the host, other sandboxes, or the answer keys and graders before the model's last turn is a
security problem. So is a way for a file read out of a sandbox to harm the host.

Known vulnerabilities (CVEs) in the sandbox image's packages are expected and are not reports in themselves: the image
pins the toolbox the scored runs use and is built to run isolated. `sandbox/README.md` explains the security model and
how to run the sandbox safely.

LiveBench v1 (`v1/`, the tag `v1-final`) is frozen and gets no fixes.
