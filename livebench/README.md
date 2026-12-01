# livebench

The Python package. Three parts, each with its own README:

| Package | What |
|---------|------|
| `harness/` | The engine: the `run` and `judge` commands, the agent loop, the model layer, the tools, the sandbox client |
| `runners/` | The suites: one per kind of task, each owning its prompt, tools, setup and grading call |
| `judges/` | The graders, one per category |

Install it from a checkout (`pip install -e . -c constraints.txt`, see the root `README.md`). It reads tasks, model
configs and `constraints.txt` from the repository root, so it is not meant to run as an installed wheel on its own.
