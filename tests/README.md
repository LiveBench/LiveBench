# tests

End-to-end and grader tests. None needs an API key: `fake_openai.py` is a scripted OpenAI-compatible server that plays
the model, and `conftest.py` runs the sandbox server on the host as the current user.

```bash
pip install -e '.[test]' -c constraints.txt
python -m pytest
```

| File | Covers |
|------|--------|
| `test_server.py` | The sandbox API contract (`sandbox/server.py`) |
| `test_e2e_demo.py` | The whole stack on the demo suite: CLI, loop, model layer, tools, grading |
| `test_quiz.py` | data_analysis and reasoning through `livebench.runners.quiz`, including `--regrade` |
| `test_tablereformat_optimized.py` | Table grading with and without Python optimization (`-O`) |
| `test_coding.py` | The coding suite: the reference fix scores 1; no change, a regression or an edited test scores 0 |
| `test_browser.py` | The browser fixture's pins, the grader, and the suite's setup and grading flow |
| `test_design.py` | The PDF grader on real documents (`fixtures/`), and the suite end to end |
| `test_research.py` | residue_limit_v3 and its key |
| `test_cli_longitudinal.py` | coldchain end to end with its real driver and grader |
| `test_long_agentic_app.py` | giftaid's pins and the suite's boundary flow, without building the app |
| `test_docker_demo.py` | The demo suite in the real image through the Docker backend |

Two environment variables move tests onto the real image: `LIVEBENCH_TEST_SANDBOX_IMAGE=<image>` runs the
host-sandbox tests in one container each instead, and `LIVEBENCH_TEST_IMAGE=<image>` enables `test_docker_demo.py`,
which is skipped otherwise. Tests that need Docker, Playwright browsers or design API keys skip when those are missing.
