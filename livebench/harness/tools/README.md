# harness/tools

The tools a model can call. Each is a schema the model sees plus code that runs it against the sandbox API. A suite
picks its tool list from these (`livebench/runners/`).

| File | Tools |
|------|-------|
| `base.py` | The `Tool` base class: schema, argument validation, execution |
| `bash.py` | `bash`: a command in an isolated or persistent shell, with background jobs |
| `files.py` | Batch file read, write and string replace, and ripgrep search |
| `browser.py` | `browser_open`, `browser_act`, `browser_read_page`, `submit_answer` |
| `web_search.py` | `web_search` through a pluggable provider (`LIVEBENCH_SEARCH_PROVIDER`), `scrape_url_content` through the sandbox |
| `coding.py` | The coding suite's guarded bash, `run_tests` and `submit_fix` |
| `app_tools.py` | The tools the long_agentic_app system prompt promises |
| `stop.py` | `stop`: the model ends the task with a message |
| `common.py` | Shared helpers: rendering sandbox replies, rebasing paths onto the sandbox home, cleaning terminal output |
