# judges/research_keys

One deterministic answer key per research task, named after the task: `<task_id>.py`. `../research.py` loads the key
the task's record names and runs it on the report the model left in its project directory. No model and no network.

A key's docstring gives its point breakdown. `residue_limit_v3.py` is the key for the example task in
`tasks/research/residue_limit_v3/`.
