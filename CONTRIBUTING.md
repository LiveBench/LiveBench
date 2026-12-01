# Contributing to LiveBench

LiveBench is run in the open: the harness, the graders and the example tasks are here, and anyone can run them. This
page says how to ask for a model, how to report a problem, and what we will and will not take into the repository.
Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).

## Getting a model on the leaderboard

The scores on [livebench.ai](https://livebench.ai) come from runs we do ourselves on the private, scored task set.
Nobody else can produce a board score, because the scored tasks are not public.

**How to ask.** Open a
[model request](https://github.com/LiveBench/LiveBench/issues/new?template=model_request.yml) issue, one per model.
Search first: if the model already has an open request, add a 👍 to it instead of opening another, and we close
duplicates. Model developers can also write to [livebench@livebench.ai](mailto:livebench@livebench.ai).

**What a model needs.**

- It is publicly available: a public API anyone can sign up for, or open weights served by at least one public
  provider. We do not evaluate private endpoints, demos or models only one team can reach.
- It has a stable model id that will still answer the same way after we score it.
- The request names the provider, the model id, and the reasoning or effort settings the developer recommends.

**How we choose.** We cannot run every request. We give priority to models many people ask for (the 👍 count on the
request), new frontier and widely used open-weight models, and new versions of models already on the board. We pick
the settings each model runs with and list them on the board.

**What happens to the request.** When a model is on the board we close its request with a link. A request that has
not been picked up within six months is closed as stale; if the model still matters, open a new one.

**What we do not accept.** Self-reported scores, submitted answers, and scores from running this repository yourself
are not posted to the board. The example and demo tasks here show how the benchmark works; a score on them is not a
LiveBench score.

## Running a model yourself

You do not need to change the repository to run a model: write a model config (`models/README.md`) and pass it with
`--model`. That works for any OpenAI-, Anthropic- or Gemini-compatible endpoint, local servers included. Model configs
for individual models are not taken as pull requests.

## Reporting a problem

Open a [bug report](https://github.com/LiveBench/LiveBench/issues/new?template=bug_report.yml) and say which part it
concerns: the harness, the sandbox image, a grader, the website, or LiveBench v1.

- **Graders.** The graders are exactly the ones the published releases score with, so a board score and a score from
  this repository agree. A confirmed grader bug is fixed in a release: the fix, the board re-scored with it, and a note
  in the changelog all land together. We do not merge a scoring change on its own.
- **LiveBench v1** (`v1/`, the tag `v1-final`) is frozen. We do not fix v1 bugs or add v1 model configs. Data Analysis
  and Reasoning still use v1's scorers; a bug in those is a grader bug above.
- **Security problems** go through GitHub's private vulnerability reporting on this repository, never a public issue.

## Pull requests

Welcome: fixes to the harness, the sandbox image and the documentation, support for new model providers in the model
layer, and new tools or backends that do not change how existing tasks score. Open an issue first for anything large.

Before opening one, run the tests (`python -m pytest`; no API key needed) and `ruff check livebench tests scripts`.
If your change touches the agent loop, a tool or a grader, say so in the description. Those can move scores, and you
cannot measure that without the private task set, so we do: we run the change on it before merging, and you are not
expected to.

By contributing you agree that your contribution is licensed under the repository's licence (Apache 2.0, `LICENSE`).
