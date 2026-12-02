# harness/llm

`litellm_model.py`: the one entry point through which the loop calls a model, on litellm (version pinned in
`constraints.txt`, enforced by `../litellm_pin.py`). It turns a `ModelConfig` (`../config.py`) into a litellm call for
the OpenAI (Chat Completions or Responses), Anthropic or Gemini protocol, streams the reply, and returns the text, tool
calls and token usage the loop records.

Provider quirks are handled here, each with a comment saying what it fixes: stream clients that recover a dropped
Responses or Anthropic stream, Gemini continuation of a cut reply, and the mapping of provider errors to a retry or an
unmeasured task. Nothing here retries on another model or silently changes a request.

`bedrock_auth.py`: `auth: bedrock`, short-term Amazon Bedrock API keys minted from the host's AWS credentials and
re-minted before they expire or after a 401.
