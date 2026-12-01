# models

Example model configs. `--model` takes a file path, a key (the file name without `.json`, looked up here) or inline
JSON.

| File | For |
|------|-----|
| `example-openai.json` | An OpenAI model on the Responses API |
| `example-anthropic.json` | An Anthropic model |
| `example-gemini.json` | A Gemini model |
| `example-local-vllm.json` | Any OpenAI-compatible server, here a local vLLM |

The main fields: `protocol` (`openai`, `anthropic` or `gemini`), `model`, `base_url`, `api_key_ref` (the name of the
environment variable holding the key), `effort`, `use_responses_api`, `supports_image_input`, `context_length`,
`max_output_tokens` and `stream`. Every field, including the provider-specific switches, is documented on
`ModelConfig` in `livebench/harness/config.py`.

Keys come from the environment, never from these files. `api_key` is accepted only for servers that ignore it, as in
`example-local-vllm.json`.
