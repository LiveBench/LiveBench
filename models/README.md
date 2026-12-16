# models

Example model configs. `--model` takes a file path, a key (the file name without `.json`, looked up here) or inline
JSON.

| File | For |
|------|-----|
| `example-openai.json` | An OpenAI model on the Responses API |
| `example-anthropic.json` | An Anthropic model |
| `example-gemini.json` | A Gemini model |
| `example-local-vllm.json` | Any OpenAI-compatible server, here a local vLLM |
| `example-bedrock.json` | A model on Amazon Bedrock's OpenAI-compatible endpoint, here Ergo 1.0, with `auth: bedrock` |
| `example-glm-5.4.json` | GLM-5.4 on Z.AI's API (chat completions, `ZAI_API_KEY`) |
| `example-minimax-m4.json` | MiniMax M4 on MiniMax's API (Responses, `MINIMAX_API_KEY`) |
| `example-qwen4-35b-a3b.json` | Qwen4-35B-A3B on Alibaba Model Studio, US (Virginia) region (Responses, `DASHSCOPE_API_KEY`) |
| `example-muse-ember-1.1.json` | Muse Ember 1.1 on Meta's Model API (Responses, `META_API_KEY`; streamed, since the API ends a non-streamed call at about 600 s; `prompt_cache_key` so one task's calls hit the same prompt cache) |
| `example-gpt-6.3-astra.json` | GPT-6.3 Astra on OpenAI's API (Responses, `OPENAI_API_KEY`; `server_compaction`, so the API compacts a long history instead of the harness cutting it) |
| `example-deepseek-v4.1-flash-1214.json` | DeepSeek V4.1 Flash 1214 on DeepSeek's API (Responses, `DEEPSEEK_API_KEY`; streamed) |

The main fields: `protocol` (`openai`, `anthropic` or `gemini`), `model`, `base_url`, `api_key_ref` (the name of the
environment variable holding the key), `effort`, `use_responses_api`, `supports_image_input`, `context_length`,
`max_output_tokens` and `stream`. Every field, including the provider-specific switches, is documented on
`ModelConfig` in `livebench/harness/config.py`.

Keys come from the environment, never from these files. `api_key` is accepted only for servers that ignore it, as in
`example-local-vllm.json`. With `auth: bedrock` there is no key at all: the harness mints short-term Amazon Bedrock API
keys from the host's AWS credentials (an instance profile, `AWS_PROFILE` or the usual chain) and re-mints them before they
expire. It needs botocore (`pip install -e .[bedrock]`) and credentials allowed to invoke the model.
