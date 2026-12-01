"""A scripted OpenAI-compatible /v1/chat/completions server, for testing the harness without a real model.

Each request is answered with the next step of a script: a list of {"tool": name, "args": {...}} or {"text": "..."}.
Every request body is appended to <log> so a test can check what the harness actually sent.

  python tests/fake_openai.py <port> <script.json> <log.jsonl>
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_server(port: int, script: list[dict], log_path: str) -> ThreadingHTTPServer:
    lock = threading.Lock()
    state = {'i': 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
            with lock:
                i = state['i']
                state['i'] += 1
                with open(log_path, 'a') as f:
                    f.write(json.dumps(body) + '\n')
            step = script[min(i, len(script) - 1)]
            msg = {'role': 'assistant', 'content': step.get('text') or ''}
            finish = 'stop'
            if 'tool' in step:
                msg['tool_calls'] = [{'id': f'call_{i}', 'type': 'function',
                                      'function': {'name': step['tool'], 'arguments': json.dumps(step['args'])}}]
                finish = 'tool_calls'
            out = {'id': f'chatcmpl-{i}', 'object': 'chat.completion', 'created': 0, 'model': body.get('model', 'fake'),
                   'choices': [{'index': 0, 'message': msg, 'finish_reason': finish}],
                   'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


if __name__ == '__main__':
    port, script_path, log = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    make_server(port, json.loads(open(script_path).read()), log).serve_forever()
