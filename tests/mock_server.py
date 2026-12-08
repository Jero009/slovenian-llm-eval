"""Mock OpenAI-compatible server (LM Studio style) for testing run-eval.sh.

Mimics the two endpoints lm-eval needs:
  GET  /v1/models        -> three fake models
  POST /v1/completions   -> loglikelihood (echo+logprobs) or generation

Loglikelihood responses mimic OpenAI echo behaviour: logprobs cover the full
prompt plus one generated token (lm-eval slices [ctxlen:-1]).

Usage: python mock_server.py <port> [--no-logprobs]
  --no-logprobs: reject echo+logprobs requests with 400 (simulates servers
  without likelihood support, to test run-eval.sh's generative fallback).
"""
import json
import sys

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_IDS = ["qwen3.5-9b-instruct", "gams3-12b-instruct", "totally-unknown-model"]
GEN_ANSWER = "Pariz"


class Handler(BaseHTTPRequestHandler):
    reject_echo = False

    def log_message(self, format, *args):
        pass

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _reject(self, message, code=400):
        body = json.dumps({"error": message}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send({"data": [{"id": m} for m in MODEL_IDS]})
        else:
            self._send({"error": "not found"})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except Exception:
            self._reject("bad request")
            return

        if self.reject_echo and req.get("echo"):
            self._reject("logprobs and echo are not supported")
            return

        prompt = req["prompt"]
        if not isinstance(prompt, str):
            prompt = prompt[0]

        if req.get("echo") and req.get("logprobs"):
            # pseudo-tokenize on whitespace, keep char offsets
            tokens, offsets = [], []
            pos = 0
            for part in prompt.split(" "):
                tokens.append(part)
                offsets.append(pos)
                pos += len(part) + 1
            logprobs = [-0.5] * len(tokens)
            top = [{t: -0.5, "alt": -1.5} for t in tokens]
            # + the single generated token (max_tokens=1)
            tokens.append("<gen>")
            logprobs.append(-0.2)
            top.append({"<gen>": -0.2, "alt": -0.9})
            self._send({
                "id": "mock",
                "choices": [{
                    "text": prompt,
                    "logprobs": {
                        "tokens": tokens,
                        "token_logprobs": logprobs,
                        "top_logprobs": top,
                        "text_offset": offsets,
                    },
                }],
            })
        else:
            text = GEN_ANSWER
            for stop in req.get("stop") or []:
                if isinstance(stop, str) and stop in text:
                    text = text[: text.index(stop)]
            self._send({
                "id": "mock",
                "choices": [{"text": text}],
            })


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 1234
    Handler.reject_echo = "--no-logprobs" in sys.argv
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
