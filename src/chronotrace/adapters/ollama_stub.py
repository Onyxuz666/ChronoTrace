"""Minimal Ollama-compatible HTTP server on 127.0.0.1 for offline tests and for
calibrating the instrument end to end (HTTP framing, parsing, timestamping).

It is a synthetic process: it emits the expected copy-task words at a scripted gap
and records the ``perf_counter_ns`` at which each line was flushed, so client-side
timestamps (same process, same clock domain) can be compared exactly.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FAULTS = (None, "stall", "malformed", "error_line", "drop", "no_done", "http_500")


class StubOllama:
    def __init__(
        self,
        models: dict[str, str] | None = None,
        gap_ms: float = 5.0,
        ttfc_ms: float = 20.0,
        load_ms: float = 0.0,
        version: str = "0.0.0-stub",
        fault: str | None = None,
        stall_s: float = 5.0,
        vram_frac: float | None = 1.0,
    ) -> None:
        self.models = models or {"stub-a:1b": "a" * 64, "stub-b:1b": "b" * 64}
        self.gap_ms = gap_ms
        self.ttfc_ms = ttfc_ms
        self.load_ms = load_ms
        self.version = version
        self.fault = fault
        self.stall_s = stall_s
        self.vram_frac = vram_frac  # None -> /api/ps unavailable (404)
        self.loaded: list[str] = []
        self.send_log: list[list[int]] = []  # per /api/chat request: flush times (ns)
        self.requests: list[dict] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> StubOllama:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self) -> str:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            def log_message(self, *args) -> None:  # keep test output clean
                return

            def handle(self) -> None:  # client hang-ups are expected in fault tests
                with contextlib.suppress(ConnectionResetError, BrokenPipeError):
                    super().handle()

            def _json(self, code: int, obj: dict) -> None:
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self) -> dict:
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n) or b"{}")

            def do_GET(self) -> None:
                if self.path == "/api/ps":
                    if stub.vram_frac is None:
                        self._json(404, {"error": "not found"})
                        return
                    size = 1_000_000_000
                    self._json(
                        200,
                        {
                            "models": [
                                {"name": t, "model": t, "size": size, "size_vram": int(size * stub.vram_frac)}
                                for t in stub.loaded
                            ]
                        },
                    )
                elif self.path == "/api/version":
                    self._json(200, {"version": stub.version})
                elif self.path == "/api/tags":
                    self._json(
                        200,
                        {
                            "models": [
                                {
                                    "name": tag,
                                    "model": tag,
                                    "digest": dig,
                                    "size": 123,
                                    "details": {"quantization_level": "STUB", "family": "stub"},
                                }
                                for tag, dig in stub.models.items()
                            ]
                        },
                    )
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                body = self._body()
                if self.path == "/api/show":
                    if body.get("model") not in stub.models:
                        self._json(404, {"error": "model not found"})
                        return
                    self._json(
                        200,
                        {"details": {"quantization_level": "STUB"}, "template": "{{ .Prompt }}"},
                    )
                    return
                if self.path != "/api/chat":
                    self._json(404, {"error": "not found"})
                    return
                stub.requests.append(body)
                if body.get("model") not in stub.models:
                    self._json(404, {"error": f"model '{body.get('model')}' not found"})
                    return
                if body["model"] not in stub.loaded:
                    stub.loaded.append(body["model"])
                if stub.fault == "http_500":
                    self._json(500, {"error": "internal"})
                    return
                self._stream(body)

            def _chunk(self, obj_or_bytes) -> int:
                data = (
                    obj_or_bytes
                    if isinstance(obj_or_bytes, bytes)
                    else (json.dumps(obj_or_bytes) + "\n").encode()
                )
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
                return time.perf_counter_ns()

            def _stream(self, body: dict) -> None:
                prompt = body["messages"][-1]["content"]
                words = prompt.split("Words: ", 1)[-1].split() * 3
                n = min(int(body.get("options", {}).get("num_predict", 32)), len(words))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                sends: list[int] = []
                stub.send_log.append(sends)
                time.sleep((stub.load_ms + stub.ttfc_ms) / 1000)
                for i in range(n):
                    if i and stub.gap_ms:
                        time.sleep(stub.gap_ms / 1000)
                    if i == 3 and stub.fault == "stall":
                        time.sleep(stub.stall_s)
                    if i == 3 and stub.fault == "malformed":
                        sends.append(self._chunk(b"{not json\n"))
                        continue
                    if i == 3 and stub.fault == "error_line":
                        self._chunk({"error": "synthetic server error"})
                        self.wfile.write(b"0\r\n\r\n")
                        return
                    if i == 3 and stub.fault == "drop":
                        self.wfile.flush()
                        self.close_connection = True
                        self.connection.shutdown(socket.SHUT_RDWR)
                        return
                    msg = {"role": "assistant", "content": ("" if i == 0 else " ") + words[i]}
                    sends.append(self._chunk({"model": body["model"], "message": msg, "done": False}))
                if stub.fault != "no_done":
                    self._chunk(
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": "length" if n < len(words) else "stop",
                            "total_duration": int((stub.ttfc_ms + n * stub.gap_ms) * 1e6),
                            "load_duration": int(stub.load_ms * 1e6),
                            "prompt_eval_count": len(prompt.split()),
                            "prompt_eval_duration": int(stub.ttfc_ms * 1e6),
                            "eval_count": n,
                            "eval_duration": int(n * stub.gap_ms * 1e6),
                        }
                    )
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
