"""Local Ollama adapter (B0 client stream events + B1 server aggregates).

Loopback only. The HTTP client ignores proxy environment variables, never follows
redirects, and enforces a read timeout (maximum silence between bytes). Model
artifacts must be pinned by digest; a mismatch refuses the run.

Chunk semantics: Ollama emits NDJSON objects that usually carry one token each,
but this is *not* assumed. Content events carry ``token_count=None``; the
per-attempt QA compares B1 ``eval_count`` with the number of answer events.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
from collections.abc import Iterator
from urllib.parse import urlparse

import httpx

from chronotrace.adapters.base import (
    AdapterError,
    AdapterEvent,
    AdapterRequest,
    AttemptStatus,
    Capabilities,
    Clock,
    EventKind,
    ServerStats,
)
from chronotrace.adapters.env import gpu_snapshot, host_info
from chronotrace.protocol.models import Protocol
from chronotrace.tasks.fixed_copy import build_prompt, compliance


class AdapterRefused(Exception):
    """The adapter will not run against this configuration."""


def is_loopback_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _ns(v) -> int | None:
    return int(v) if isinstance(v, int | float) else None


class OllamaAdapter:
    def __init__(self, protocol: Protocol, transport: httpx.BaseTransport | None = None) -> None:
        opts = protocol.execution.ollama
        if opts is None:
            raise AdapterRefused("execution.ollama options missing")
        if not is_loopback_url(opts.base_url):
            raise AdapterRefused(f"base_url {opts.base_url!r} is not loopback")
        host = urlparse(opts.base_url).hostname
        if host not in protocol.privacy.allowed_hosts:
            raise AdapterRefused(f"host {host!r} not in privacy.allowed_hosts")
        self.protocol = protocol
        self.opts = opts
        self.client = httpx.Client(
            base_url=opts.base_url,
            timeout=httpx.Timeout(
                connect=opts.connect_timeout_s, read=opts.read_timeout_s, write=10.0, pool=10.0
            ),
            trust_env=False,  # never route loopback traffic through an environment proxy
            follow_redirects=False,
            transport=transport,
        )
        self._stats: ServerStats | None = None
        self._last_tag = ""

    # ------------------------------------------------------------------ contract
    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="ollama",
            boundaries=("client_event", "server_aggregate"),
            token_count_per_event=False,
            server_aggregate=True,
            network="loopback",
        )

    def _get_json(self, path: str, method: str = "GET", body: dict | None = None) -> dict:
        try:
            r = self.client.request(method, path, json=body)
        except httpx.HTTPError as e:
            raise AdapterRefused(f"cannot reach Ollama at {self.opts.base_url}: {e}") from e
        if r.status_code != 200:
            raise AdapterRefused(f"{path} returned HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    def inventory(self) -> dict:
        version = self._get_json("/api/version").get("version")
        tags = self._get_json("/api/tags").get("models", [])
        return {
            "ollama_version": version,
            "models": {
                m.get("name") or m.get("model"): {
                    "digest": m.get("digest"),
                    "size": m.get("size"),
                    "details": m.get("details"),
                }
                for m in tags
            },
        }

    def prepare(self) -> dict:
        """Verify server and pinned artifacts; return the environment manifest."""
        inv = self.inventory()
        models = {}
        for level, spec in self.opts.models.items():
            found = inv["models"].get(spec.tag)
            if found is None:
                raise AdapterRefused(f"model {spec.tag!r} (level {level}) not present; run `ollama pull`")
            if spec.digest is None:
                raise AdapterRefused(f"model {spec.tag!r} has no pinned digest; run `chronotrace pin`")
            if found["digest"] != spec.digest:
                raise AdapterRefused(f"model {spec.tag!r} digest {found['digest']} != pinned {spec.digest}")
            show = self._get_json("/api/show", "POST", {"model": spec.tag})
            models[level] = {
                "tag": spec.tag,
                "digest": found["digest"],
                "size_bytes": found.get("size"),
                "details": show.get("details") or found.get("details"),
                "template_sha256": hashlib.sha256((show.get("template") or "").encode()).hexdigest(),
                "parameters": show.get("parameters"),
            }
        return {
            # The bundled loopback stub reports a "-stub" version; its output is synthetic.
            "synthetic": str(inv["ollama_version"]).endswith("-stub"),
            "artifacts": {
                "adapter": "ollama",
                "ollama_version": inv["ollama_version"],
                "models": {lvl: {"tag": m["tag"], "digest": m["digest"]} for lvl, m in models.items()},
            },
            "models": models,
            "host": host_info(),
            "gpu": gpu_snapshot(),
            "request_options": {
                "temperature": self.opts.temperature,
                "seed": self.opts.seed,
                "num_ctx": self.opts.num_ctx,
                "keep_alive": self.opts.keep_alive,
                "num_predict": self.protocol.workload.max_output_tokens,
                "cache_bust_nonce": self.protocol.workload.cache_bust_nonce,
            },
        }

    def resource_snapshot(self) -> dict | None:
        gpu = gpu_snapshot()
        return {"gpu": gpu} if gpu else None

    def request_body(self, request: AdapterRequest) -> tuple[dict, list[str]]:
        level = request.cell[self.opts.model_factor]
        nonce = (
            hashlib.sha256(f"nonce:{request.seed}".encode()).hexdigest()[:12]
            if self.protocol.workload.cache_bust_nonce
            else None
        )
        prompt, reference = build_prompt(request.prompt_family, request.length_bin, nonce)
        body = {
            "model": self.opts.models[level].tag,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "keep_alive": self.opts.keep_alive,
            "options": {
                "temperature": self.opts.temperature,
                "seed": self.opts.seed,
                "num_predict": request.max_output_tokens,
                "num_ctx": self.opts.num_ctx,
            },
        }
        return body, reference

    def stream(self, request: AdapterRequest, clock: Clock) -> Iterator[AdapterEvent]:
        self._stats = None
        body, reference = self.request_body(request)
        self._last_tag = body["model"]
        answer: list[str] = []
        n_answer = n_reasoning = 0
        seq = 0
        try:
            with self.client.stream("POST", "/api/chat", json=body) as r:
                yield AdapterEvent(EventKind.headers, status=str(r.status_code))
                if r.status_code != 200:
                    detail = r.read().decode("utf-8", "replace")[:200]
                    raise AdapterError(AttemptStatus.error, f"HTTP {r.status_code}: {detail}")
                for line in r.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        raise AdapterError(AttemptStatus.malformed, "non-JSON stream line") from None
                    if not isinstance(obj, dict):
                        raise AdapterError(AttemptStatus.malformed, "stream line is not an object")
                    if "error" in obj:
                        raise AdapterError(AttemptStatus.error, str(obj["error"])[:200])
                    msg = obj.get("message") or {}
                    thinking = msg.get("thinking") or ""
                    content = msg.get("content") or ""
                    if thinking:
                        n_reasoning += 1
                        yield AdapterEvent(
                            EventKind.content_chunk,
                            byte_count=len(thinking.encode()),
                            content_channel="reasoning",
                            source_seq=seq,
                        )
                    if content:
                        n_answer += 1
                        answer.append(content)
                        yield AdapterEvent(
                            EventKind.content_chunk,
                            byte_count=len(content.encode()),
                            content_channel="answer",
                            source_seq=seq,
                        )
                    if obj.get("done"):
                        self._stats = self._finish(obj, answer, reference, n_answer, n_reasoning)
                        yield AdapterEvent(EventKind.end, status=str(obj.get("done_reason")))
                        return
                    if not thinking and not content:
                        yield AdapterEvent(EventKind.metadata, byte_count=0, source_seq=seq)
                    seq += 1
            raise AdapterError(AttemptStatus.disconnect, "stream ended without done=true")
        except httpx.TimeoutException as e:
            raise AdapterError(AttemptStatus.timeout, f"{type(e).__name__}") from None
        except (httpx.RemoteProtocolError, httpx.ReadError) as e:
            raise AdapterError(AttemptStatus.disconnect, f"{type(e).__name__}") from None
        except httpx.HTTPError as e:
            raise AdapterError(AttemptStatus.error, f"{type(e).__name__}") from None

    def _finish(self, obj, answer, reference, n_answer, n_reasoning) -> ServerStats:
        text = "".join(answer)
        eval_count = obj.get("eval_count")
        load_ns = _ns(obj.get("load_duration"))
        flags = []
        if load_ns is not None and load_ns > self.opts.load_flag_ms * 1e6:
            flags.append("model_load_in_request")
        if isinstance(eval_count, int):
            flags.append("eval_count_eq_answer_events" if eval_count == n_answer else "eval_count_ne_events")
        if n_reasoning:
            flags.append("reasoning_channel_present")
        extra = {
            "done_reason": obj.get("done_reason"),
            "total_duration_ns": _ns(obj.get("total_duration")),
            "load_duration_ns": load_ns,
            "prompt_eval_duration_ns": _ns(obj.get("prompt_eval_duration")),
            "answer_events": n_answer,
            "reasoning_events": n_reasoning,
            **compliance(text, reference),
            "qa_flags": flags,
        }
        if self.protocol.privacy.content_retention == "hash":
            extra["output_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        return ServerStats(
            prompt_eval_count=obj.get("prompt_eval_count"),
            eval_count=eval_count,
            eval_duration_ns=_ns(obj.get("eval_duration")),
            extra=extra,
        )

    def residency(self, tag: str) -> dict:
        """Where the model currently lives (Ollama /api/ps): bytes total vs in VRAM."""
        try:
            r = self.client.get("/api/ps")
            loaded = r.json().get("models", []) if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            loaded = None
        if loaded is None:
            return {"vram_frac": None, "loaded_models": None}
        me = next((m for m in loaded if tag in (m.get("name"), m.get("model"))), None)
        frac = None
        if me and me.get("size"):
            frac = (me.get("size_vram") or 0) / me["size"]
        return {"vram_frac": frac, "loaded_models": len(loaded)}

    def final_stats(self) -> ServerStats | None:
        """Called by the runner after the stream has ended (outside the timed window)."""
        st = self._stats
        if st is not None and "vram_frac" not in st.extra:
            res = self.residency(self._last_tag)
            st.extra.update(res)
            frac = res["vram_frac"]
            if frac is None:
                st.extra["qa_flags"].append("gpu_residency_unknown")
            elif frac < 0.999:
                st.extra["qa_flags"].append(
                    "gpu_residency_violation" if self.opts.require_full_gpu else "partial_gpu_offload"
                )
        return st

    def close(self) -> None:
        self.client.close()
