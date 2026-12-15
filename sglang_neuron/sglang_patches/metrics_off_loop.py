# SPDX-License-Identifier: Apache-2.0
"""Build the HTTP server's /metrics exposition off the event loop.

Upstream's ``add_prometheus_middleware`` mounts prometheus_client's ASGI app over a ``MultiProcessCollector``. That app
builds the whole exposition (it reads and merges every scheduler process's metric files) synchronously inside its
coroutine, so the server's asyncio loop serves nothing else until it is done: about 0.35 s for an idle 64-rank prefill
(3.3 MB, 18K series) and up to ~1 s under load. An AgentX hour that scrapes both servers continuously blocked the
prefill server's loop 606 s and the decode server's 482 s (TTFT_FRONT_STUDY.md section 7): every request that arrived in
such a window waited for it before its route even started, and so did the first token streamed back by the decode.

The replacement mounts the same collector, but the exposition is built by ``generate_latest`` in a worker thread
(``asyncio.to_thread``); concurrent scrapes share one build, and a build younger than ``SGLANG_NEURON_METRICS_CACHE_S``
(default 1.0 s) is served again. The collector's merge is pure Python, so the thread holds the GIL for most of a build,
but CPython hands it back every switch interval (5 ms), so the loop keeps serving requests while a build runs instead of
stopping for all of it. The content is upstream's text exposition (the same series and values; a cached body is at
most the cache age old); upstream's optional gzip encoding and ``name[]`` filter are not offered.
``SGLANG_NEURON_METRICS_ON_LOOP=1`` keeps upstream's route.

The HTTP server runs in the launching process, so this is a launch hook. Target md5-pinned against upstream SGLang
43881a7: ``utils.common.add_prometheus_middleware``; relied on: ``entrypoints.http_server`` calls that same function by its
module-level name (replaced there).

Upstream: a fix SGLang can take as it is (any multi-process server with a slow scrape blocks its loop the same way)."""

from __future__ import annotations

import os

UPSTREAM = ("sglang.srt.utils.common", "add_prometheus_middleware")
TARGET = ("sglang.srt.entrypoints.http_server", "add_prometheus_middleware")
_TARGETS_MD5 = {UPSTREAM: "b4d187cdd9524f65a985a4ee5203ca70"}


def add_prometheus_middleware(app):
    """/metrics as upstream (a MultiProcessCollector registry), its exposition built in a worker thread."""
    import asyncio
    import re
    import time

    from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest, multiprocess
    from starlette.routing import Mount

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    ttl = float(os.environ.get("SGLANG_NEURON_METRICS_CACHE_S", "1.0"))
    state = {"t": float("-inf"), "body": b"", "lock": None}
    headers = [(b"content-type", CONTENT_TYPE_LATEST.encode())]

    async def metrics_app(scope, receive, send):
        if scope["type"] != "http":
            return
        if time.monotonic() - state["t"] > ttl:
            if state["lock"] is None:
                state["lock"] = asyncio.Lock()
            async with state["lock"]:  # concurrent scrapes wait for one build
                if time.monotonic() - state["t"] > ttl:
                    state["body"] = await asyncio.to_thread(generate_latest, registry)
                    state["t"] = time.monotonic()
        body = state["body"]
        await send({"type": "http.response.start", "status": 200,
                    "headers": headers + [(b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    metrics_route = Mount("/metrics", metrics_app)
    # upstream's workaround for the 307 redirect of /metrics
    metrics_route.path_regex = re.compile("^/metrics(?P<path>.*)$")
    app.routes.append(metrics_route)


def register(registry, replace) -> None:
    from sglang_neuron.sglang_patches import source_guard

    source_guard.check_targets(_TARGETS_MD5, __name__)
    if source_guard.resolve(*TARGET) is not source_guard.resolve(*UPSTREAM):
        raise RuntimeError(f"{'.'.join(TARGET)} is not {'.'.join(UPSTREAM)}, which {__name__} was written against")
    if os.environ.get("SGLANG_NEURON_METRICS_ON_LOOP", "0") == "1":
        return
    registry.register(".".join(TARGET), add_prometheus_middleware, replace)
