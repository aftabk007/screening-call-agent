import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screening.config import load_clients, load_personas  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any real HTTP call fails the test. Tests pass a MockTransport when they need the model."""
    real_init = httpx.Client.__init__
    real_ainit = httpx.AsyncClient.__init__

    def guarded(self, *a, **kw):
        if kw.get("transport") is None:
            kw["transport"] = httpx.MockTransport(lambda r: (_ for _ in ()).throw(RuntimeError("network call in test")))
        real_init(self, *a, **kw)

    def aguarded(self, *a, **kw):
        if kw.get("transport") is None:
            kw["transport"] = httpx.MockTransport(lambda r: (_ for _ in ()).throw(RuntimeError("network call in test")))
        real_ainit(self, *a, **kw)

    monkeypatch.setattr(httpx.Client, "__init__", guarded)
    monkeypatch.setattr(httpx.AsyncClient, "__init__", aguarded)


@pytest.fixture(scope="session")
def clients():
    return load_clients()


@pytest.fixture(scope="session")
def personas():
    return load_personas()


def sse_body(texts, usage=None) -> bytes:
    lines = []
    for i, t in enumerate(texts):
        chunk = {"candidates": [{"content": {"role": "model", "parts": [{"text": t}]}}]}
        if usage and i == len(texts) - 1:
            chunk["usageMetadata"] = usage
        lines.append("data: " + json.dumps(chunk) + "\r\n\r\n")
    return "".join(lines).encode()


def turns(*pairs):
    """turns(("agent", "text", "topic"), ("candidate", "text"), ...)"""
    out = []
    for p in pairs:
        if p[0] == "agent":
            out.append({"speaker": "agent", "text": p[1], "raw_say": p[1], "topic": p[2] if len(p) > 2 else None})
        else:
            out.append({"speaker": "candidate", "text": p[1]})
    return out
