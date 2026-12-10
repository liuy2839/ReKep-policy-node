"""HTTP 层：状态码与错误映射（不触发求解器）。"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from rekep_policy.config import load_config
from rekep_policy.server import make_server


def _server(monkeypatch):
    monkeypatch.delenv("REKEP_VLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    server = make_server(load_config(), host="127.0.0.1", port=0, log=lambda _m: None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _call(server, method: str, path: str, payload: dict | None = None):
    url = f"http://127.0.0.1:{server.server_address[1]}{path}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_http_status_codes(monkeypatch):
    server = _server(monkeypatch)
    try:
        assert _call(server, "GET", "/health")[0] == 200
        assert _call(server, "GET", "/v1/state")[0] == 200

        code, body = _call(server, "POST", "/v1/instruction", {})
        assert code == 400
        assert body["code"] == "BAD_REQUEST"

        code, body = _call(server, "POST", "/v1/plan", {})
        assert code == 422
        assert body["code"] == "PERCEPTION_UNAVAILABLE"

        assert _call(server, "GET", "/nope")[0] == 404
        code, body = _call(
            server, "POST", "/v1/act", {"state": [1, 2], "state_names": ["a"]}
        )
        assert code == 400
    finally:
        server.shutdown()
        server.server_close()
