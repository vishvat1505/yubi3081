"""Local dashboard server (standard library only). Reads engine output files."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..config import STRATEGIES, Config
from ..engine import run_session
from ..evaluation.reports import export_session
from ..market.paths import parse_csv
from ..toxicity.model import LogisticModel

PAGE = Path(__file__).with_name("index.html")
MAX_BODY = 5_000_000
MAX_STEPS = 20_000
LOCAL_NAMES = ("localhost", "127.0.0.1", "[::1]")


def run_request(cfg: Config, output: Path, body: dict[str, Any]) -> dict[str, Any]:
    """Run one user-requested session and return the payload the engine exported."""
    saved = json.loads((output / "toxicity_model.json").read_text())["model"]
    model = LogisticModel(**saved)
    cfg = cfg.with_strategy(str(body.get("strategy", cfg.strategy.name)))
    seed = int(body.get("seed", cfg.simulation.random_seed))
    steps = int(body.get("steps", cfg.simulation.duration))
    if not 0 <= seed < 2**32 or not 10 <= steps <= MAX_STEPS:
        raise ValueError(f"seed must be 32-bit and steps within 10..{MAX_STEPS}")
    cfg = replace(cfg, simulation=replace(cfg.simulation, duration=steps))
    source = body.get("source", "generated")
    scenario = str(body.get("scenario", "normal"))
    if scenario not in cfg.scenarios:
        raise ValueError("unknown scenario")
    path = None
    if source == "upload":
        path = parse_csv(str(body.get("csv", "")), cfg.simulation.tick_size)
        if len(path) > MAX_STEPS:
            raise ValueError(f"uploads are limited to {MAX_STEPS} rows")
        label = f"uploaded CSV ({len(path)} rows), {scenario} participants"
    elif source == "generated":
        label = f"generated: {scenario}, seed {seed}"
    else:
        raise ValueError("source must be 'generated' or 'upload'")
    result = run_session(cfg, model, cfg.scenarios[scenario], seed, path)
    return export_session(result, label, output / "custom")


def make_handler(cfg: Config, output: Path) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not self._host_ok():
                return
            path = self.path.split("?")[0]
            if path == "/":
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/dashboard":
                self._file(output / "dashboard.json")
            elif path == "/api/scenarios":
                self._json({"scenarios": list(cfg.scenarios), "strategies": list(STRATEGIES)})
            elif path.startswith("/files/"):
                # Only files that actually exist in the output tree can be named.
                allowed = {p.relative_to(output).as_posix(): p
                           for p in output.rglob("*") if p.suffix in (".csv", ".json")}
                target = allowed.get(path.removeprefix("/files/"))
                if target:
                    self._file(target)
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._host_ok():
                return
            # A custom content type forces a CORS preflight, blocking cross-site posts.
            if self.path != "/api/run" or self.headers.get("Content-Type") != "application/json":
                self._json({"error": "unsupported request"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("request body is empty or larger than 5 MB")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                if not lock.acquire(blocking=False):
                    self._json({"error": "a run is already in progress"}, HTTPStatus.CONFLICT)
                    return
                try:
                    self._json(run_request(cfg, output, body))
                finally:
                    lock.release()
            except (ValueError, TypeError, KeyError, OSError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

        def _host_ok(self) -> bool:
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host not in LOCAL_NAMES:  # blocks DNS-rebinding
                self._json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def _file(self, path: Path) -> None:
            if not path.exists():
                self._json({"error": "run the simulation first"}, HTTPStatus.NOT_FOUND)
                return
            kind = "text/csv" if path.suffix == ".csv" else "application/json"
            self._send(path.read_bytes(), kind)

        def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            self._send(json.dumps(payload).encode(), "application/json", status)

        def _send(self, data: bytes, kind: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    return Handler


def serve(cfg: Config, output: Path, host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(cfg, output))
    print(f"\nDashboard: http://localhost:{port}   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
