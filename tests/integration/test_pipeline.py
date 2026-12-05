import csv
import json
import threading
import urllib.error
import urllib.request
from dataclasses import asdict
from http.server import ThreadingHTTPServer

import pytest

from market_maker.dashboard.server import make_handler
from market_maker.engine import run_session
from market_maker.evaluation.reports import export_session, write_json
from market_maker.toxicity.model import LogisticModel


def test_same_seed_same_result(cfg, model):
    def run():
        r = run_session(cfg, model, cfg.scenarios["combined"], 7)
        return r.fills, r.decisions, r.agent.account.cash
    assert run() == run()


def test_exports_agree_with_each_other(cfg, model, tmp_path):
    r = run_session(cfg, model, cfg.scenarios["normal"], 7)
    payload = export_session(r, "t", tmp_path)
    trades = list(csv.DictReader((tmp_path / "trades.csv").open()))
    assert len(trades) == payload["summary"]["total_trades"] == len(r.fills)
    last = json.loads((tmp_path / "timeseries.json").read_text())[-1]
    assert last["net_pnl"] == pytest.approx(payload["summary"]["net_pnl"], abs=1e-3)


@pytest.fixture
def server(cfg, tmp_path):
    zero = LogisticModel((0,) * 7, (1,) * 7, (0,) * 7, -2.0)
    write_json(tmp_path / "toxicity_model.json", {"model": asdict(zero)})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cfg, tmp_path))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def call(url, data=None, headers=None):
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_server_run_upload_and_defences(server):
    json_type = {"Content-Type": "application/json"}
    assert call(server + "/")[0] == 200
    body = json.dumps({"steps": 50}).encode()
    status, out = call(server + "/api/run", body, json_type)
    assert status == 200 and json.loads(out)["summary"]["steps"] == 50
    assert call(server + "/files/custom/trades.csv")[0] == 200
    assert call(server + "/files/../pyproject.toml")[0] == 404
    assert call(server + "/api/run", body, {"Content-Type": "text/plain"})[0] == 400
    assert call(server + "/", headers={"Host": "evil.example"})[0] == 403
    bad = json.dumps({"source": "upload", "csv": "nope"}).encode()
    assert call(server + "/api/run", bad, json_type)[0] == 400
    assert call(server + "/api/run", b'{"steps": 10000000}', json_type)[0] == 400
