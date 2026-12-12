"""Building and starting the gateway, and the CLI commands around it."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from switchyard.catalog import load_catalog
from switchyard.cli import main
from switchyard.config import Settings
from switchyard.gateway.server import (
    MAX_SLOT_WAIT_S,
    UnsafeBind,
    build_gateway,
    check_bind,
    mock_catalog,
    mock_providers,
    real_providers,
)
from switchyard.providers.base import ChatMessage, CompletionRequest
from switchyard.store import RequestRow, Store

ROOT = Path(__file__).resolve().parents[1]


def test_local_bind_needs_no_key() -> None:
    for host in ("127.0.0.1", "localhost", "::1"):
        check_bind(host, Settings())


def test_open_bind_needs_a_key() -> None:
    with pytest.raises(UnsafeBind, match="GATEWAY_API_KEY"):
        check_bind("0.0.0.0", Settings())
    check_bind("0.0.0.0", Settings(gateway_api_key="k"))


async def test_mock_providers_answer_every_catalog_model() -> None:
    catalog = load_catalog(ROOT / "config/models.toml")
    providers = mock_providers(catalog)
    assert set(providers) == set(catalog.providers)
    for model in catalog.models.values():
        request = CompletionRequest(
            model=model.model_id, messages=(ChatMessage(role="user", content="hi"),)
        )
        completion = await providers[model.provider].complete(request)
        assert completion.text.startswith("mock answer")


async def test_real_providers_leave_out_providers_without_keys() -> None:
    catalog = load_catalog(ROOT / "config/models.toml")
    async with httpx.AsyncClient() as client:
        only_groq = real_providers(catalog, Settings(groq_api_key="test-key"), client)
    assert set(only_groq) == {"groq", "ollama"}  # ollama needs a URL, not a key


def test_build_gateway_loads_the_policy(tmp_path: Path) -> None:
    catalog = load_catalog(ROOT / "config/models.toml")
    gateway = build_gateway(
        catalog, Settings(), Store(tmp_path / "g.db"), tmp_path / "none.json", {}
    )
    assert gateway.policies.policy.tasks == {}


def test_serve_refuses_an_open_bind_without_a_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    code = main(
        [
            "--catalog",
            str(ROOT / "config/models.toml"),
            "--db",
            str(tmp_path / "g.db"),
            "serve",
            "--host",
            "0.0.0.0",
            "--mock",
            "--policy",
            str(tmp_path / "p.json"),
        ]
    )
    assert code == 2 and "GATEWAY_API_KEY" in capsys.readouterr().err


def test_serve_refuses_a_policy_naming_unknown_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    policy = json.loads((ROOT / "tests/golden/policy.json").read_text())
    (tmp_path / "p.json").write_text(json.dumps(policy))
    code = main(
        [
            "--catalog",
            str(ROOT / "config/models.toml"),
            "--db",
            str(tmp_path / "g.db"),
            "serve",
            "--mock",
            "--policy",
            str(tmp_path / "p.json"),
        ]
    )
    assert code == 2 and "not in the catalog" in capsys.readouterr().err


def test_requests_command_prints_the_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "g.db"
    assert main(["--db", str(db), "requests"]) == 0
    assert "no gateway requests" in capsys.readouterr().out
    store = Store(db)
    store.log_request(
        RequestRow(
            request_id="chatcmpl-1",
            task="intent",
            requested_model="task:intent",
            served_model="groq:openai/gpt-oss-20b",
            status_code=200,
            outcome="ok",
            policy_status="provisional",
            stream=False,
            tried_json=json.dumps(
                [
                    {"model": "groq:openai/gpt-oss-120b", "result": "failed"},
                    {"model": "groq:openai/gpt-oss-20b", "result": "ok"},
                ]
            ),
            input_tokens=5,
            output_tokens=2,
            usage_estimated=False,
            list_usd=None,
            billed_usd=0.0,
            latency_ms=812.4,
            upstream_ms=790.0,
            prompt_sha256="0" * 64,
        )
    )
    store.close()
    assert main(["--db", str(db), "requests", "--limit", "5"]) == 0
    out = capsys.readouterr().out
    assert "task:intent" in out and "groq:openai/gpt-oss-120b:failed > " in out
    assert "812" in out


def test_mock_catalog_lifts_limits_but_keeps_models() -> None:
    catalog = load_catalog(ROOT / "config/models.toml")
    relaxed = mock_catalog(catalog)
    assert relaxed.models == catalog.models
    for cfg in relaxed.providers.values():
        assert cfg.requests_per_day is None and cfg.requests_per_minute >= 1_000_000


def test_gateway_waits_at_most_a_few_seconds_for_a_slot(tmp_path: Path) -> None:
    catalog = load_catalog(ROOT / "config/models.toml")
    gateway = build_gateway(
        catalog, Settings(), Store(tmp_path / "g.db"), tmp_path / "none.json", {}
    )
    assert gateway.caller.max_slot_wait_s == MAX_SLOT_WAIT_S == 5.0
