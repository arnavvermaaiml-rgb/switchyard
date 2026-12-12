from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from switchyard.config import Settings, load_settings, parse_env_file


def test_defaults_are_safe() -> None:
    s = load_settings(env={}, env_file=None)
    assert s.allow_paid_calls is False
    assert s.spend_cap_usd == 0.0
    assert s.groq_api_key is None


def test_env_file_is_read(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text(
        '# comment\n\nALLOW_PAID_CALLS=true\nSPEND_CAP_USD="2.50"\nexport GROQ_API_KEY=abc\n'
    )
    s = load_settings(env={}, env_file=f)
    assert s.allow_paid_calls is True
    assert s.spend_cap_usd == 2.5
    assert s.groq_api_key is not None and s.groq_api_key.get_secret_value() == "abc"


def test_environment_overrides_env_file(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("ALLOW_PAID_CALLS=true\n")
    assert load_settings(env={"ALLOW_PAID_CALLS": "false"}, env_file=f).allow_paid_calls is False


def test_missing_env_file_is_fine(tmp_path: Path) -> None:
    assert load_settings(env={}, env_file=tmp_path / "absent").spend_cap_usd == 0.0


def test_reads_process_environment_when_env_not_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPEND_CAP_USD", "1.25")
    assert load_settings(env_file=None).spend_cap_usd == 1.25


def test_secrets_do_not_leak_into_repr() -> None:
    s = load_settings(env={"GEMINI_API_KEY": "super-secret"}, env_file=None)
    assert "super-secret" not in repr(s)
    assert "super-secret" not in str(s.model_dump())


def test_empty_key_means_no_key() -> None:
    assert load_settings(env={"GROQ_API_KEY": "  "}, env_file=None).groq_api_key is None


@pytest.mark.parametrize("value", ["maybe", "2", "enabled"])
def test_unclear_booleans_fail_loudly(value: str) -> None:
    with pytest.raises(ValidationError):
        load_settings(env={"ALLOW_PAID_CALLS": value}, env_file=None)


@pytest.mark.parametrize("value", ["-1", "abc"])
def test_bad_spend_cap_fails_loudly(value: str) -> None:
    with pytest.raises(ValidationError):
        load_settings(env={"SPEND_CAP_USD": value}, env_file=None)


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"spend_cap": 1})


def test_settings_are_immutable() -> None:
    s = Settings()
    with pytest.raises(ValidationError):
        s.spend_cap_usd = 5  # type: ignore[misc]


@pytest.mark.parametrize("line", ["NOVALUE", "=value"])
def test_bad_env_lines_name_the_line(line: str) -> None:
    with pytest.raises(ValueError, match="line 2"):
        parse_env_file(f"OK=1\n{line}\n")


@given(
    key=st.from_regex(r"[A-Z][A-Z0-9_]{0,20}", fullmatch=True),
    value=st.text(alphabet=st.characters(categories=["L", "N"]), max_size=30),
)
def test_env_file_round_trip(key: str, value: str) -> None:
    assert parse_env_file(f"{key}={value}\n") == {key: value}
    assert parse_env_file(f'{key}="{value}"\n') == {key: value}


def test_real_booleans_pass_through() -> None:
    assert Settings(allow_paid_calls=True).allow_paid_calls is True


def test_gateway_settings_parse_from_env() -> None:
    s = load_settings(
        {"GATEWAY_API_KEY": " ", "GATEWAY_REQUIRE_FINAL": "yes", "GATEWAY_MAX_TOKENS": "512"},
        env_file=None,
    )
    assert s.gateway_api_key is None
    assert s.gateway_require_final is True and s.gateway_max_tokens == 512
