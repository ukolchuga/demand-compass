"""Tests for the Codex client (OpenAI ChatGPT-OAuth decompose backend).

The ``codex exec`` subprocess is always mocked — no real CLI is invoked. We patch
``asyncio.create_subprocess_exec`` with a fake process that writes the configured
``--output-last-message`` file and returns a chosen exit code, so the client's
argument assembly, output parsing, and error mapping are covered hermetically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from demand_compass.clients.codex import CodexClient, _loads_json_object
from demand_compass.exceptions import CodexError


class _FakeProc:
    """A fake asyncio subprocess that emulates one ``codex exec`` run."""

    def __init__(
        self,
        *,
        out_path: Path,
        out_payload: str | None,
        returncode: int = 0,
        stdout: bytes = b"",
        stderr: bytes = b"",
    ) -> None:
        self._out_path = out_path
        self._out_payload = out_payload
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self.killed = False
        self.stdin_received: bytes | None = None

    async def communicate(self, stdin: bytes | None = None) -> tuple[bytes, bytes]:
        self.stdin_received = stdin
        if self._out_payload is not None:
            self._out_path.write_text(self._out_payload, encoding="utf-8")
        return self._stdout, self._stderr

    def kill(self) -> None:  # pragma: no cover - only hit on the timeout path
        self.killed = True


def _patch_exec(monkeypatch: pytest.MonkeyPatch, **proc_kwargs: Any) -> dict[str, Any]:
    """Patch ``asyncio.create_subprocess_exec`` to capture args and return a fake proc.

    ``proc_kwargs`` (minus ``out_payload``/``returncode``/``stdout``/``stderr``) are
    irrelevant; the fake reads the ``--output-last-message`` path out of the captured
    argv so the written file lands where the client expects it.
    """
    captured: dict[str, Any] = {}

    async def _fake_create(*args: Any, **kwargs: Any) -> _FakeProc:
        captured["argv"] = list(args)
        captured["kwargs"] = kwargs
        argv = list(args)
        out_path = Path(argv[argv.index("--output-last-message") + 1])
        # The schema file exists now (written before exec); the temp dir is removed
        # once complete_structured returns, so capture its content here.
        schema_path = Path(argv[argv.index("--output-schema") + 1])
        captured["schema_content"] = schema_path.read_text(encoding="utf-8")
        return _FakeProc(out_path=out_path, **proc_kwargs)

    import asyncio

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_create)
    return captured


async def test_complete_structured_returns_parsed_json(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _patch_exec(monkeypatch, out_payload='{"primitives": [{"id": "x"}]}')
    client = CodexClient(codex_bin="codex", model="gpt-5.5", timeout=30.0)

    result = await client.complete_structured(
        "do the thing", schema={"type": "object"}, model=None
    )

    assert result == {"primitives": [{"id": "x"}]}
    argv = captured["argv"]
    # Locked, side-effect-free flags + stdin prompt.
    assert argv[0] == "codex"
    assert argv[1] == "exec"
    assert "--skip-git-repo-check" in argv
    assert "--ephemeral" in argv
    sandbox_idx = argv.index("--sandbox")
    assert argv[sandbox_idx : sandbox_idx + 2] == ["--sandbox", "read-only"]
    assert "--output-schema" in argv and "--output-last-message" in argv
    assert argv[-1] == "-"  # prompt read from stdin
    # model override falls back to the instance model.
    assert argv[argv.index("-m") + 1] == "gpt-5.5"
    # the schema we passed was written to the schema file (captured during exec).
    assert "object" in captured["schema_content"]


async def test_per_call_model_overrides_instance_model(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _patch_exec(monkeypatch, out_payload='{"ok": true}')
    client = CodexClient(model="gpt-5.5")
    await client.complete_structured("p", schema={}, model="o3")
    argv = captured["argv"]
    assert argv[argv.index("-m") + 1] == "o3"


async def test_no_model_flag_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _patch_exec(monkeypatch, out_payload='{"ok": true}')
    client = CodexClient(model=None)
    await client.complete_structured("p", schema={}, model=None)
    assert "-m" not in captured["argv"]


async def test_nonzero_exit_raises_codex_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_exec(monkeypatch, out_payload=None, returncode=1, stderr=b"not logged in")
    client = CodexClient()
    with pytest.raises(CodexError, match="exited 1"):
        await client.complete_structured("p", schema={}, model=None)


async def test_missing_output_file_raises_codex_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # exit 0 but no output-last-message file written.
    _patch_exec(monkeypatch, out_payload=None, returncode=0, stdout=b"hmm")
    client = CodexClient()
    with pytest.raises(CodexError, match="no output-last-message"):
        await client.complete_structured("p", schema={}, model=None)


async def test_invalid_json_output_raises_codex_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_exec(monkeypatch, out_payload="this is not json")
    client = CodexClient()
    with pytest.raises(CodexError, match="not valid JSON"):
        await client.complete_structured("p", schema={}, model=None)


async def test_missing_cli_raises_helpful_codex_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    async def _raise(*_args: Any, **_kwargs: Any) -> None:
        raise FileNotFoundError("codex")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _raise)
    client = CodexClient(codex_bin="codex")
    with pytest.raises(CodexError, match="not found"):
        await client.complete_structured("p", schema={}, model=None)


def test_loads_json_object_tolerates_prose_wrapper() -> None:
    assert _loads_json_object('Here you go:\n{"a": 1}\nThanks!') == {"a": 1}


def test_loads_json_object_rejects_non_object() -> None:
    with pytest.raises(CodexError):
        _loads_json_object("[1, 2, 3]")
    with pytest.raises(CodexError):
        _loads_json_object("no json here")
