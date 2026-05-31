"""OpenAI access for the decompose stage via the Codex CLI's ChatGPT OAuth session.

When ``decompose_provider == "openai_oauth"``, Demand Compass authenticates to
OpenAI using the user's ChatGPT subscription OAuth credentials that the Codex CLI
already manages (``auth_mode == "chatgpt"`` in ``~/.codex/auth.json``) — no API key.

Rather than reverse-engineer the ChatGPT backend endpoint and the OAuth access/
refresh-token rotation, we delegate to ``codex exec``, which owns all of that and
can constrain the model's *final message* to a JSON Schema via ``--output-schema``.
The call is run in an isolated temp dir with a read-only sandbox and no rules/repo
context so it has no agentic side effects — it just returns structured JSON.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from ..exceptions import CodexError


class CodexClient:
    """Runs ``codex exec`` to obtain schema-constrained JSON via ChatGPT OAuth."""

    def __init__(
        self,
        *,
        codex_bin: str = "codex",
        model: str | None = None,
        timeout: float = 180.0,
    ) -> None:
        """Configure the client.

        Args:
            codex_bin: Path/name of the Codex CLI binary (must be logged in).
            model: Optional model override (``-m``); ``None`` uses Codex's configured
                default (e.g. ``gpt-5.5``).
            timeout: Hard wall-clock limit for a single ``codex exec`` call, seconds.
        """
        self._bin = codex_bin
        self._model = model
        self._timeout = timeout

    async def complete_structured(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        model: str | None = None,
    ) -> dict[str, Any]:
        """Run ``codex exec`` constrained to ``schema`` and return the parsed JSON.

        The prompt is fed on stdin; the model's final message (constrained by
        ``schema``) is written to a temp file and parsed. Uses the local Codex OAuth
        session — no API key is read or sent by this process.

        Args:
            prompt: The full instruction text for the model.
            schema: A JSON Schema the final message must conform to.
            model: Optional per-call model override (falls back to the instance model).

        Returns:
            The parsed JSON object emitted by the model.

        Raises:
            CodexError: If the CLI is missing, times out, exits non-zero, produces no
                output file, or returns output that is not a JSON object.
        """
        chosen_model = model or self._model
        with tempfile.TemporaryDirectory(prefix="compass-codex-") as tmp:
            tmpdir = Path(tmp)
            schema_path = tmpdir / "schema.json"
            out_path = tmpdir / "out.json"
            schema_path.write_text(json.dumps(schema), encoding="utf-8")

            args = [
                self._bin,
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--ignore-rules",
                "--sandbox",
                "read-only",
                "--color",
                "never",
                "--cd",
                str(tmpdir),
                "--output-schema",
                str(schema_path),
                "--output-last-message",
                str(out_path),
            ]
            if chosen_model:
                args += ["-m", chosen_model]
            args.append("-")  # read the prompt from stdin

            try:
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except FileNotFoundError as exc:
                raise CodexError(
                    f"Codex CLI not found at {self._bin!r}. Install it and run "
                    f"`codex login`, set CODEX_BIN, or switch DECOMPOSE_PROVIDER=anthropic."
                ) from exc

            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(prompt.encode("utf-8")), timeout=self._timeout
                )
            except TimeoutError as exc:
                proc.kill()
                raise CodexError(f"codex exec timed out after {self._timeout}s") from exc

            if proc.returncode != 0:
                tail = (stderr or b"").decode("utf-8", "replace").strip()[-800:]
                raise CodexError(f"codex exec exited {proc.returncode}: {tail or '(no stderr)'}")

            if not out_path.exists():
                tail = (stdout or b"").decode("utf-8", "replace").strip()[-800:]
                raise CodexError(
                    f"codex exec wrote no output-last-message file; stdout tail: {tail}"
                )

            return _loads_json_object(out_path.read_text(encoding="utf-8"))


def _loads_json_object(text: str) -> dict[str, Any]:
    """Parse ``text`` as a JSON object, tolerating a surrounding prose wrapper.

    Args:
        text: The raw final-message text from Codex.

    Returns:
        The parsed JSON object.

    Raises:
        CodexError: If no JSON object can be parsed from ``text``.
    """
    stripped = text.strip()
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start == -1 or end <= start:
            raise CodexError(f"codex output was not valid JSON: {stripped[:300]!r}") from None
        try:
            data = json.loads(stripped[start : end + 1])
        except json.JSONDecodeError as exc:
            raise CodexError(f"codex output was not valid JSON: {stripped[:300]!r}") from exc
    if not isinstance(data, dict):
        raise CodexError(f"codex output JSON was {type(data).__name__}, expected an object")
    return data
