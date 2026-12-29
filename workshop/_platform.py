"""Portable terminal output, copyable Workshop commands and local receipts."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
import time
from typing import Any

_ASCII = str.maketrans({"→": "->", "≥": ">=", "≤": "<=", "±": "+/-", "✓": "OK", "×": "x"})


class _SafeStream:
    """Proxy writes without changing a caller's stream encoding or closing its buffer."""

    def __init__(self, stream, ascii_only: bool):
        self.stream = stream
        self.ascii_only = ascii_only

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text: str) -> int:
        if self.ascii_only:
            text = text.translate(_ASCII).encode("ascii", "replace").decode("ascii")
        try:
            return self.stream.write(text)
        except UnicodeEncodeError:
            return self.stream.write(text.translate(_ASCII).encode("ascii", "replace").decode("ascii"))


@contextmanager
def safe_stdio(ascii_only: bool = False):
    """Use replacement on narrow consoles, including streams without reconfigure()."""
    with ExitStack() as stack:
        for stream, redirect in ((sys.stdout, redirect_stdout), (sys.stderr, redirect_stderr)):
            if not ascii_only and getattr(stream, "encoding", None) == "utf-8":
                continue
            if not ascii_only and hasattr(stream, "reconfigure") and getattr(stream, "errors", None):
                previous = stream.errors
                reconfigured = False
                try:
                    stream.reconfigure(errors="replace")
                    reconfigured = True
                except (OSError, TypeError, ValueError):
                    reconfigured = False
                if reconfigured:
                    stack.callback(stream.reconfigure, errors=previous)
                    continue
            stack.enter_context(redirect(_SafeStream(stream, ascii_only)))
        yield


def command(*args: str, shell: str | None = None) -> str:
    """Render one invocation. Never evaluate shell syntax from a path or column."""
    shell = shell or ("powershell" if sys.platform == "win32" else "posix")
    if shell not in ("posix", "powershell"):
        raise ValueError("shell must be posix or powershell")
    if any(re.search(r"[\x00-\x1f\x7f]", arg) for arg in args):
        raise ValueError("Command arguments cannot contain control characters")
    # These hints consist of subcommands, value-taking options and optional
    # positional records after --. Bind dash-prefixed values to their option.
    parts = []
    tokens = iter(args)
    for arg in tokens:
        if arg == "--":
            parts.extend((arg, *tokens))
            break
        if arg.startswith("--"):
            value = next(tokens, None)
            if value is None:
                raise ValueError(f"Missing value for {arg}")
            parts.extend([arg + "=" + value] if value.startswith("-") else [arg, value])
        else:
            parts.append(arg)
    if shell == "posix":
        return shlex.join(["python3", "-B", "-S", "-m", "workshop", *parts])

    def quote(arg: str) -> str:
        if re.fullmatch(r"[A-Za-z0-9_.-]+", arg):
            return arg
        escaped = "".join(("`" if c in '`$"“”„‟' else "") + c for c in arg)
        return '"' + escaped + '"'

    return " ".join(["python", "-B", "-S", "-m", "workshop", *map(quote, parts)])


def require_distinct_output(output: str | Path | None, *inputs: str | Path | None) -> None:
    """Reject overwriting observation files or a ledger with their own report."""
    if not output:
        return
    dest = Path(output).resolve()
    for item in inputs:
        if not item:
            continue
        source = Path(item).resolve()
        if dest == source or (dest.exists() and source.exists() and dest.samefile(source)):
            raise ValueError(f"Output and input must be different files: {item}")


@contextmanager
def atomic_writer(path: Path):
    """Write beside the destination and close the handle before replacing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=".write-", encoding="utf-8", newline="\n", delete=False,
    )
    try:
        with temp as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(4):
            try:
                os.replace(temp.name, path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in {32, 33} or attempt == 3:
                    raise
                time.sleep(0.025 * 2 ** attempt)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def atomic_json(path: str | Path, value: Any) -> None:
    with atomic_writer(Path(path)) as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
