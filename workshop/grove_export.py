"""Bundle the local Grove flight experiment without permitting arbitrary inline scripts."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import re

_STATIC = Path(__file__).resolve().parents[1] / "static"


def _digest(text: str) -> str:
    encoded = base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii")
    return f"'sha256-{encoded}'"


def render_grove() -> str:
    """Use the hosted page as the source of script order. Pin the exact offline assets."""
    html = (_STATIC / "grove.html").read_text(encoding="utf-8")
    css = (_STATIC / "grove.css").read_text(encoding="utf-8")
    favicon = base64.b64encode((_STATIC / "grove.svg").read_bytes()).decode("ascii")
    html = html.replace('href="/static/grove.svg"', f'href="data:image/svg+xml;base64,{favicon}"')
    html = html.replace('<link rel="stylesheet" href="/static/grove.css">', f"<style>{css}</style>")
    hashes = []

    def embed(match: re.Match[str]) -> str:
        code = (_STATIC / match[1]).read_text(encoding="utf-8")
        if "</script" in code.lower():
            raise ValueError(f"Unexpected closing tag in {match[1]}")
        hashes.append(_digest(code))
        return f"<script>{code}</script>"

    html = re.sub(r'<script src="/static/(grove(?:-[a-z]+)?\.js)"></script>', embed, html)
    if not hashes or "/static/" in html or "</style" in css.lower() or "<style>" not in html:
        raise ValueError("Grove has unresolved or invalid assets")
    policy = (
        "default-src 'none'; base-uri 'none'; connect-src 'none'; form-action 'none'; "
        f"img-src data:; style-src {_digest(css)}; script-src {' '.join(hashes)}"
    )
    return html.replace("<head>", f'<head>\n  <meta http-equiv="Content-Security-Policy" content="{policy}">')


def export_grove(out_path: str | Path) -> dict[str, str | int]:
    """Write a self-contained local page that runs directly from disk."""
    dest = Path(out_path).resolve()
    if dest.suffix.lower() not in {".html", ".htm"} or dest.parent == _STATIC:
        raise ValueError("Choose an HTML file outside the hosted assets")
    data = render_grove().encode("utf-8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return {"out_path": str(dest), "bytes": len(data)}
