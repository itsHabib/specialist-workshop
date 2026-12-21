"""Export the zero-server offline Proof & Evaporation Browser Studio as a single HTML file."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Mapping

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

_STANDALONE_CSP_META = (
    '<meta http-equiv="Content-Security-Policy" '
    'content="default-src \'none\'; script-src \'unsafe-inline\'; '
    'style-src \'unsafe-inline\'; img-src data:; connect-src \'none\'; '
    'base-uri \'none\'; form-action \'none\'" />'
)


def _safe_json_block(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return raw.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")


def _inline_favicon_data_uri() -> str:
    fav_path = STATIC_DIR / "favicon.svg"
    if not fav_path.is_file():
        return "data:image/svg+xml;base64,"
    encoded = base64.b64encode(fav_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def render_standalone_studio(bootstrap_payload: Mapping[str, Any] | None = None) -> str:
    """Inline studio.css, favicon, and studio.js into one offline zero-server HTML document."""
    html = (STATIC_DIR / "studio.html").read_text(encoding="utf-8")
    css = (STATIC_DIR / "studio.css").read_text(encoding="utf-8").replace("</style", r"<\/style")
    js = (STATIC_DIR / "studio.js").read_text(encoding="utf-8").replace("</script", "<\\/script")
    data = _safe_json_block(bootstrap_payload or {"mode": "standalone_offline"})

    inlined = html.replace(
        '<meta name="viewport" content="width=device-width,initial-scale=1" />',
        '<meta name="viewport" content="width=device-width,initial-scale=1" />\n    '
        + _STANDALONE_CSP_META,
    )
    inlined = inlined.replace(
        '<link rel="icon" href="/static/favicon.svg" type="image/svg+xml" />',
        f'<link rel="icon" href="{_inline_favicon_data_uri()}" type="image/svg+xml" />',
    )
    inlined = inlined.replace(
        '<link rel="stylesheet" href="/static/studio.css" />',
        f"<style>\n{css}\n</style>",
    )
    inlined = inlined.replace(
        '<a class="brand" href="/">specialist<span>.</span></a>',
        '<a class="brand" href="#top">specialist<span>.</span></a>',
    )
    inlined = re.sub(
        r'<nav class="topnav"[^>]*>.*?</nav>',
        '<span class="muted-small">OFFLINE STANDALONE BUNDLE</span>',
        inlined,
        flags=re.S,
    )
    inlined = inlined.replace(
        '<script id="studio-bootstrap-data" type="application/json">{"mode":"default"}</script>',
        f'<script id="studio-bootstrap-data" type="application/json">{data}</script>',
    )
    inlined = inlined.replace(
        '<script src="/static/studio.js"></script>',
        f"<script>\n{js}\n</script>",
    )
    return inlined


def _verify_offline_self_contained(rendered: str) -> bool:
    forbidden = ('href="/', 'src="/', "http://", "https://")
    return not any(token in rendered for token in forbidden)


def export_standalone_studio(
    out_path: Path | str,
    *,
    bootstrap_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a self-contained offline studio HTML file to disk and return its metadata."""
    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_standalone_studio(bootstrap_payload)
    dest.write_text(rendered, encoding="utf-8")
    return {
        "out_path": str(dest),
        "bytes": len(rendered.encode("utf-8")),
        "offline_ready": _verify_offline_self_contained(rendered),
    }
