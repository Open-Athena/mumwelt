"""Local store of the published weekly summaries from mws.oa.dev (public, no auth).

The weekly summaries are the overview/orientation layer — a distilled, human-written
narrative of each week plus a dense set of outbound links (PRs, issues, runs, people)
that complement chunk-level search. mws.oa.dev has no machine index, but its landing
page lists every ``summaries/summary-<period>.html``, so discovery = fetch ``/``, parse
the links, download new/changed pages.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request

from . import config

_LINK_RE = re.compile(r'href="(summaries/summary-(\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2})\.html)"')


def _fetch(path: str, etag: str | None = None) -> tuple[bytes | None, str]:
    headers = {"User-Agent": "mumwelt"}
    if etag:
        headers["If-None-Match"] = etag
    req = urllib.request.Request(config.MWS_URL + path, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60, context=config.ssl_context()) as r:
            return r.read(), (r.headers.get("ETag") or etag or "")
    except urllib.error.HTTPError as e:
        if e.code == 304:
            return None, etag or ""
        raise


def list_periods() -> list[str]:
    """Local summary periods (newest first), e.g. ``2026-06-01_2026-06-07``."""
    if not config.SUMMARIES.exists():
        return []
    return sorted((p.stem.replace("summary-", "")
                   for p in config.SUMMARIES.glob("summary-*.html")), reverse=True)


def path_for(period: str):
    return config.SUMMARIES / f"summary-{period}.html"


def _etags_path():
    return config.SUMMARIES / "etags.json"


def _load_etags() -> dict[str, str]:
    p = _etags_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def refresh(force: bool = False, progress: bool = True) -> dict:
    """Download new/changed summary pages from mws.oa.dev. Returns counts."""
    config.SUMMARIES.mkdir(parents=True, exist_ok=True)
    index_bytes, _ = _fetch("/")
    index = (index_bytes or b"").decode("utf-8", "replace")
    config.SUMMARIES_INDEX.write_text(index, encoding="utf-8")
    pages = {m.group(2): m.group(1) for m in _LINK_RE.finditer(index)}
    etags = {} if force else _load_etags()
    new = changed = 0
    for period, rel in sorted(pages.items()):
        dest = path_for(period)
        use_etag = None if (force or not dest.exists()) else etags.get(period)
        try:
            body, etag = _fetch("/" + rel, etag=use_etag)
        except urllib.error.HTTPError as e:
            print(f"  ({period}: HTTP {e.code})", file=sys.stderr)
            continue
        if etag:
            etags[period] = etag
        if body is None:
            continue
        if not dest.exists():
            new += 1
        elif force or dest.read_bytes() != body:
            changed += 1
        elif not force:
            continue
        dest.write_bytes(body)
    _etags_path().write_text(json.dumps(etags, indent=2), encoding="utf-8")
    if progress:
        print(f"  summaries: {len(pages)} published, +{new} new, ~{changed} changed",
              file=sys.stderr)
    return {"published": len(pages), "new": new, "changed": changed}


def read_text(period: str) -> str | None:
    """Return a summary as plain text (HTML stripped), or None if absent."""
    p = path_for(period)
    if not p.exists():
        return None
    html = p.read_text(encoding="utf-8", errors="replace")
    html = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"&[a-z]+;", " ", text)
    return re.sub(r"[ \t]*\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def links(period: str) -> list[str]:
    """Outbound links from a summary (the connective tissue to chase)."""
    p = path_for(period)
    if not p.exists():
        return []
    html = p.read_text(encoding="utf-8", errors="replace")
    seen, out = set(), []
    for m in re.finditer(r'href="(https?://[^"]+)"', html):
        u = m.group(1)
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out
