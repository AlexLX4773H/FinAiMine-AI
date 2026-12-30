"""Read relevant excerpts from the authenticated Data workspace wiki."""

import json
import re
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel

from core.auth import (
    ROLES,
    SESSION_SCOPE_HEADER,
    UI_SESSION_COOKIE,
    WORKSPACE_SESSION_COOKIE,
    User,
    WorkspaceUnavailable,
    predictions_from_whoami,
    us_access_from_whoami,
    valid_session_cookie,
)

WIKI_SOURCE = "FinAiMine Wiki"
QUESTION_LIMIT = 1200
MAX_SOURCES = 4
MAX_LINEAGE_SOURCES = 6
EXCERPT_CHARS = 850
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_STOP_WORDS = frozenset(
    "a about an and are at be by can could did do does explain for from how i in is it me of on or "
    "please should tell that the there these this to use was were what when where which who why will with "
    "would you your wiki finaimine".split()
)
_LINEAGE_WORDS = frozenset(
    "build built come data derive feed generate get ingest job lineage load populate run source table upstream "
    "write written produce producer".split()
)
_LINEAGE_INTENT = re.compile(
    r"\b(?:sources?|jobs?|lineage|upstream|populat\w*|writ\w*|produc\w*|feed\w*|ingest\w*|comes?\s+from)\b",
    re.IGNORECASE,
)


class AccessDenied(Exception):
    """Data rejected the scoped session."""


class WikiSource(BaseModel):
    id: str
    kind: str
    title: str
    href: str


class WikiExcerpt(WikiSource):
    excerpt: str


def _get_json(base: str, path: str, scope: str, cookie: str | None) -> dict:
    if not cookie or not valid_session_cookie(cookie):
        raise AccessDenied(401)
    if not base:
        raise WorkspaceUnavailable("Workspace URL is missing")
    name = UI_SESSION_COOKIE if scope == "ui" else WORKSPACE_SESSION_COOKIE
    headers = {"Cookie": f"{name}={cookie}", SESSION_SCOPE_HEADER: scope}
    try:
        with httpx.stream(
            "GET", f"{base.rstrip('/')}{path}", headers=headers, timeout=4.0,
            follow_redirects=False, trust_env=False,
        ) as response:
            if response.status_code in (401, 403):
                raise AccessDenied(response.status_code)
            response.raise_for_status()
            buffer = bytearray()
            for chunk in response.iter_bytes(chunk_size=65536):
                if len(buffer) + len(chunk) > MAX_RESPONSE_BYTES:
                    raise WorkspaceUnavailable("Workspace response exceeded its size limit")
                buffer.extend(chunk)
        body = json.loads(buffer)
    except (httpx.HTTPError, ValueError):
        raise WorkspaceUnavailable("Workspace response unavailable") from None
    if not isinstance(body, dict):
        raise WorkspaceUnavailable("Workspace returned unexpected JSON")
    return body


def workspace_user(base: str, cookie: str | None) -> User:
    body = _get_json(base, "/api/whoami", "workspace", cookie)
    username, role = body.get("user"), body.get("role")
    if not isinstance(username, str) or not username or not isinstance(role, str) or role not in ROLES:
        raise WorkspaceUnavailable("Workspace returned an unexpected identity")
    return User(
        username=username, role=role, predictions=predictions_from_whoami(body, role),
        us_access=us_access_from_whoami(body),
    )


def _words(text: str) -> list[str]:
    return [
        token.removesuffix("s") if len(token) > 3 and not token.endswith(("ss", "is")) else token
        for token in re.findall(r"[^\W_]+", text.casefold())
        if len(token) > 1 and token not in _STOP_WORDS
    ]


def _terms(text: str) -> set[str]:
    return set(_words(text))


def _href(value: object) -> str:
    if isinstance(value, str) and value.startswith("/wiki") and len(value) <= 800:
        parsed = urlsplit(value)
        if parsed.path == "/wiki" or parsed.path.startswith("/wiki/"):
            return value
    return "/wiki"


def _text(entry: dict, field: str, limit: int) -> str:
    value = entry.get(field)
    return value[:limit].strip() if isinstance(value, str) else ""


def _links(entry: dict, label: str) -> list[dict]:
    links = entry.get("links")
    destinations = links.get(label) if isinstance(links, dict) else None
    return [item for item in destinations if isinstance(item, dict)] if isinstance(destinations, list) else []


def _lineage_excerpt(entry: dict) -> WikiExcerpt:
    lines = [_text(entry, "summary", 250), _text(entry, "details", 320)]
    kind = _text(entry, "kind", 40)
    labels = {
        "table": ("Primary producer", "Sources", "Upstream tables"),
        "job": ("External sources", "Writes tables"),
        "source": ("Ingestion jobs", "Downstream tables"),
    }
    for label in labels.get(kind, ()):
        titles = [_text(link, "title", 100) for link in _links(entry, label)[:6]]
        if any(titles):
            lines.append(f"{label}: {', '.join(filter(None, titles))}.")
    return WikiExcerpt(
        id=_text(entry, "id", 200), kind=kind, title=_text(entry, "title", 180),
        href=_href(entry.get("href")), excerpt="\n".join(filter(None, lines))[:EXCERPT_CHARS],
    )


def _lineage(entries: list[dict], query: str) -> list[WikiExcerpt]:
    """Follow primary producers and inputs from the active tables named by a lineage question."""
    if not _LINEAGE_INTENT.search(query):
        return []
    words = [word for word in _words(query) if word not in _LINEAGE_WORDS]
    if not words:
        return []
    terms = set(words)
    index = {entry["id"]: entry for entry in entries if isinstance(entry.get("id"), str)}
    ranked = []
    for entry in index.values():
        if entry.get("kind") != "table" or entry.get("layer") == "backup":
            continue
        title = _text(entry, "title", 180)
        if not title or title.startswith("backup."):
            continue
        title_words = _words(title)
        title_terms = set(title_words)
        if not title_terms & terms:
            continue
        exact = len(title_words) > 1 and " ".join(title_words) in " ".join(words)
        summary = _terms(_text(entry, "summary", 500))
        score = 20 * exact + 8 * (words[-1] in title_terms) + 4 * len(terms & title_terms) + len(terms & summary)
        ranked.append((score, exact, entry))
    if not ranked:
        return []
    ranked.sort(key=lambda item: item[0], reverse=True)
    _, exact, first = ranked[0]
    targets = [first]
    if not exact:
        # An unqualified name can refer to the same table at more than one medallion layer.
        family = first["title"].split(".", 1)[-1]
        targets.extend(table for _, _, table in ranked[1:] if table["title"].split(".", 1)[-1] == family)

    def related(tables: list[dict], label: str) -> list[dict]:
        found = []
        for table in tables:
            for link in _links(table, label):
                key = link.get("id")
                if isinstance(key, str) and key in index:
                    found.append(index[key])
        return found

    upstream = related(targets, "Upstream tables")
    tables = targets + upstream
    selected = targets + related(targets, "Primary producer") + related(tables, "Sources") + upstream
    selected += related(upstream, "Primary producer")
    unique = {entry["id"]: entry for entry in selected}
    return [_lineage_excerpt(entry) for entry in list(unique.values())[:MAX_LINEAGE_SOURCES]]


def _excerpts(entries: list, query: str) -> list[WikiExcerpt]:
    query = query[:QUESTION_LIMIT]
    entries = [entry for entry in entries if isinstance(entry, dict)]
    lineage = _lineage(entries, query)
    if lineage:
        return lineage
    query_terms = _terms(query)
    if not query_terms:
        return []
    candidates = []
    for entry in entries:
        entry_id = _text(entry, "id", 200)
        kind = _text(entry, "kind", 40)
        title = _text(entry, "title", 180)
        if not entry_id or not title:
            continue
        summary = _text(entry, "summary", 500)
        body = _text(entry, "text", 32768)
        # Overlapping windows preserve a matching passage buried in a long runbook.
        passages = [body[start:start + EXCERPT_CHARS] for start in range(0, len(body), EXCERPT_CHARS - 120)]
        best_hits, best_passage = max(
            ((len(_terms(passage) & query_terms), passage) for passage in passages),
            key=lambda item: item[0], default=(0, ""),
        )
        score = 5 * len(_terms(title) & query_terms) + 2 * len(_terms(summary) & query_terms) + best_hits
        if score:
            candidates.append((score, WikiExcerpt(
                id=entry_id, kind=kind, title=title, href=_href(entry.get("href")),
                excerpt="\n\n".join(part for part in (summary, best_passage) if part),
            )))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [entry for _, entry in candidates[:MAX_SOURCES]]


def search_wiki(base: str, scope: str, cookie: str | None, query: str) -> list[WikiExcerpt]:
    body = _get_json(base, "/api/wiki", scope, cookie)
    entries = body.get("entries")
    if not isinstance(entries, list):
        raise WorkspaceUnavailable("Workspace returned an unexpected wiki index")
    return _excerpts(entries, query)
