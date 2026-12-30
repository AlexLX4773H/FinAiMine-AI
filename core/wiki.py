"""Read relevant excerpts from the authenticated Data workspace wiki."""

import json
import re
from typing import Literal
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
    account_id_from_whoami,
    predictions_from_whoami,
    us_access_from_whoami,
    valid_session_cookie,
)
from core.markets import IN, US, MarketId

EntryMarket = Literal["in", "us", "both"]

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
_US_QUESTION_CAPS = re.compile(r"\b(?:US|SEC)\b")
_US_QUESTION_WORDS = re.compile(
    r"(?<![a-z0-9_])u\.s\.(?![a-z0-9_])|\busa\b|\bamerican\b|\bs&p(?:500)?\b|\bnew\s+york\b|\bus_[a-z0-9_]+",
    re.IGNORECASE,
)
_IN_QUESTION = re.compile(
    r"\b(?:india|indian|nse|bse|nifty(?:50)?|amfi|bhavcopy|rupees?|mutual\s+funds?)\b"
    r"|(?<![a-z0-9_])(?:bronze|silver|gold)\.[a-z0-9_]+",
    re.IGNORECASE,
)
_COUNTRY_LABELS: dict[EntryMarket, str] = {"in": "India", "us": "US", "both": "both"}


class AccessDenied(Exception):
    """Data rejected the scoped session."""


class WikiSource(BaseModel):
    id: str
    kind: str
    title: str
    href: str


class WikiExcerpt(WikiSource):
    excerpt: str
    market: EntryMarket = "in"


def question_markets(text: str) -> frozenset[MarketId]:
    """Return the markets named by ``text`` (``IN``, ``US``, both, or empty when unclear)."""
    found: set[MarketId] = set()
    if _US_QUESTION_CAPS.search(text) or _US_QUESTION_WORDS.search(text):
        found.add(US.id)
    if _IN_QUESTION.search(text):
        found.add(IN.id)
    return frozenset(found)


def _entry_market(entry: dict) -> EntryMarket:
    """The country of an entry, or of a link to one. An unmarked one is Indian unless its name begins with ``us_``."""
    raw = entry.get("market")
    if raw in ("in", "us", "both"):
        return raw
    names = (str(entry.get("id") or "").rpartition(":")[2], str(entry.get("title") or ""))
    return "us" if any(name.casefold().startswith("us_") for name in names) else "in"


def _without_us(entry: dict, market_by_id: dict[str, EntryMarket], shared_titles: set[str]) -> dict:
    """The entry without the names of US entries: its links, and the same names and tables in its text.

    A title in ``shared_titles`` also belongs to an entry the account may see, so it stays in the text.
    """
    links = entry.get("links") if isinstance(entry.get("links"), dict) else {}
    kept: dict[str, list[dict]] = {}
    dropped: set[str] = set()
    for label in links:
        kept[label] = []
        for link in _links(entry, label):
            if market_by_id.get(str(link.get("id")), _entry_market(link)) == "us":
                dropped.add(_text(link, "title", 180))
            else:
                kept[label].append(link)
    names = [re.escape(title) for title in sorted(dropped - shared_titles - {""}, key=len, reverse=True)]
    hidden = re.compile("|".join([*names, r"\bus_(?:bronze|silver|gold)\b[\w./]*"]), re.IGNORECASE)
    clean = {
        field: hidden.sub("", entry[field]) for field in ("summary", "details", "text") if isinstance(entry.get(field), str)
    }
    return entry | clean | ({"links": kept} if links else {})


def _same_side(origin: EntryMarket, dest: EntryMarket) -> bool:
    return origin == dest or (origin != "both" and dest == "both")


def _table_family(title: str) -> str:
    return title.split(".", 1)[-1].casefold().removeprefix("us_")


def needs_country_label(excerpts: list[WikiExcerpt]) -> bool:
    """True when excerpts include a US entry (alone or mixed with other entries)."""
    return any(excerpt.market == "us" for excerpt in excerpts)


def excerpt_payload(excerpt: WikiExcerpt, *, label_country: bool) -> dict[str, str]:
    """Serialize one excerpt for the model, omitting ``market`` and adding ``country`` only when needed."""
    data = excerpt.model_dump(exclude={"market"})
    if label_country:
        data["country"] = _COUNTRY_LABELS[excerpt.market]
    return data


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
        us_access=us_access_from_whoami(body), account_id=account_id_from_whoami(body),
    )


def _words(text: str) -> list[str]:
    return [
        token.removesuffix("s") if len(token) > 3 and not token.endswith(("ss", "is")) else token
        for token in re.findall(r"[^\W_]+", text.casefold())
        if len(token) > 1 and token not in _STOP_WORDS
    ]


def _query_words(query: str) -> list[str]:
    """The words to look for. "Tell us about ..." is no question about the US."""
    words = _words(query)
    return words if US.id in question_markets(query) else [word for word in words if word != "us"]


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


def _lineage_excerpt(entry: dict, market_by_id: dict[str, EntryMarket] | None = None) -> WikiExcerpt:
    lines = [_text(entry, "summary", 250), _text(entry, "details", 320)]
    kind = _text(entry, "kind", 40)
    origin = _entry_market(entry)
    labels = {
        "table": ("Primary producer", "Sources", "Upstream tables"),
        "job": ("External sources", "Writes tables"),
        "source": ("Ingestion jobs", "Downstream tables"),
    }
    for label in labels.get(kind, ()):
        titles = [
            _text(link, "title", 100)
            for link in _links(entry, label)
            if market_by_id is None
            or not isinstance(link.get("id"), str)
            or link["id"] not in market_by_id
            or _same_side(origin, market_by_id[link["id"]])
        ][:6]
        if any(titles):
            lines.append(f"{label}: {', '.join(filter(None, titles))}.")
    return WikiExcerpt(
        id=_text(entry, "id", 200), kind=kind, title=_text(entry, "title", 180),
        href=_href(entry.get("href")), excerpt="\n".join(filter(None, lines))[:EXCERPT_CHARS],
        market=origin,
    )


def _lineage(
    entries: list[dict],
    query: str,
    *,
    market_by_id: dict[str, EntryMarket] | None = None,
) -> list[WikiExcerpt]:
    """Follow primary producers and inputs from the active tables named by a lineage question."""
    if not _LINEAGE_INTENT.search(query):
        return []
    words = [word for word in _query_words(query) if word not in _LINEAGE_WORDS]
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
        overlap = title_terms & terms
        if not overlap:
            continue
        if _entry_market(entry) == "us" and overlap == {"us"}:
            continue
        exact = len(title_words) > 1 and " ".join(title_words) in " ".join(words)
        summary = _terms(_text(entry, "summary", 500))
        score = 20 * exact + 8 * (words[-1] in title_terms) + 4 * len(overlap) + len(terms & summary)
        ranked.append((score, exact, entry))
    if not ranked:
        return []
    ranked.sort(key=lambda item: item[0], reverse=True)
    _, exact, first = ranked[0]
    targets = [first]
    if not exact:
        # An unqualified name can refer to the same table at more than one medallion layer or country.
        family = _table_family(first["title"])
        targets.extend(table for _, _, table in ranked[1:] if _table_family(table["title"]) == family)

    def related(tables: list[dict], label: str) -> list[dict]:
        found = []
        for table in tables:
            origin = _entry_market(table)
            for link in _links(table, label):
                key = link.get("id")
                if isinstance(key, str) and key in index and _same_side(origin, _entry_market(index[key])):
                    found.append(index[key])
        return found

    upstream = related(targets, "Upstream tables")
    tables = targets + upstream
    selected = targets + related(targets, "Primary producer") + related(tables, "Sources") + upstream
    selected += related(upstream, "Primary producer")
    unique = {entry["id"]: entry for entry in selected}
    return [_lineage_excerpt(entry, market_by_id) for entry in list(unique.values())[:MAX_LINEAGE_SOURCES]]


def _keyword_candidates(entries: list[dict], query_terms: set[str]) -> list[tuple[int, WikiExcerpt]]:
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
                market=_entry_market(entry),
            )))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def _fair_share(first: list[WikiExcerpt], second: list[WikiExcerpt], limit: int) -> list[WikiExcerpt]:
    """Interleave two countries' results without duplicates so neither is dropped by ``limit``."""
    out: list[WikiExcerpt] = []
    seen: set[str] = set()
    iters = [iter(first), iter(second)]
    while len(out) < limit and iters:
        next_iters = []
        for it in iters:
            for item in it:
                if item.id not in seen:
                    seen.add(item.id)
                    out.append(item)
                    next_iters.append(it)
                    break
            if len(out) >= limit:
                break
        iters = next_iters
    return out


def _search_pool(pool: list[dict], query: str, market_by_id: dict[str, EntryMarket]) -> list[WikiExcerpt]:
    markets = {_entry_market(entry) for entry in pool}
    if not ({"in", "us"} <= markets):
        lineage = _lineage(pool, query, market_by_id=market_by_id)
        if lineage:
            return lineage
        query_terms = set(_query_words(query))
        if not query_terms:
            return []
        return [entry for _, entry in _keyword_candidates(pool, query_terms)[:MAX_SOURCES]]

    in_pool = [entry for entry in pool if _entry_market(entry) != "us"]
    us_pool = [entry for entry in pool if _entry_market(entry) != "in"]
    in_lineage = _lineage(in_pool, query, market_by_id=market_by_id)
    us_lineage = _lineage(us_pool, query, market_by_id=market_by_id)
    if in_lineage or us_lineage:
        return _fair_share(in_lineage, us_lineage, MAX_LINEAGE_SOURCES)

    query_terms = set(_query_words(query))
    if not query_terms:
        return []
    in_hits = _keyword_candidates(in_pool, query_terms)
    us_hits = _keyword_candidates(us_pool, query_terms)
    if not in_hits:
        return [entry for _, entry in us_hits[:MAX_SOURCES]]
    if not us_hits:
        return [entry for _, entry in in_hits[:MAX_SOURCES]]
    first, second = (us_hits, in_hits) if us_hits[0][0] > in_hits[0][0] else (in_hits, us_hits)
    return _fair_share([entry for _, entry in first], [entry for _, entry in second], MAX_SOURCES)


def _excerpts(
    entries: list,
    query: str,
    *,
    us_access: bool = False,
    prefer: MarketId | None = None,
) -> list[WikiExcerpt]:
    query = query[:QUESTION_LIMIT]
    raw_entries = [entry for entry in entries if isinstance(entry, dict)]
    market_by_id = {entry["id"]: _entry_market(entry) for entry in raw_entries if isinstance(entry.get("id"), str)}
    allowed = raw_entries
    if not us_access:
        visible = [entry for entry in raw_entries if _entry_market(entry) != "us"]
        titles = {_text(entry, "title", 180) for entry in visible}
        allowed = [_without_us(entry, market_by_id, titles) for entry in visible]
    asked = question_markets(query)
    if len(asked) == 1:
        wanted = "us" if US.id in asked else "in"
        pool = [entry for entry in allowed if _entry_market(entry) in (wanted, "both")]
        return _search_pool(pool, query, market_by_id)
    if len(asked) == 2 or prefer is None:
        return _search_pool(allowed, query, market_by_id)
    wanted = "us" if prefer == US.id else "in"
    preferred = [entry for entry in allowed if _entry_market(entry) in (wanted, "both")]
    hits = _search_pool(preferred, query, market_by_id)
    return hits if hits else _search_pool(allowed, query, market_by_id)


def search_wiki(
    base: str,
    scope: str,
    cookie: str | None,
    query: str,
    *,
    us_access: bool,
    prefer: MarketId | None = None,
) -> list[WikiExcerpt]:
    body = _get_json(base, "/api/wiki", scope, cookie)
    entries = body.get("entries")
    if not isinstance(entries, list):
        raise WorkspaceUnavailable("Workspace returned an unexpected wiki index")
    return _excerpts(entries, query, us_access=us_access, prefer=prefer)
