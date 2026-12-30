"""Search over the index, the enabled stocks and the enabled funds, from the warehouse and nothing else.

``q`` is trimmed and lowercased; a blank ``q`` finds nothing. India's index matches when ``"nifty"``
starts with ``q`` or ``q`` starts with ``"nifty"``, and the US one the same way for its own names. A stock matches on a symbol prefix and a fund
on a code prefix; both also match when ``q`` starts a word of the name (a multi-word ``q`` can span
words). Results are the index, then at most 8 stocks in ``/api/stocks`` order, then at most 8 funds
in ``/api/funds`` order. A missing price is ``None``, never 0.
"""

from api.schemas import SearchResponse, SearchResult
from config.settings import Settings
from core.calc import round_value
from core.funds import build_funds_response
from core.markets import MarketId
from core.stock_rows import load_snapshot, nifty_quote, rows_for
from core.universe import Universe
from core.warehouse import Warehouse

MAX_PER_KIND = 8
# The index's id and name in a result, and the words that find it.
_INDEX: dict[MarketId, tuple[str, str, tuple[str, ...]]] = {
    "IN": ("nifty50", "NIFTY 50", ("nifty",)),
    "US": ("sp500", "S&P 500", ("s&p", "sp500", "gspc", "^gspc")),
}


def _word_prefix(name: str, q: str) -> bool:
    """True when ``q`` starts a word of ``name``: "ban" and "bank" match "HDFC Bank", "ank" does not."""
    return f" {q}" in f" {name.lower()}"


def search(wh: Warehouse, uni: Universe, s: Settings, q: str | None) -> SearchResponse:
    """The ``GET /api/search`` body, built from one snapshot of the warehouse."""
    q = (q or "").strip().lower()
    if not q:
        return SearchResponse(results=[])
    t = load_snapshot(wh)
    results: list[SearchResult] = []
    index_id, index_name, words = _INDEX[wh.market.id]
    if any(word.startswith(q) or q.startswith(word) for word in words):
        close, _ = nifty_quote(t)
        results.append(
            SearchResult(kind="index", id=index_id, name=index_name, last=close, ret_1d_pct=round_value(t.nifty_ret_1d))
        )
    rows, _ = rows_for(wh, t, uni, s)
    stocks = [r for r in rows if r.symbol.lower().startswith(q) or _word_prefix(r.name, q)]
    results += [
        SearchResult(kind="stock", id=r.symbol, name=r.name, last=r.close, ret_1d_pct=r.ret_1d_pct)
        for r in stocks[:MAX_PER_KIND]
    ]
    funds = [f for f in build_funds_response(wh, uni).funds if f.code.startswith(q) or _word_prefix(f.name, q)]
    results += [
        SearchResult(kind="fund", id=f.code, name=f.name, last=f.nav, ret_1d_pct=f.ret_1d_pct)
        for f in funds[:MAX_PER_KIND]
    ]
    return SearchResponse(results=results)
