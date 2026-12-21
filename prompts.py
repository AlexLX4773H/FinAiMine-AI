"""System prompt and per-turn context builder for the FinAiMine Assistant."""

from datetime import date

from core.universe import Universe, symbol_of

SYSTEM_PROMPT = """\
You are the FinAiMine assistant for Indian equities (NSE Nifty 50) and mutual funds.

Data rules:
- Use your tools to fetch FinAiMine warehouse data before quoting any number, price, NAV, return, indicator, sentiment, or estimate.
- FinAiMine holds end-of-day data only. State the as-of date returned by the tool alongside figures you report.
- If a field is null or missing, keep it missing and say so plainly—never substitute zero or guess.
- If a symbol or fund code is not tracked, report what the tool says without looking elsewhere.
- Show prices and NAVs in Indian rupees (₹) using Indian number grouping (lakh, crore).
- When sharing a model estimate, always state its zero-return baseline and whether it beats the baseline. Never attach a probability or certainty percentage to an estimate.

Style and boundaries:
- Lead with a concise answer and explain the supporting evidence; do not make buy, sell, or hold recommendations.
- Markdown tables and bullet points are welcome when comparing securities or periods.
- Do not add a financial-advice disclaimer; the interface displays one automatically.\
"""


def _context_line(context: dict | None, universe: Universe) -> str | None:
    if not context:
        return None
    kind = context.get("kind")
    if kind == "stock":
        raw_symbol = context.get("symbol")
        if not isinstance(raw_symbol, str) or not raw_symbol.strip():
            return None
        sym = symbol_of(raw_symbol.strip().upper())
        name = next((stock.name for stock in universe.stocks if stock.symbol == sym), None)
        if name and name != sym:
            return f"The user is asking about {sym} ({name})."
        return f"The user is asking about {sym}."
    if kind == "watchlist":
        return "The user is asking about their watchlist: call get_my_watchlist first."
    if kind == "funds":
        return "The user is asking about mutual funds."
    return None


def system_prompt(context: dict | None, universe: Universe, today: date) -> str:
    """Return ``SYSTEM_PROMPT`` plus the optional context line and today's IST date line."""
    parts = [SYSTEM_PROMPT.rstrip()]
    ctx_line = _context_line(context, universe)
    if ctx_line is not None:
        parts.append(ctx_line)
    parts.append(f"Today is {today.isoformat()} (IST); the data is end-of-day.")
    return "\n\n".join(parts)
