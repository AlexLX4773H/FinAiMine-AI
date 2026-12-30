import httpx
import pytest

from core import wiki
from core.auth import SessionChecker, User
from core.markets import IN, MARKETS, US


def test_market_profiles_match_data():
    assert MARKETS == {"IN": IN, "US": US}
    assert (IN.id, IN.query, IN.label, IN.currency, IN.tz.key, IN.index_ticker,
            IN.index_name, IN.db_prefix, IN.config_subdir) == (
        "IN", "in", "India", "INR", "Asia/Kolkata", "^NSEI", "Nifty 50", "", "",
    )
    assert (US.id, US.query, US.label, US.currency, US.tz.key, US.index_ticker,
            US.index_name, US.db_prefix, US.config_subdir) == (
        "US", "us", "United States", "USD", "America/New_York", "^GSPC", "S&P 500", "us_", "us",
    )


@pytest.mark.parametrize("fields, expected", [({}, False), ({"us_access": "true"}, False),
                                             ({"us_access": 1}, False), ({"us_access": True}, True)])
def test_whoami_requires_json_true_and_caches_access(monkeypatch, fields, expected):
    body = {"user": "alice", "role": "writer", **fields}
    requests = []

    def handler(request):
        requests.append(request.url.path)
        return httpx.Response(200, json=body)

    checker = SessionChecker("http://workspace.test", transport=httpx.MockTransport(handler))
    try:
        assert checker.check("session").us_access is expected
        assert checker.check("session").us_access is expected
        assert requests == ["/ui/whoami"]
    finally:
        checker.close()

    def workspace_response(base, path, scope, cookie):
        assert path == "/api/whoami"
        return body

    monkeypatch.setattr(wiki, "_get_json", workspace_response)
    assert wiki.workspace_user("http://workspace.test", "session").us_access is expected
    assert User("alice", "writer", True).us_access is False
