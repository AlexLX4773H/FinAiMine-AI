import agent.tools as tools
from config.settings import load_settings


def test_agent_tools_read_the_warehouse_on_first_use(monkeypatch, wh_root, config_root, tmp_path):
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "dev",
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
        }
    )
    monkeypatch.setattr(tools, "load_settings", lambda: settings)
    tools._warehouse.cache_clear()
    try:
        assert tools._warehouse.cache_info().currsize == 0  # nothing was built at import time
        frame = tools.read_delta_table("gold_stock_features")
        assert not frame.empty and "ticker" in frame.columns
        assert tools._warehouse.cache_info().currsize == 1
    finally:
        tools._warehouse.cache_clear()
