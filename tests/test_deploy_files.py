from pathlib import Path
import json
import re

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = REPO_ROOT / "Dockerfile"
DOCKERIGNORE = REPO_ROOT / ".dockerignore"
COMPOSE_FILE = REPO_ROOT / "deploy" / "docker-compose.yml"
SHARED_COMPOSE_FILE = REPO_ROOT / "deploy" / "docker-compose.shared.yml"
DEPLOY_ENV_EXAMPLE = REPO_ROOT / "deploy" / ".env.example"


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        assert sep == "=", f"Malformed env line in {path}: {raw_line!r}"
        values[key.strip()] = value.strip()
    return values


def _dockerfile_instructions(text: str) -> list[str]:
    """Collapse backslash-continued Dockerfile lines into logical instructions."""
    instructions: list[str] = []
    current = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            current += stripped[:-1] + " "
        else:
            instructions.append((current + stripped).strip())
            current = ""
    if current.strip():
        instructions.append(current.strip())
    return instructions


def test_deploy_files_exist():
    for path in (DOCKERFILE, DOCKERIGNORE, COMPOSE_FILE, SHARED_COMPOSE_FILE, DEPLOY_ENV_EXAMPLE):
        assert path.is_file(), f"Missing deploy file: {path}"


def test_compose_starts_independently_without_external_network_or_volumes():
    data = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    assert data["name"] == "finaimine-ai"

    service = data["services"]["finaimine-ai"]
    build = service["build"]
    assert build == ".." or (isinstance(build, dict) and build.get("context") == "..")
    assert service["restart"] == "unless-stopped"
    assert "8000:8000" in service["ports"]
    assert "host.docker.internal:host-gateway" in service["extra_hosts"]

    env_file = service["env_file"]
    env_files = [env_file] if isinstance(env_file, str) else list(env_file)
    assert ".env" in env_files

    assert "networks" not in service
    for net_name, net_cfg in (data.get("networks") or {}).items():
        assert not (net_cfg or {}).get("external", False), f"Base compose network must not be external: {net_name}"

    top_volumes = data["volumes"]
    for vol_name in ("finaimine-warehouse", "finaimine-config", "finaimine-ai-state"):
        assert vol_name in top_volumes
        assert not (top_volumes[vol_name] or {}).get("external", False), (
            f"Base compose volume must not be external: {vol_name}"
        )


def test_compose_volumes_read_only_and_no_env_mount():
    data = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    service = data["services"]["finaimine-ai"]
    volumes = service["volumes"]

    assert "${FINAIMINE_WAREHOUSE_DIR:-finaimine-warehouse}:/data/delta_warehouse:ro" in volumes
    assert "${FINAIMINE_CONFIG_DIR:-finaimine-config}:/data/config:ro" in volumes
    assert "finaimine-ai-state:/data/state" in volumes

    for entry in volumes:
        entry_str = entry if isinstance(entry, str) else f"{entry.get('source', '')}:{entry.get('target', '')}"
        assert ".env" not in entry_str, f"Compose must never mount a .env file: {entry_str!r}"


def test_shared_compose_override_preserves_local_data_network_and_volumes():
    data = yaml.safe_load(SHARED_COMPOSE_FILE.read_text(encoding="utf-8"))
    service = data["services"]["finaimine-ai"]
    assert "finaimine-net" in service["networks"]

    net_cfg = data["networks"]["finaimine-net"]
    assert net_cfg["external"] is True
    assert net_cfg["name"] == "finaimine-net"

    top_volumes = data["volumes"]
    assert top_volumes["finaimine-warehouse"]["external"] is True
    assert top_volumes["finaimine-warehouse"]["name"] == "finaimine_finaimine-warehouse"
    assert top_volumes["finaimine-config"]["external"] is True
    assert top_volumes["finaimine-config"]["name"] == "finaimine_finaimine-config"
    assert "finaimine-ai-state" not in top_volumes


def test_dockerfile_non_root_env_healthcheck_and_single_worker():
    text = DOCKERFILE.read_text(encoding="utf-8")
    instructions = _dockerfile_instructions(text)

    from_lines = [line for line in instructions if line.upper().startswith("FROM ")]
    assert from_lines == ["FROM python:3.12-slim-bookworm"]

    assert any(line.startswith("ARG APP_UID=1000") for line in instructions)
    assert any(line.startswith("ARG APP_GID=1000") for line in instructions)
    assert any("pip install" in line and "requirements.txt" in line for line in instructions)
    assert any("chown" in line and "/data/state" in line and "app" in line for line in instructions)

    user_lines = [line for line in instructions if line.upper().startswith("USER ")]
    assert user_lines, "Dockerfile must switch to a non-root USER"
    final_user = user_lines[-1].split(None, 1)[1].strip()
    assert final_user == "app"

    env_blob = " ".join(line for line in instructions if line.upper().startswith("ENV "))
    for expected in (
        "DELTA_WAREHOUSE_PATH=/data/delta_warehouse",
        "CONFIG_STORE_PATH=/data/config",
        "STATE_DB_PATH=/data/state/user_state.db",
        "CHAT_DB_PATH=/data/state/chat.db",
    ):
        assert expected in env_blob

    assert any(re.fullmatch(r"EXPOSE\s+8000", line) for line in instructions)

    health_lines = [line for line in instructions if line.upper().startswith("HEALTHCHECK ")]
    assert len(health_lines) == 1
    assert "/api/health" in health_lines[0]
    assert "python" in health_lines[0]
    assert "curl" not in health_lines[0]

    cmd_lines = [line for line in instructions if line.upper().startswith("CMD ")]
    assert len(cmd_lines) == 1
    cmd_args = json.loads(cmd_lines[0][4:].strip())
    assert cmd_args == [
        "uvicorn",
        "main:create_app",
        "--factory",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--workers",
        "1",
        "--proxy-headers",
    ]

    for line in instructions:
        if line.upper().startswith(("COPY ", "ADD ")):
            assert ".env" not in line, f"Dockerfile must never COPY/ADD a .env file: {line!r}"


def test_dockerignore_excludes_secrets_and_dev_artifacts():
    lines = [
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    required = {
        ".git",
        ".venv",
        ".env",
        ".env.*",
        "**/.env",
        "**/.env.*",
        "!.env.example",
        "!**/.env.example",
        "state",
        "tests",
        "docs",
        ".superpowers",
        "__pycache__",
        ".pytest_cache",
    }
    missing = required - set(lines)
    assert not missing, f"Missing .dockerignore entries: {sorted(missing)}"


def test_deploy_env_example_keys_and_defaults():
    env = _parse_env_file(DEPLOY_ENV_EXAMPLE)
    assert env["FINAIMINE_WAREHOUSE_DIR"] == ""
    assert env["FINAIMINE_CONFIG_DIR"] == ""

    raw_lines = DEPLOY_ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    comment_text = "\n".join(line for line in raw_lines if line.lstrip().startswith("#"))
    assert "Windows example:" in comment_text and "C:/FinAiMine/delta_warehouse" in comment_text
    assert "C:/FinAiMine/config" in comment_text
    assert "Linux example:" in comment_text and "/DATA/FinAiMine/delta_warehouse" in comment_text
    assert "/DATA/FinAiMine/config" in comment_text
    assert "192.168.1.10:8090" in comment_text
    assert "192.168.1.30:5173" in comment_text
    assert "192.168.1.20:11434" in comment_text
    assert "docker-compose.shared.yml" in comment_text
    assert env["FINAIMINE_AUTH_MODE"] == "session"
    assert env["WORKSPACE_URL"] == "http://host.docker.internal:8090"
    assert env["UI_ORIGINS"] == "http://localhost:5173"
    assert env["OLLAMA_URL"] == "http://host.docker.internal:11434"
    assert env["OLLAMA_MODEL"] == "qwen3.5:9b"
    assert env["OLLAMA_KEEP_ALIVE"] == "30m"
    assert env["OLLAMA_NUM_CTX"] == "16384"
    assert env["OLLAMA_THINK"] == "false"
    assert env["CHAT_IDLE_TIMEOUT_S"] == "180"
    assert env["CHAT_RUN_TIMEOUT_S"] == "600"
    assert env["CHAT_MAX_CONCURRENT_RUNS"] == "1"
    assert env["CHAT_MAX_QUEUE"] == "8"
    assert env["CHAT_WARMUP"] == "true"
    assert env["OPENAI_API_KEY"] == ""
    assert env["OPENAI_MODEL"] == ""
