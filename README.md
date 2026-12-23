# FinAiMine AI · Windows PowerShell

## Start from the repository root with Docker Desktop

```powershell
if (!(Test-Path deploy/.env)) { Copy-Item deploy/.env.example deploy/.env }
# Keep FINAIMINE_AUTH_MODE=session. Data validates logins when available.
# Local setup uses WORKSPACE_URL=http://host.docker.internal:8090 and UI_ORIGINS=http://localhost:5173
# LAN example uses WORKSPACE_URL=http://192.168.1.10:8090 and UI_ORIGINS=http://192.168.1.30:5173
# Set OLLAMA_URL=http://host.docker.internal:11434 or use the Ollama host's LAN IP.
# For Data's Windows folders set FINAIMINE_WAREHOUSE_DIR=C:/FinAiMine/delta_warehouse
# and FINAIMINE_CONFIG_DIR=C:/FinAiMine/config. Empty paths create separate empty volumes.
Start-Process notepad.exe -ArgumentList deploy/.env -Wait
# If using local Ollama, run this on the Ollama host.
ollama pull qwen3.5:9b
docker compose -f deploy/docker-compose.yml up -d --build --wait
Invoke-RestMethod http://localhost:8000/api/health
docker compose -f deploy/docker-compose.yml exec finaimine-ai ls -la /data/delta_warehouse /data/config
```

## Optional LAN copies for assistant tools on a separate PC

```powershell
# Use read-only shares from Data. Docker Desktop may not see mapped network drives.
# After each completed pipeline, copy into dedicated local folders on the AI host.
# Set both C:/FinAiMine paths above and recreate AI after the initial copy.
foreach ($name in 'delta_warehouse','config') {
    robocopy "\\192.168.1.10\$name" "C:\FinAiMine\$name" /E /R:2 /W:2 /XJ
    if ($LASTEXITCODE -ge 8) { throw "Could not copy $name" }
}
docker compose -f deploy/docker-compose.yml up -d --force-recreate --wait
```

## Alternative for existing local Data volumes and network

```powershell
# Start Data first. Set WORKSPACE_URL=http://finaimine-jobs:8090 and leave volume-backed paths blank.
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.shared.yml up -d --build --wait
```

## Optional destructive reset

```powershell
# Deletes AI chat history, local preferences and AI-owned volumes. Leaves Data volumes and bind folders intact.
docker compose -f deploy/docker-compose.yml down --volumes --remove-orphans
docker compose -f deploy/docker-compose.yml up -d --build --wait
# For the shared setup add -f deploy/docker-compose.shared.yml after the first .yml in both commands.
```
