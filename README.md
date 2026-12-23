# finaimine-ai - Windows PowerShell

## Configure Docker Desktop for Linux containers - run from FinAiMine-AI

```powershell
if (!(Test-Path deploy/.env)) { Copy-Item deploy/.env.example deploy/.env }
# Keep FINAIMINE_AUTH_MODE=session. Data validates logins when available.
# Local setup uses WORKSPACE_URL=http://host.docker.internal:8090 and UI_ORIGINS=http://localhost:5173
# LAN example uses WORKSPACE_URL=http://192.168.1.10:8090 and UI_ORIGINS=http://192.168.1.30:5173
# For both UI addresses use UI_ORIGINS=http://localhost:5173,http://192.168.1.30:5173
# Set OLLAMA_URL=http://host.docker.internal:11434 or use the Ollama host's LAN IP.
# For Data's Windows folders set FINAIMINE_WAREHOUSE_DIR=C:/FinAiMine/delta_warehouse
# and FINAIMINE_CONFIG_DIR=C:/FinAiMine/config. AI reads the shared config folder in read-only mode.
# The Wiki tool reads Data via WORKSPACE_URL. Set ASSISTANT_API_URL on Data to reach this AI host.
Start-Process notepad.exe -ArgumentList deploy/.env -Wait
docker compose -f deploy/docker-compose.yml config --quiet
```

## Optional model setup on the Ollama host

```powershell
# Use the model specified by OLLAMA_MODEL.
ollama pull qwen3.5:9b
```

## Start or update finaimine-ai - choose this or the shared setup below

```powershell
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
# Start finaimine-data first. Set WORKSPACE_URL=http://finaimine-jobs:8090 in deploy/.env.
# Match Data's FINAIMINE_CONFIG_DIR. Leave FINAIMINE_WAREHOUSE_DIR blank only for a volume-backed warehouse.
# The shared setup can use the original Data warehouse volume after the Docker group rename.
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.shared.yml up -d --build --wait
```

## Stop before resetting Data or optionally erase AI history

```powershell
$files = @('-f','deploy/docker-compose.yml')
# For shared storage uncomment the next line.
# $files += @('-f','deploy/docker-compose.shared.yml')
# Only for a clean AI deployment. Import old preferences into Data first if needed.
# Deletes chats and AI-owned volumes. Data volumes and Windows folders stay intact.
if ((Read-Host 'Type RESET to delete AI storage or press Enter to stop only') -eq 'RESET') {
    docker compose @files down --volumes --remove-orphans
} else {
    docker compose @files down --remove-orphans
}
if ($LASTEXITCODE -ne 0) { throw 'Check the AI containers and volumes before continuing' }
# After any Data reset, refresh separate LAN copies and run the chosen startup block above.
```
