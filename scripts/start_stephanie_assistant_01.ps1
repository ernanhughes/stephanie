$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot

# This process is deliberately loopback-only and uses the isolated chat DB.
# Ports are clearly configurable from the environment (defaults 127.0.0.1:9001
# to avoid colliding with the main SIS app on 9000). Override before invoking:
#   $env:SIS_PROMPT_PORT = "9001"; scripts/start_stephanie_assistant_01.ps1
$promptHost = if ($env:SIS_PROMPT_HOST) { $env:SIS_PROMPT_HOST } elseif ($env:SIS_HOST) { $env:SIS_HOST } else { "127.0.0.1" }
$promptPort = if ($env:SIS_PROMPT_PORT) { $env:SIS_PROMPT_PORT } elseif ($env:SIS_PORT) { $env:SIS_PORT } else { "9001" }
$env:SIS_CONFIG_NAME = "sis_assistant_01"
$env:SIS_HOST = $promptHost
$env:SIS_PORT = $promptPort
$env:SIS_PROMPT_HOST = $promptHost
$env:SIS_PROMPT_PORT = $promptPort
$env:SIS_ALLOWED_HOSTS = "127.0.0.1,localhost"
$originHost = $promptHost
if ($originHost -eq "0.0.0.0") { $originHost = "127.0.0.1" }
$env:SIS_ALLOWED_ORIGINS = "http://${originHost}:$promptPort,http://localhost:$promptPort"
$env:SIS_AUTH_DISABLED = "true"
$env:STEPHANIE_DB_NAME = "stephanie_assistant_01"

& (Join-Path $repoRoot "venv\Scripts\python.exe") -m uvicorn sis.main:app `
  --host $promptHost --port $promptPort
