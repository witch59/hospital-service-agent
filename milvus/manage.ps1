param(
    [ValidateSet('start', 'stop', 'status', 'logs')]
    [string]$Action = 'status'
)

$ErrorActionPreference = 'Stop'
$dockerCommand = Get-Command docker.exe -ErrorAction SilentlyContinue
$dockerExecutable = if ($dockerCommand) {
    $dockerCommand.Source
} else {
    @(
        "$env:LOCALAPPDATA/Programs/DockerDesktop/resources/bin/docker.exe"
        "$env:ProgramFiles/Docker/Docker/resources/bin/docker.exe"
    ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $dockerExecutable) {
    throw 'Docker CLI not found. Install and start Docker Desktop.'
}

$env:PATH = "$(Split-Path -Parent $dockerExecutable);$env:PATH"
$composeArguments = @('compose', '-p', 'milvus', '-f', (Join-Path $PSScriptRoot 'compose.yaml'))
switch ($Action) {
    'start'  { & $dockerExecutable @composeArguments up -d --no-recreate --wait --wait-timeout 240 }
    'stop'   { & $dockerExecutable @composeArguments stop }
    'status' { & $dockerExecutable @composeArguments ps -a }
    'logs'   { & $dockerExecutable @composeArguments logs --tail 100 standalone }
}
exit $LASTEXITCODE
