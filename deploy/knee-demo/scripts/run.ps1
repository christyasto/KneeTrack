param([ValidateSet("Start","Stop","Status","Test")][string]$Action = "Status")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
switch ($Action) {
    "Start" { docker compose up -d --force-recreate }
    "Stop" { docker compose stop }
    "Status" { docker compose ps }
    "Test" {
        docker build --target test -t knee-demo:test .
        if ($LASTEXITCODE -ne 0) { throw "Test image build failed." }
        docker run --rm --network none --read-only --tmpfs /tmp:mode=1777 knee-demo:test
    }
}
if ($LASTEXITCODE -ne 0) { throw "The requested action failed. Existing data volumes were retained." }

