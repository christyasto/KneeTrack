param(
    [ValidatePattern('^[A-Za-z0-9.:-]+$')][string]$AppHostName = "localhost",
    [switch]$Lan
)
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
foreach ($command in @("docker","mkcert")) {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) { throw "Install/enable $command once, then rerun setup." }
}
$containerOS = docker info --format '{{.OSType}}'
if ($LASTEXITCODE -ne 0 -or $containerOS.Trim() -ne "linux") { throw "Start Docker Desktop with Linux containers." }
New-Item -ItemType Directory -Force -Path local/secrets,local/certs,local/drift,release | Out-Null
$secretPath = Join-Path $projectRoot "local/secrets/signing.key"
if (-not (Test-Path -LiteralPath $secretPath)) {
    $randomBytes = New-Object byte[] 32
    $generator = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $generator.GetBytes($randomBytes)
    $generator.Dispose()
    $secretValue = -join ($randomBytes | ForEach-Object {$_.ToString("x2")})
    [IO.File]::WriteAllText($secretPath,$secretValue,(New-Object Text.UTF8Encoding($false)))
}
mkcert -install
if ($LASTEXITCODE -ne 0) { throw "Local certificate trust setup failed." }
mkcert -cert-file local/certs/server.crt -key-file local/certs/server.key $AppHostName localhost 127.0.0.1 "::1"
if ($LASTEXITCODE -ne 0) { throw "Certificate creation failed." }
$certificateRoot = mkcert -CAROOT
Copy-Item -LiteralPath (Join-Path $certificateRoot "rootCA.pem") -Destination local/certs/rootCA.pem
$bindAddress = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
$environmentText = @(('KNEE_ORIGIN=https://{0}:8443' -f $AppHostName),("BIND_ADDRESS="+$bindAddress),"APP_IMAGE=knee-demo:local","") -join [Environment]::NewLine
[IO.File]::WriteAllText((Join-Path $projectRoot ".env"),$environmentText,(New-Object Text.UTF8Encoding($false)))
docker build --target production -t knee-demo:local .
if ($LASTEXITCODE -ne 0) { throw "Application image build failed." }
docker image inspect knee-demo:local --format '{{json .}}' | Set-Content -Encoding utf8 local/image-lock.json
Write-Output "Setup prepared. Use scripts/run.ps1 -Action Start. Phone certificate trust remains a manual device step."

