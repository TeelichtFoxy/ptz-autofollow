param(
    [Parameter(Mandatory = $true)][string]$Version,
    [Parameter(Mandatory = $true)][string]$PayloadName,
    [Parameter(Mandatory = $true)][string]$Destination
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root 'dist'
$slices = @(Get-ChildItem -LiteralPath $dist -Filter "$PayloadName-*.bin" | Sort-Object Name)
if ($slices.Count -eq 0) { throw 'No data slices to test' }

$testRoot = Join-Path $env:RUNNER_TEMP 'ptz-bootstrap-test'
$good = Join-Path $testRoot 'good'
$bad = Join-Path $testRoot 'bad'
$launcherDir = Join-Path $testRoot 'launcher'
New-Item -ItemType Directory -Force $good, $bad, $launcherDir | Out-Null
foreach ($slice in $slices) {
    Copy-Item -LiteralPath $slice.FullName -Destination $good
}
Set-Content -LiteralPath (Join-Path $bad $slices[0].Name) -Value 'corrupted'

$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port
$listener.Stop()
$server = Start-Process -FilePath (Get-Command python).Source `
    -ArgumentList @('-m', 'http.server', "$port", '--bind', '127.0.0.1', '--directory', "`"$testRoot`"") `
    -RedirectStandardOutput (Join-Path $testRoot 'server.out') `
    -RedirectStandardError (Join-Path $testRoot 'server.err') -PassThru
try {
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        if ($server.HasExited) { throw 'Test HTTP server exited unexpectedly' }
        try {
            Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$port/" | Out-Null
            $ready = $true
            break
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    if (-not $ready) { throw 'Test HTTP server did not start' }

    foreach ($case in @('bad', 'good')) {
        $name = "bootstrap-$case"
        & (Join-Path $PSScriptRoot 'build-windows-bootstrap.ps1') `
            -Version $Version -PayloadName $PayloadName -InstallerName $name `
            -BaseUrl "http://127.0.0.1:$port/$case"
        $launcher = Join-Path $launcherDir "$name.exe"
        Copy-Item -LiteralPath (Join-Path $dist "$name.exe") -Destination $launcher
        $arguments = @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/SP-', '/NOICONS',
            "/DIR=`"$Destination`"")
        $process = Start-Process -FilePath $launcher -ArgumentList $arguments -PassThru
        if (-not $process.WaitForExit(600000)) {
            $process.Kill()
            throw "$case bootstrap did not finish within 10 minutes"
        }
        if ($case -eq 'bad' -and $process.ExitCode -eq 0) {
            throw 'Bootstrap accepted a corrupted data slice'
        }
        if ($case -eq 'bad' -and (Test-Path -LiteralPath $Destination)) {
            throw 'Bootstrap installed files after a corrupted download'
        }
        if ($case -eq 'good' -and $process.ExitCode -ne 0) {
            throw "Bootstrap installation failed: exit code $($process.ExitCode)"
        }
    }
} finally {
    if (-not $server.HasExited) { Stop-Process -Id $server.Id }
}
