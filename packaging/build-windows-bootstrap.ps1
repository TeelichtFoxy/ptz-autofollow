param(
    [Parameter(Mandatory = $true)][string]$Version,
    [Parameter(Mandatory = $true)][string]$PayloadName,
    [Parameter(Mandatory = $true)][string]$InstallerName,
    [Parameter(Mandatory = $true)][string]$BaseUrl
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root 'dist'
$payload = Join-Path $dist "$PayloadName.exe"
if (-not (Test-Path -LiteralPath $payload -PathType Leaf)) {
    throw "Payload executable missing: $payload"
}
$slices = @(Get-ChildItem -LiteralPath $dist -Filter "$PayloadName-*.bin" | Sort-Object Name)
if ($slices.Count -eq 0) { throw 'Payload data slices missing' }
$lines = foreach ($slice in $slices) {
    if ($slice.Name -notmatch '^[A-Za-z0-9._-]+$') {
        throw "Unexpected slice filename: $($slice.Name)"
    }
    $hash = (Get-FileHash -LiteralPath $slice.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "  DownloadPage.Add('{#DownloadBaseUrl}/$($slice.Name)', '$($slice.Name)', '$hash');"
}
Set-Content -LiteralPath (Join-Path $dist 'windows-downloads.iss') -Value $lines -Encoding ascii
$fileVersion = $Version.Split('-')[0]
$compiler = Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'
& $compiler "/DAppVersion=$Version" "/DAppFileVersion=$fileVersion" `
    "/DPayloadName=$PayloadName" "/DInstallerFilename=$InstallerName" `
    "/DDownloadBaseUrl=$($BaseUrl.TrimEnd('/'))" (Join-Path $PSScriptRoot 'windows-bootstrap.iss')
if ($LASTEXITCODE -ne 0) { throw "Online setup compilation failed: $LASTEXITCODE" }
