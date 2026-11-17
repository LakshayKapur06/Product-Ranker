param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\data\raw')
)

$ErrorActionPreference = 'Stop'
$source = 'https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset'
$files = @(
    @{
        Name = 'shopping_queries_dataset_examples.parquet'
        Bytes = 51286808
        Sha256 = '4A735B693B4A424A6FC67F5BE6E4C811495C488BBF66D02A602D308B2744263A'
    },
    @{
        Name = 'shopping_queries_dataset_products.parquet'
        Bytes = 1108857465
        Sha256 = '25124442D064D64B26F74082D6FA09438D679EFC0C183CF28D19064A2B65A265'
    }
)

function Test-DatasetFile {
    param([string]$Path, [hashtable]$File)
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    if ((Get-Item -LiteralPath $Path).Length -ne $File.Bytes) { return $false }
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $File.Sha256
}

New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$outputPath = (Resolve-Path -LiteralPath $OutputDirectory).Path
foreach ($file in $files) {
    $destination = Join-Path $outputPath $file.Name
    if (Test-Path -LiteralPath $destination) {
        if (!(Test-DatasetFile -Path $destination -File $file)) {
            throw "Existing file failed verification. Choose a new output directory: $destination"
        }
        Write-Output "Verified existing $($file.Name)"
        continue
    }

    # Keep incomplete downloads separate. A filename ending in .parquet
    # appears in the output directory only after size and hash both match.
    $partial = Join-Path $outputPath ($file.Name + '.' + [guid]::NewGuid().ToString('N') + '.partial')
    Write-Output "Downloading $($file.Name) ($($file.Bytes) bytes)"
    & curl.exe --disable --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time 1800 --retry 2 --output $partial "$source/$($file.Name)"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $($file.Name). curl exit $LASTEXITCODE." }
    if (!(Test-DatasetFile -Path $partial -File $file)) {
        throw "Downloaded size or SHA-256 failed verification for $($file.Name)."
    }
    # File.Move throws if a file appeared at the destination while downloading.
    [System.IO.File]::Move($partial, $destination)
    Write-Output "Verified $destination"
}
