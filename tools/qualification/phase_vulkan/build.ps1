# Build one standalone x64 probe, then exercise only its CPU path.
# Codex Desktop GPT-6 (gpt-6).
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('stock','patched')][string]$Variant,
    [Parameter(Mandatory)][string]$IncludeDir,
    [Parameter(Mandatory)][string]$LibraryDir,
    [Parameter(Mandatory)][string]$DllDir,
    [Parameter(Mandatory)][string]$OutDir,
    [string]$VulkanSdk = $env:VULKAN_SDK
)
$ErrorActionPreference = 'Stop'
if (!$VulkanSdk) { throw 'Supply -VulkanSdk or set VULKAN_SDK.' }
if (Test-Path -LiteralPath $OutDir) { throw 'Use a fresh output directory for each build.' }
$compiler = (Get-Command cl.exe -CommandType Application).Source
$dumpbin = (Get-Command dumpbin.exe -CommandType Application).Source
$source = Join-Path $PSScriptRoot 'phase-probe2.cpp'
$vkImport = Join-Path $LibraryDir 'ggml-vulkan.lib'
if (!(Test-Path -LiteralPath $vkImport)) { $vkImport = Join-Path $LibraryDir 'ggml-vulkan\ggml-vulkan.lib' }
$libs = @(
    (Join-Path $VulkanSdk 'Lib\vulkan-1.lib')
    (Join-Path $LibraryDir 'ggml-base.lib')
    (Join-Path $LibraryDir 'ggml-cpu.lib')
    $vkImport
)
$dlls = foreach ($name in 'ggml-base.dll','ggml-cpu.dll','ggml-vulkan.dll') { Join-Path $DllDir $name }
foreach ($file in ($libs + $dlls + $source + (Join-Path $IncludeDir 'ggml.h') + (Join-Path $VulkanSdk 'Include\vulkan\vulkan.h'))) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing input file $file" }
}
# Reject a stock/patched DLL mix-up before passing a Phase enum into ggml-base.
$exports = & $dumpbin /nologo /exports $dlls[0]
if ($LASTEXITCODE -or !($exports -match '\bggml_type_name\b')) { throw 'Cannot identify ggml-base exports.' }
$hasPhase = [bool]($exports -match '\bquantize_row_phase_q3_ref\b')
if ($hasPhase -ne ($Variant -eq 'patched')) { throw 'Variant does not match ggml-base.dll.' }

$out = (New-Item -ItemType Directory -Path $OutDir).FullName
foreach ($dll in $dlls) {
    [IO.File]::Copy((Get-Item -LiteralPath $dll).FullName, (Join-Path $out (Split-Path $dll -Leaf)), $false)
}
$exe = Join-Path $out 'phase-probe2.exe'
$define = if ($Variant -eq 'stock') { '/DPROBE_STOCK' } else { '/DPROBE_PATCHED' }
$flags = @(
    '/nologo','/std:c++17','/O2','/EHsc','/MD','/W3','/DGGML_SHARED','/DGGML_BACKEND_SHARED',$define
    "/I$IncludeDir","/I$VulkanSdk\Include",$source,"/Fo$out\phase-probe2.obj","/Fe:$exe"
    '/link','/INCREMENTAL:NO','/DELAYLOAD:vulkan-1.dll','/DELAYLOAD:ggml-vulkan.dll','delayimp.lib'
)
& $compiler @flags @libs
if ($LASTEXITCODE) { throw "Compilation failed ($LASTEXITCODE)." }
Get-FileHash -Algorithm SHA256 -LiteralPath (@($source, $exe) + $dlls)
& $exe --cpu all
if ($LASTEXITCODE) { throw "CPU self-check failed ($LASTEXITCODE)." }
