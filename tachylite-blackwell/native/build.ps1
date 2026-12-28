[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $BasaltSource,
    [Parameter(Mandatory)] [string] $BuildDirectory,
    [Parameter(Mandatory)] [string] $CudaToolkit,
    [string] $BasaltModels = 'all',
    [string] $CudaArchitectures = '120-real',
    [string] $Ninja = 'ninja',
    [int] $Parallel = 12
)

$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $BasaltSource).Path
$toolkit = (Resolve-Path -LiteralPath $CudaToolkit).Path
$expected = '14a54d72362ff3c92d15acc19fd3054cf20bc3b6'
$head = & git -C $source rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne $expected) {
    throw "Use the pinned Basalt v0.11.0 source at $expected."
}
& git -C $source diff --quiet HEAD --
if ($LASTEXITCODE -ne 0) {
    throw 'Use the pinned source with its tracked files intact.'
}

$include = Join-Path $PSScriptRoot 'attach.cmake'
$compiler = Join-Path $toolkit 'bin/nvcc.exe'
& cmake -S $source -B $BuildDirectory -G Ninja `
    "-DCMAKE_MAKE_PROGRAM=$Ninja" `
    "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=$include" `
    "-DCMAKE_CUDA_COMPILER=$compiler" "-DCUDAToolkit_ROOT=$toolkit" `
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures" "-DBASALT_MODELS=$BasaltModels" `
    -DBASALT_NVTX=OFF -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { throw 'Configuring the native Tachylite library failed.' }

& cmake --build $BuildDirectory --target tachylite_native --parallel $Parallel
if ($LASTEXITCODE -ne 0) { throw 'Building the native Tachylite library failed.' }
