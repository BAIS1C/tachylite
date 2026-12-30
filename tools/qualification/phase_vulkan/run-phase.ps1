# Explicit device tests only. Apply workarounds inside this one Phase process.
# Codex Desktop GPT-6 (gpt-6).
[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter(Mandatory)][string]$Probe,
    [Parameter(Mandatory)][ValidatePattern('^(1002|10de):[0-9a-f]{4}$')][string]$Device,
    [switch]$IncludeRows
)
$ErrorActionPreference = 'Stop'
$amd = $Device -like '1002:*'
if ($amd -and $IncludeRows) { throw 'AMD Phase row tests disabled due to a driver access violation.' }
$op = if ($IncludeRows) { 'all' } else { 'attn' }
$info = [Diagnostics.ProcessStartInfo]::new()
$info.UseShellExecute = $false
$info.FileName = (Get-Item -LiteralPath $Probe -ErrorAction Stop).FullName
$info.Arguments = "--device $Device phase $op"
$info.EnvironmentVariables['GGML_VK_DISABLE_COOPMAT2'] = '1'
if ($amd) { $info.EnvironmentVariables['GGML_VK_DISABLE_COOPMAT'] = '1' }
if ($PSCmdlet.ShouldProcess($info.FileName, $info.Arguments)) {
    $child = [Diagnostics.Process]::Start($info)
    try {
        $child.WaitForExit()
        if ($child.ExitCode) { throw "Phase probe failed ($($child.ExitCode))." }
    } finally {
        $child.Dispose()
    }
}
