# Windows Mobile hotspot for the phone (go.py): the car's Wi-Fi does not let a phone reach the laptop,
# so the phone joins the LAPTOP's hotspot instead and opens http://192.168.137.1:8000.
#   powershell -ExecutionPolicy Bypass -File tools\hotspot.ps1 start "<connected Wi-Fi profile to share>"
#   powershell -ExecutionPolicy Bypass -File tools\hotspot.ps1 stop
# Prints KEY=value lines: STATUS (Success / AlreadyOn / an error), SSID, PASS.
param([string]$Action = "start", [string]$Share = "")

Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Networking.Connectivity.NetworkInformation, Windows.Networking.Connectivity, ContentType = WindowsRuntime]
$null = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager, Windows.Networking.NetworkOperators, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Op($op, $type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($op))
    $null = $task.Wait(30000)
    $task.Result
}

$profiles = [Windows.Networking.Connectivity.NetworkInformation]::GetConnectionProfiles()
$p = $null
if ($Share) { $p = $profiles | Where-Object { $_.ProfileName -eq $Share } | Select-Object -First 1 }
if (-not $p) { $p = [Windows.Networking.Connectivity.NetworkInformation]::GetInternetConnectionProfile() }
if (-not $p) { $p = $profiles | Where-Object { $_.IsWlanConnectionProfile } | Select-Object -First 1 }
if (-not $p) { "STATUS=NoConnection"; exit 1 }
$tm = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager]::CreateFromConnectionProfile($p)
$cfg = $tm.GetCurrentAccessPointConfiguration()
"SSID=" + $cfg.Ssid
"PASS=" + $cfg.Passphrase
$result = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringOperationResult]
if ($Action -eq "stop") {
    if ($tm.TetheringOperationalState -eq "Off") { "STATUS=AlreadyOff"; exit 0 }
    $r = Wait-Op ($tm.StopTetheringAsync()) $result
} elseif ($Action -ne "start") {
    "STATUS=" + $tm.TetheringOperationalState; exit 0       # status (or a typo): look, change nothing
} else {
    if ($tm.TetheringOperationalState -eq "On") { "STATUS=AlreadyOn"; exit 0 }
    $r = Wait-Op ($tm.StartTetheringAsync()) $result
}
"STATUS=" + $r.Status
if ($r.AdditionalErrorMessage) { "ERROR=" + $r.AdditionalErrorMessage }
