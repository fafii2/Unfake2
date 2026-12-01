# Frees port 8001 when an older UnFake backend is still running.
# Only stops a process whose command line is the UnFake server (uvicorn main:app on port 8001).
# Exit codes: 0 = port is free (or was freed), 2 = port is held by something that is not UnFake.
param([int]$Port = 8001)

$listeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if (-not $listeners) { exit 0 }

foreach ($processId in ($listeners.OwningProcess | Sort-Object -Unique)) {
    $info = Get-CimInstance Win32_Process -Filter "ProcessId=$processId" -ErrorAction SilentlyContinue
    $cmd = if ($info) { $info.CommandLine } else { '' }
    if ($cmd -match 'uvicorn' -and $cmd -match 'main:app' -and $cmd -match "$Port") {
        Write-Host "Stopping the older UnFake backend (process $processId)..."
        Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
    } else {
        Write-Host "Port $Port is used by another program (process $processId). Close it or change UnFake's port."
        exit 2
    }
}
Start-Sleep -Seconds 1
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { exit 2 }
exit 0
