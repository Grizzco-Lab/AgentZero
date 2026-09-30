# Start a command on this machine that outlives the ssh session it was
# started from, and print the new process id.
#
# The process is created through WMI (Win32_Process.Create): it is then not
# a child of the ssh session, whose whole process tree Windows OpenSSH ends
# with the session (a Start-Process child dies with it). It runs as this
# user in session 0, its output (both streams) appended to the log.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File detach.ps1 -Command "<cmd line>" -Log <file>
param(
    [Parameter(Mandatory = $true)][string]$Command,
    [Parameter(Mandatory = $true)][string]$Log
)
# /S: cmd strips exactly the first and last quote of what follows /c
$line = "cmd.exe /S /c `"$Command >> `"$Log`" 2>&1`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
    -Arguments @{ CommandLine = $line; CurrentDirectory = $env:USERPROFILE }
if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed: $($r.ReturnValue)" }
$r.ProcessId
