<#
 train_profile_remote.ps1 - fit a new recorded-avatar profile on a GPU machine over SSH and bring it back.

 The video (or an existing one on the remote machine) is processed in a private temporary folder on the
 remote side: recorded_avatar.py fit --pose, using this checkout's recorded_avatar.py and pose_features.py,
 so the remote machine needs no copy of the repo. The finished .npz is copied into your profiles folder,
 where the tray's "Recorded avatar profile" menu finds it. The remote temp folder is deleted afterwards
 unless -KeepRemote is given.

 Remote needs: key-based SSH, a Python with numpy, Pillow, face_alignment (torch; CUDA makes pose fast),
 and ffmpeg either next to that Python (conda env) or on PATH.

 Example (the 3090):
   .\train_profile_remote.ps1 -RemoteHost montjac@10.79.85.35 `
       -RemotePython /home/montjac/miniconda3/envs/mimictalk/bin/python `
       -Source C:\Users\me\AvatarCam_private\recordings\session2.mp4 -Name jake_session2
#>
param(
  [Parameter(Mandatory = $true)] [string]$RemoteHost,
  [Parameter(Mandatory = $true)] [string]$RemotePython,
  [Parameter(Mandatory = $true)] [string]$Name,
  [string]$Source = "",
  [string]$RemoteSource = "",
  [double]$MaxSeconds = 0,
  [string]$ProfilesDir = (Join-Path $env:USERPROFILE "AvatarCam_private\profiles"),
  [switch]$KeepRemote
)
$ErrorActionPreference = "Stop"
if ($Name -notmatch '^[A-Za-z0-9_-]{1,60}$') { throw "-Name may use letters, digits, _ and - only." }
if ([bool]$Source -eq [bool]$RemoteSource) { throw "Give exactly one of -Source (local file) or -RemoteSource (path on the remote)." }
if ($Source -and -not (Test-Path -LiteralPath $Source)) { throw "Source video not found: $Source" }
foreach ($v in @($RemotePython, $RemoteSource)) { if ($v -match "'") { throw "Remote paths may not contain single quotes." } }
$dest = Join-Path $ProfilesDir "$Name.npz"
if (Test-Path -LiteralPath $dest) { throw "A profile with that name already exists: $dest" }
New-Item -ItemType Directory -Force -Path $ProfilesDir | Out-Null
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$opts = @("-o", "BatchMode=yes", "-o", "ConnectTimeout=15")

function Invoke-Remote([string]$cmd) {
  # Remote warnings arrive on stderr; merge them on the remote side so PowerShell does not treat them as errors.
  $ErrorActionPreference = "Continue"
  & ssh @opts $RemoteHost "$cmd 2>&1" | ForEach-Object { Write-Host "  $_" }
  if ($LASTEXITCODE) { throw "Remote step failed (exit $LASTEXITCODE)." }
}

$work = ((& ssh @opts $RemoteHost "umask 077; mktemp -d /tmp/avatarcam-fit.XXXXXX") | Select-Object -Last 1).Trim()
if ($work -notmatch '^/tmp/avatarcam-fit\.[A-Za-z0-9]+$') { throw "Could not create a remote work folder (got '$work')." }
Write-Host "Remote work folder: $work"
try {
  & scp @opts (Join-Path $here "recorded_avatar.py") (Join-Path $here "pose_features.py") "${RemoteHost}:$work/" | Out-Null
  if ($LASTEXITCODE) { throw "Could not copy the fitting code to the remote." }
  if ($Source) {
    $ext = [IO.Path]::GetExtension($Source); if (-not $ext) { $ext = ".mp4" }
    $src = "$work/source$ext"
    Write-Host ("Uploading {0:N0} MB..." -f ((Get-Item -LiteralPath $Source).Length / 1MB))
    & scp @opts $Source "${RemoteHost}:$src" | Out-Null
    if ($LASTEXITCODE) { throw "Upload failed." }
  } else { $src = $RemoteSource }
  $limit = $MaxSeconds.ToString([Globalization.CultureInfo]::InvariantCulture)
  Write-Host "Fitting '$Name' (max seconds: $(if ($MaxSeconds -gt 0) { $limit } else { 'whole recording' }))..."
  $t0 = Get-Date
  Invoke-Remote ("cd '$work' && PATH=""`$(dirname '$RemotePython'):`$PATH"" '$RemotePython' recorded_avatar.py fit '$src' '$work/$Name.npz' --pose --max-seconds $limit")
  Write-Host ("Fit took {0:N0} s. Copying the profile back..." -f ((Get-Date) - $t0).TotalSeconds)
  & scp @opts "${RemoteHost}:$work/$Name.npz" $dest | Out-Null
  if ($LASTEXITCODE -or -not (Test-Path -LiteralPath $dest)) { throw "Could not copy the profile back." }
  Write-Host ("Saved {0} ({1:N1} MB). In the tray: Recorded avatar profile > Refresh list, then pick '{2}'." -f $dest, ((Get-Item -LiteralPath $dest).Length / 1MB), $Name)
}
finally {
  if ($KeepRemote) { Write-Host "Kept remote folder $work" }
  else { & ssh @opts $RemoteHost "rm -r -- '$work'" 2>&1 | Out-Null; Write-Host "Removed remote folder $work" }
}
