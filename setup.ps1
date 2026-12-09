$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
if (Get-Command python -ErrorAction SilentlyContinue) {
  python setup.py @args
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
  py -3 setup.py @args
} else {
  Write-Host "Installing uv + managed Python 3.12..."
  irm https://astral.sh/uv/install.ps1 | iex
  $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
  uv python install 3.12
  $py = uv python find 3.12
  & $py setup.py @args
}
