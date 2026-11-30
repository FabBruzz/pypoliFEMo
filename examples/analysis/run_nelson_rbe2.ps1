$ErrorActionPreference = 'Stop'
$env:PYVISTA_OFF_SCREEN = 'true'
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot '.matplotlib-cache'
python (Join-Path $PSScriptRoot 'nelson_rbe2_analyses.py') @args
