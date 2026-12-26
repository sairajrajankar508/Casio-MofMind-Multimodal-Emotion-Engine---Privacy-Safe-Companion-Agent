# Windows equivalent of the Makefile:  .\make.ps1 data triplets train export index serve test
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Targets = @("all"))
$py = if (Test-Path "$PSScriptRoot\.venv\Scripts\python.exe") { "$PSScriptRoot\.venv\Scripts\python.exe" } else { "python" }
Set-Location $PSScriptRoot
function Invoke-Step { & $py @args; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
foreach ($t in $Targets) {
    switch ($t) {
        "all" { & $PSCommandPath download data triplets train export index serve }
        "download" { Invoke-Step scripts/download_data.py }
        "data" { Invoke-Step scripts/make_manuals.py; Invoke-Step -m mofmind.cli data }
        { $_ -in "triplets", "train", "export", "index", "serve" } { Invoke-Step -m mofmind.cli $t }
        "test" { Invoke-Step -m pytest --cov=mofmind --cov-report=term-missing }
        "lint" { Invoke-Step -m ruff check .; Invoke-Step -m ruff format --check .; Invoke-Step -m mypy --strict mofmind/ }
        "experiments" { Invoke-Step scripts/run_experiments.py }
        "reports" { Invoke-Step scripts/run_agent_eval.py; Invoke-Step scripts/benchmark.py; Invoke-Step scripts/make_figures.py }
        default { Write-Error "unknown target $t" }
    }
}
