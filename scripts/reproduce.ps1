$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
python -m pip install -r requirements.txt
python gen_tasks.py --out . --seed 2026 --train 200 --val 200 --test 200
python train_router.py
python verify_mechanisms.py
python run_experiment.py --root . --seeds 7,17,27,37,47 --budget 160
python make_figures.py
python make_report.py
Write-Host "Reproduction complete. See results/, figures/, and REPORT_EVIDENCE.md"
