param([int]$Workers=4)
$ErrorActionPreference='Stop'
$PackageRoot=$PSScriptRoot
$SipArchive=Join-Path (Split-Path $PackageRoot -Parent) 'SIP_transfer.zip'
if(-not(Test-Path -LiteralPath $SipArchive)){throw 'SIP_transfer.zip must be in the parent data directory.'}
$RunRoot=Join-Path $PackageRoot ('replay_'+(Get-Date -Format yyyyMMdd_HHmmss))
New-Item -ItemType Directory -Path $RunRoot | Out-Null
foreach($folder in 'source','supply_source','archived','code'){Copy-Item -LiteralPath (Join-Path $PackageRoot $folder) -Destination $RunRoot -Recurse}
foreach($name in 'run_publication.py','run_sip.py','run_components.py','collect_update.py','analyze.py','finalize_data.py','decompose.py','make_forecast_reference.py','check_reachability.py','reserved.json','rho_calibration.json','old_routes.csv','old_runs.csv','old_plans.csv','paper_unchanged_hashes.json'){
 Copy-Item -LiteralPath (Join-Path $PackageRoot $name) -Destination $RunRoot
}
foreach($folder in 'ablation','stress'){
 $target=New-Item -Type Directory -Path (Join-Path $RunRoot $folder)
 Get-ChildItem -LiteralPath (Join-Path $PackageRoot $folder) -Filter '*.py' | ForEach-Object {Copy-Item -LiteralPath $_.FullName -Destination $target.FullName}
}
foreach($name in 'test_planning.csv','scheme1_planning.csv','new_planning.csv','planning_pool.csv','frozen_prior_samples.csv','new_samples.csv'){
 Copy-Item -LiteralPath (Join-Path $PackageRoot ('ablation/'+$name)) -Destination (Join-Path $RunRoot 'ablation')
}
Set-Location $RunRoot
$env:PYTHONPATH=(Resolve-Path (Join-Path $PackageRoot '../../gpt/outputs/CLCS_实测飞行参数稳健性/work/deps')).Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:TEMP=$env:TMP=$RunRoot
python -B code/clcs1214_advanced.py --stage 7 --source source --routes old_routes.csv --reserved reserved.json --calibration rho_calibration.json --output holdout --workers $Workers
if($LASTEXITCODE){throw 'holdout failed'}
python -B analyze.py
python -B decompose.py
python -B run_sip.py --zip $SipArchive --out sip
if($LASTEXITCODE){throw 'SIP failed'}
python -B ablation/run.py
if($LASTEXITCODE){throw 'ablation failed'}
python -B run_components.py
Copy-Item -LiteralPath ablation/selected_routes.csv -Destination stress/new_planning.csv
python -B stress/run.py
python -B stress/summarize.py
python -B make_forecast_reference.py
python -B code/clcs1214_forecast_runner.py --phase 2 --source supply_source --routes ablation/selected_routes.csv --reference forecast_reference.csv --gate holdout/COMPLETE.json --output forecast --workers $Workers
if($LASTEXITCODE){throw 'forecast failed'}
python -B code/clcs1214_statistics.py forecast
python -B code/clcs1214_supply_uncertainty.py --source supply_source --routes ablation/selected_routes.csv --gate forecast/COMPLETE.json --output supply --workers $Workers
if($LASTEXITCODE){throw 'supply failed'}
python -B run_publication.py --workers $Workers
if($LASTEXITCODE){throw 'publication failed'}
python -B code/clcs1214_advanced.py --stage 6 --source source --routes ablation/selected_routes.csv --reserved reserved.json --calibration rho_calibration.json --output efficiency --workers $Workers
if($LASTEXITCODE){throw 'efficiency failed'}
python -B check_reachability.py
python -B collect_update.py
if($LASTEXITCODE){throw 'collection failed'}
python -B finalize_data.py
if($LASTEXITCODE){throw 'validation failed'}
Write-Output $RunRoot
