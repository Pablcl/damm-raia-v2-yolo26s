[CmdletBinding()]
param([string]$ExpandedWeights = 'outputs/v2/experiments/yolo26m-expanded/weights/best.pt')
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = Join-Path $PWD '.venv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:YOLO_CONFIG_DIR = Join-Path $PWD 'outputs/v2/ultralytics'
$video = 'outputs/v2/system/Worker_loading_crates_onto_pallet_1103f431.mp4'
$roi = 'outputs/2d10e1bc97454abfb21e1fcd9af30fa5/report.json'
$truth = 'outputs/refinement_v2/placement_truth.json'
$common = @('--video',$video,'--roi',$roi,'--truth',$truth)
function Invoke-Check([string]$Name,[string[]]$Arguments){
    & $python -B -u training/benchmark_v2.py @common @Arguments --output "outputs/v2/system/$Name.json"
    if($LASTEXITCODE -ne 0){throw "Falló $Name"}
}
Invoke-Check 'baseline-512-dual' @('--weights','models/best_v1.pt','--imgsz','512')
Invoke-Check 'candidate-original-320-dual' @('--weights','models/candidates/yolo26m-original.pt','--imgsz','320','--confidence','0.25')
& $python -B -u training/tune_v2_inference.py --weights $ExpandedWeights --data outputs/v2/datasets/original_trainval/data.yaml --output outputs/v2/evaluations/yolo26m-expanded/operating-val.json
if($LASTEXITCODE -ne 0){throw 'Falló calibración de inferencia del ampliado'}
$grid=(Get-Content 'outputs/v2/evaluations/yolo26m-expanded/operating-val.json' -Raw | ConvertFrom-Json).results
$best=$grid | Sort-Object -Property @{Expression='f1';Descending=$true},mean_ms | Select-Object -First 1
$params=@('--weights',$ExpandedWeights,'--imgsz',"$($best.imgsz)",'--confidence',$best.confidence.ToString([Globalization.CultureInfo]::InvariantCulture))
Invoke-Check 'candidate-expanded-dual' $params
Invoke-Check 'candidate-expanded-single' ($params+@('--single-scale'))