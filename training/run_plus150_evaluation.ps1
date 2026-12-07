$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python=Join-Path $PWD '.venv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:YOLO_CONFIG_DIR=Join-Path $PWD 'outputs/v2/ultralytics'
$env:OMP_NUM_THREADS='3'
$env:MKL_NUM_THREADS='3'
$root='outputs/v2'
$weights="$root/experiments/yolo26m-plus150/weights/best.pt"
$val="$root/evaluations/yolo26m-plus150/operating-val.json"
function Invoke-Python([string[]]$PythonArguments) {
    & $python -B -u @PythonArguments
    if($LASTEXITCODE -ne 0){throw "Falló $($PythonArguments[0])"}
}
Invoke-Python @('training/tune_v2_inference.py','--weights',$weights,'--data',"$root/datasets/original_trainval/data.yaml",'--output',$val)
$grid=(Get-Content $val -Raw | ConvertFrom-Json).results
$best=$grid | Sort-Object -Property @{Expression='f1';Descending=$true},mean_ms | Select-Object -First 1
$confidence=$best.confidence.ToString([Globalization.CultureInfo]::InvariantCulture)
foreach($entry in @(
    @{out='validation'; data='original_trainval'; split='val'},
    @{out='original'; data='comparison_original'; split='test'},
    @{out='difficult'; data='difficult_test'; split='test'}
)){
    Invoke-Python @('training/evaluate.py','--weights',$weights,'--data',"$root/datasets/$($entry.data)/data.yaml",'--split',$entry.split,'--imgsz','320','--output',"$root/evaluations/yolo26m-plus150/$($entry.out)")
}
$common=@('training/benchmark_v2.py','--weights',$weights,'--video',"$root/system/Worker_loading_crates_onto_pallet_1103f431.mp4",'--roi','outputs/2d10e1bc97454abfb21e1fcd9af30fa5/report.json','--truth','outputs/refinement_v2/placement_truth.json','--imgsz',"$($best.imgsz)",'--confidence',$confidence)
Invoke-Python ($common+@('--single-scale','--output',"$root/system/candidate-plus150-single.json"))
Invoke-Python ($common+@('--output',"$root/system/candidate-plus150-dual.json"))
Invoke-Python @('training/report_v2.py')