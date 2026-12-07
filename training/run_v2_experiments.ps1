[CmdletBinding()]
param([switch]$EvaluateOnly)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = Join-Path $PWD '.venv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:YOLO_CONFIG_DIR = Join-Path $PWD 'outputs/v2/ultralytics'
$env:OMP_NUM_THREADS = '3'
$env:MKL_NUM_THREADS = '3'
$work = 'outputs/v2'
$experiments = "$work/experiments"
$dataset = "$work/datasets/recovery_trainval/data.yaml"
function Invoke-Experiment {
    param([string]$Log, [string[]]$Arguments)
    & $python -u @Arguments 2>&1 | Tee-Object -FilePath "$work/$Log.log"
    if ($LASTEXITCODE -ne 0) { throw "Falló $Log (código $LASTEXITCODE)" }
}
if (-not $EvaluateOnly) {
    Invoke-Experiment 'yolo11n-original-control' @('training/train.py','--data',"$work/datasets/original_trainval/data.yaml",'--base','yolo11n.pt','--device','cpu','--epochs','6','--batch','2','--imgsz','320','--threads','3','--project',$experiments,'--name','yolo11n-original-control')
    Invoke-Experiment 'yolo11n-expanded' @('training/train.py','--data',$dataset,'--base','yolo11n.pt','--device','cpu','--epochs','6','--batch','2','--imgsz','320','--threads','3','--project',$experiments,'--name','yolo11n-expanded')
    Invoke-Experiment 'yolo26m-expanded' @('training/train.py','--data',$dataset,'--base','yolo26m.pt','--device','cpu','--epochs','6','--batch','2','--imgsz','320','--threads','3','--project',$experiments,'--name','yolo26m-expanded')
}
$candidates = [ordered]@{
    'yolo11n-original' = 'models/best_v1.pt'
    'yolo11n-original-control' = "$experiments/yolo11n-original-control/weights/best.pt"
    'yolo26m-original' = "$experiments/yolo26m-original/weights/best.pt"
    'yolo11n-expanded' = "$experiments/yolo11n-expanded/weights/best.pt"
    'yolo26m-expanded' = "$experiments/yolo26m-expanded/weights/best.pt"
}
foreach ($candidate in $candidates.Keys) {
    $subdir = "$work/evaluations/$candidate"
    $weights = $candidates[$candidate]
    Invoke-Experiment "validation-$candidate" @('training/evaluate.py','--weights',$weights,'--data',"$work/datasets/original_trainval/data.yaml",'--split','val','--imgsz','320','--output',"$subdir/validation")
}
foreach ($candidate in $candidates.Keys) {
    $subdir = "$work/evaluations/$candidate"
    $weights = $candidates[$candidate]
    Invoke-Experiment "test-original-$candidate" @('training/evaluate.py','--weights',$weights,'--data',"$work/datasets/comparison_original/data.yaml",'--split','test','--imgsz','320','--output',"$subdir/original")
    Invoke-Experiment "test-difficult-$candidate" @('training/evaluate.py','--weights',$weights,'--data',"$work/datasets/difficult_test/data.yaml",'--split','test','--imgsz','320','--output',"$subdir/difficult")
}