$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python=Join-Path $PWD '.venv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:YOLO_CONFIG_DIR=Join-Path $PWD 'outputs/v2/ultralytics'
$env:OMP_NUM_THREADS='3'
$env:MKL_NUM_THREADS='3'
$work='outputs/v2'
$argsTrain=@('training/train.py','--data',"$work/datasets/refined_trainval/data.yaml",'--base',"$work/experiments/yolo26m-expanded/weights/best.pt",'--device','cpu','--epochs','2','--batch','2','--imgsz','320','--threads','3','--lr0','0.00025','--freeze','10','--mosaic','0','--close-mosaic','0','--no-cache','--project',"$work/experiments",'--name','yolo26m-refined')
& $python -B -u @argsTrain 2>&1 | Tee-Object -FilePath "$work/yolo26m-refined.log"
if($LASTEXITCODE -ne 0){throw 'Falló la iteración refinada'}
$weights="$work/experiments/yolo26m-refined/weights/best.pt"
& $python -B training/tune_v2_inference.py --weights $weights --data "$work/datasets/original_trainval/data.yaml" --output "$work/evaluations/yolo26m-refined/operating-val.json"
if($LASTEXITCODE -ne 0){throw 'Falló calibración de la variante refinada'}
foreach($run in @(
    @{out='validation'; data='original_trainval'; split='val'},
    @{out='original'; data='comparison_original'; split='test'},
    @{out='difficult'; data='difficult_test'; split='test'}
)){
    & $python -B -u training/evaluate.py --weights $weights --data "$work/datasets/$($run.data)/data.yaml" --split $run.split --imgsz 320 --output "$work/evaluations/yolo26m-refined/$($run.out)"
    if($LASTEXITCODE -ne 0){throw "Falló $($run.out) de la variante refinada"}
}
& $python -B training/report_v2.py