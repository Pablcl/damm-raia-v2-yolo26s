$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python=Join-Path $PWD '.venv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:YOLO_CONFIG_DIR=Join-Path $PWD 'outputs/v2/ultralytics'
$env:OMP_NUM_THREADS='3'
$env:MKL_NUM_THREADS='3'
$work='outputs/v2'
& $python -B -u training/train.py --data "$work/datasets/refined_trainval/data.yaml" --base yolo26s.pt --device cpu --epochs 3 --batch 2 --imgsz 320 --threads 3 --project "$work/experiments" --name yolo26s-speed
if($LASTEXITCODE -ne 0){throw 'Falló entrenamiento alternativo YOLO26s'}
$weights="$work/experiments/yolo26s-speed/weights/best.pt"
& $python -B training/tune_v2_inference.py --weights $weights --data "$work/datasets/original_trainval/data.yaml" --sizes 320 416 --output "$work/evaluations/yolo26s-speed/operating-val.json"
if($LASTEXITCODE -ne 0){throw 'Falló calibración de YOLO26s'}
$grid=(Get-Content "$work/evaluations/yolo26s-speed/operating-val.json" -Raw | ConvertFrom-Json).results
$best=$grid | Sort-Object -Property @{Expression='f1';Descending=$true},mean_ms | Select-Object -First 1
$confidence=$best.confidence.ToString([Globalization.CultureInfo]::InvariantCulture)
$video="$work/system/Worker_loading_crates_onto_pallet_1103f431.mp4"
& $python -B training/benchmark_v2.py --weights $weights --video $video --imgsz "$($best.imgsz)" --confidence $confidence --roi 'outputs/2d10e1bc97454abfb21e1fcd9af30fa5/report.json' --truth 'outputs/refinement_v2/placement_truth.json' --single-scale --output "$work/system/yolo26s-speed-single.json"
if($LASTEXITCODE -ne 0){throw 'Falló prueba de vídeo de YOLO26s'}
foreach($run in @(
    @{out='validation'; data='original_trainval'; split='val'},
    @{out='original'; data='comparison_original'; split='test'},
    @{out='difficult'; data='difficult_test'; split='test'}
)){
    & $python -B training/evaluate.py --weights $weights --data "$work/datasets/$($run.data)/data.yaml" --split $run.split --imgsz 320 --output "$work/evaluations/yolo26s-speed/$($run.out)"
    if($LASTEXITCODE -ne 0){throw "Falló $($run.out) de YOLO26s"}
}
& $python -B training/report_v2.py