"""Compare confidence and resolution on validation, before touching test."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
import yaml

THRESHOLDS = (.25, .35, .50, .65)

def read_truth(file):
    rows = torch.tensor([list(map(float, s.split())) for s in file.read_text().splitlines()]).reshape(-1,5)
    return rows[:,0].int(), torch.cat((rows[:,1:3]-rows[:,3:5]/2,rows[:,1:3]+rows[:,3:5]/2),1)

def classify(result, truth, threshold):
    classes, boxes = truth
    preds = sorted((p for p in result.boxes if p.conf.item() >= threshold), key=lambda p:p.conf.item(),reverse=True)
    stats = Counter()
    used = set()
    for prediction in preds:
        sku = int(prediction.cls.item())
        overlaps = box_iou(prediction.xyxyn.cpu(),boxes)[0].tolist()
        match = max((i for i in range(len(classes)) if int(classes[i])==sku and i not in used and overlaps[i]>=.5),
                    key=lambda i:overlaps[i],default=None)
        if match is not None:
            stats["tp"] += 1
            used.add(match)
            continue
        stats["fp"] += 1
        if any(value>=.5 and int(classes[i])==sku for i,value in enumerate(overlaps)):
            stats["duplicates"] += 1
        elif any(value>=.5 and int(classes[i])!=sku for i,value in enumerate(overlaps)):
            stats["class_errors"] += 1
        elif any(.1<=value<.5 and int(classes[i])==sku for i,value in enumerate(overlaps)):
            stats["localization_errors"] += 1
        else:
            stats["background_errors"] += 1
    stats["fn"] = len(classes)-len(used)
    return stats

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--sizes",type=int,nargs="+",default=[320,416,512])
    parser.add_argument("--nms-iou", type=float, help="Test the one-to-many head with this NMS IoU.")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Usa una ruta de salida nueva.")
    if args.nms_iou is not None and not 0 < args.nms_iou <= 1:
        parser.error("--nms-iou debe estar en (0, 1].")
    settings=yaml.safe_load(args.data.read_text(encoding="utf-8"))
    dataset=Path(settings["path"])
    folder=dataset/settings["val"]
    files=sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png"))
    assert files and all(p.parent==folder for p in files)
    torch.set_num_threads(3)
    model=YOLO(str(args.weights))
    inference = {} if args.nms_iou is None else dict(nms=True, iou=args.nms_iou)
    results=[]
    for size in args.sizes:
        totals={t:Counter() for t in THRESHOLDS}
        details={t:[] for t in THRESHOLDS}
        durations=[]
        for i,file in enumerate(files):
            truth=read_truth(dataset/"labels/val"/file.with_suffix(".txt").name)
            start=time.perf_counter()
            result=model.predict(str(file),imgsz=size,conf=min(THRESHOLDS),device="cpu",verbose=False,**inference)[0]
            if i:
                durations.append(time.perf_counter()-start)
            for threshold in THRESHOLDS:
                errors=classify(result,truth,threshold)
                totals[threshold].update(errors)
                if errors["fn"] or errors["fp"]:
                    details[threshold].append(dict(file=file.name,**errors))
        for t,stats in totals.items():
            p=stats["tp"]/max(1,stats["tp"]+stats["fp"])
            r=stats["tp"]/max(1,stats["tp"]+stats["fn"])
            results.append(dict(imgsz=size,confidence=t,precision=p,recall=r,f1=2*p*r/max(1e-9,p+r),
                                mean_ms=1000*sum(durations)/max(1,len(durations)), counts=dict(stats), errors=details[t]))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    end_to_end = bool(model.predictor.model.end2end)
    if args.nms_iou is not None and end_to_end:
        raise RuntimeError("El backend no activó la rama con NMS.")
    args.output.write_text(json.dumps(dict(weights=str(args.weights),partition="val",images=len(files),
                                           end_to_end=end_to_end,nms_iou=args.nms_iou,results=results),
                                      indent=2),encoding="utf-8")
    print([{k:v for k,v in row.items() if k not in ("counts","errors")} for row in results])

if __name__=="__main__":
    main()
