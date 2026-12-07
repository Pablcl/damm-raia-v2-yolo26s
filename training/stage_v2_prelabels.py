"""Stage non-authoritative prelabels for the remaining human visual review."""
import csv
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/v2/audit/pending_prelabels"
def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    (OUT/"labels_proposed").mkdir(parents=True)
    (OUT/"sheets").mkdir()
    with (OUT.parent/"inventory.csv").open(encoding="utf-8-sig",newline="") as stream:
        pending=[r for r in csv.DictReader(stream) if r["v2_status"]=="pending"]
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model=YOLO(str(ROOT/"models/best_v1.pt"))
    colors=[(76,76,237),(250,165,40),(35,222,228)]
    tiles=[]
    results=[]
    for row in pending:
        f=ROOT/"dataset"/row["file"]
        image=cv2.imread(str(f))
        pred=model.predict(image,device="cpu",imgsz=512,conf=.25,verbose=False)[0]
        label=OUT/"labels_proposed"/f.with_suffix(".txt").name
        lines=[]
        for box in pred.boxes:
            cls=int(box.cls.item())
            x,y,w,h=box.xywhn[0].tolist()
            lines.append(f"{cls} {x:.7f} {y:.7f} {w:.7f} {h:.7f}")
        label.write_text("\n".join(lines)+("\n" if lines else ""),encoding="utf-8")
        results.append(dict(file=f.name,group=row["group"],proposed=len(lines),status="pending_visual_review"))
        thumb=cv2.resize(image,(335,224))
        for box in pred.boxes:
            x1,y1,x2,y2=box.xyxyn[0].tolist()
            cls=int(box.cls.item())
            cv2.rectangle(thumb,(round(335*x1),round(224*y1)),(round(335*x2),round(224*y2)),colors[cls],2)
        tile=np.zeros((250,335,3),np.uint8)
        tile[:224]=thumb
        cv2.putText(tile,f.stem,(5,242),cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),1,cv2.LINE_AA)
        tiles.append(tile)
        if len(tiles)==12:
            idx=len(results)//12
            cv2.imwrite(str(OUT/"sheets"/f"pending-{idx:02d}.jpg"),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,12,3)]))
            tiles=[]
    if tiles:
        tiles += [np.zeros((250,335,3),np.uint8)]*(12-len(tiles))
        idx=len(results)//12+1
        cv2.imwrite(str(OUT/"sheets"/f"pending-{idx:02d}.jpg"),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,12,3)]))
    with (OUT/"index.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=("file","group","proposed","status"))
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(results)} propuestas pendientes. Ningún ejemplo se ha incorporado al entrenamiento.")
if __name__=="__main__":
    main()