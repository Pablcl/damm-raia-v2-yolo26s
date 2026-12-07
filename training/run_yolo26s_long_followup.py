"""Validation, targeted refinement and end-to-end YOLO26s evaluation."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path("outputs/v2")
MAIN="yolo26s-plus150-main"
TARGET="yolo26s-plus150-targeted"

def run(*args):
    subprocess.run([sys.executable,"-B","-u",*map(str,args)],check=True)

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def weights(name):
    return ROOT/"experiments"/name/"weights/best.pt"

def tune(name):
    out=ROOT/"evaluations"/name/"operating-val.json"
    run("training/tune_v2_inference.py","--weights",weights(name),"--data",
        ROOT/"datasets/original_trainval/data.yaml","--output",out)
    return read(out)["results"]

def test_video(name,setting):
    size,conf=setting["imgsz"],setting["confidence"]
    tag=f"{name}-{size}-c{int(conf*100):02d}"
    path_a=ROOT/"system"/f"{tag}.json"
    path_b=ROOT/"system"/f"{tag}-second.json"
    core=("training/benchmark_v2.py","--weights",weights(name),"--imgsz",size,
          "--confidence",conf,"--single-scale")
    run(*core,"--video",ROOT/"system/Worker_loading_crates_onto_pallet_1103f431.mp4",
        "--roi","outputs/2d10e1bc97454abfb21e1fcd9af30fa5/report.json",
        "--truth","outputs/refinement_v2/placement_truth.json","--output",path_a)
    run(*core,"--video","outputs/uploads/00dc4a379f944d62bc6f20a18814ecbc.mp4","--output",path_b)
    a,b=read(path_a),read(path_b)
    early=sum(e["kind"]=="placed" and e["sku"]=="SKU-002" and e["time"]<6
              for e in b["verification"]["events"])
    return dict(name=name,tag=tag,imgsz=size,confidence=conf,val_f1=setting["f1"],
                video_fps=a["fps"],video_missed=a["event_metrics"]["missed_placements"]+a["event_metrics"]["missed_removals"],
                video_extra=a["event_metrics"]["extra_events"],video_alerts=a["verification"]["active_alerts"],
                video_result=a["verification"]["result"],early_turia_count=early,
                second_damm=b["verification"]["inventory"].get("SKU-001",0))

def main():
    grid_main=tune(MAIN)
    run("training/train.py","--data",ROOT/"datasets/trainval_yolo26s_targeted/data.yaml","--base",weights(MAIN),
        "--device","cpu","--epochs",5,"--batch",3,"--imgsz",416,"--threads",3,"--patience",3,
        "--lr0",.00008,"--freeze",10,"--warmup-epochs",0,"--mosaic",0,"--close-mosaic",0,
        "--hsv-s",.35,"--hsv-v",.25,"--translate",.05,"--scale",.2,"--no-cache",
        "--project",ROOT/"experiments","--name",TARGET)
    grid_targeted=tune(TARGET)
    decisions=[]
    for name,grid in ((MAIN,grid_main),(TARGET,grid_targeted)):
        best=min(grid,key=lambda x:(-x["f1"],x["mean_ms"]))
        alternatives=[x for x in grid if x["imgsz"]==best["imgsz"] and
                      x["confidence"]>best["confidence"] and x["f1"]>=best["f1"]-.025]
        decisions.append(test_video(name,best))
        if alternatives:
            decisions.append(test_video(name,max(alternatives,key=lambda x:(x["precision"],x["f1"]))))
    rank=sorted(decisions,key=lambda x:(x["video_missed"]+x["video_extra"]+abs(x["early_turia_count"]-1)+abs(x["second_damm"]-1),
                                        x["video_alerts"],-x["val_f1"],-x["video_fps"]))
    winner=rank[0]
    (ROOT/"yolo26s-selection.json").write_text(json.dumps(dict(
        decision_basis="Validation and two previously used development videos only",
        selection=winner,settings=rank),indent=2),encoding="utf-8")
    for out,data,split in (("validation","original_trainval","val"),
                           ("original","comparison_original","test"),
                           ("difficult","difficult_test","test")):
        run("training/evaluate.py","--weights",weights(winner["name"]),"--data",
            ROOT/"datasets"/data/"data.yaml","--split",split,"--imgsz",winner["imgsz"],
            "--output",ROOT/"evaluations"/winner["name"]/out)
    audit=ROOT/"audit/yolo26s-targeted"
    truth=read(audit/"tercer-clip-truth.json")
    import hashlib
    assert hashlib.sha256(Path(truth["source"]).read_bytes()).hexdigest()==truth["sha256"]
    for tag,checkpoint,size,conf,single in (
        ("winner",weights(winner["name"]),winner["imgsz"],winner["confidence"],True),
        ("yolo11n",Path("models/best_v1.pt"),512,.5,False),
        ("yolo26m",Path("models/candidates/yolo26m-plus150.pt"),416,.5,True),
    ):
        args=["training/benchmark_v2.py","--weights",checkpoint,"--video",truth["source"],
              "--roi",audit/"tercer-clip-roi.json","--order",audit/"tercer-clip-order.json",
              "--truth",audit/"tercer-clip-truth.json","--imgsz",size,"--confidence",conf,
              "--output",ROOT/"system"/f"yolo26s-third-{tag}.json"]
        if single:
            args.append("--single-scale")
        run(*args)
    print("Selected:",winner,flush=True)

if __name__=="__main__":
    main()