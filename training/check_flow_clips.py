"""Compare YOLO26s inventory on new Flow clips with its offline fragment probe."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import trace_turia_v2 as probe
from probe_occlusion_fragment import EventCounter, FragmentProbe, replay

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/v2/flow-new"
SOURCE=Path.home()/"Downloads"/"Videos de prueba DAMM"
ROI=[[.27,.31],[.59,.31],[.68,.74],[.23,.74]]
CASES={
 "retirada":("a61f9c52",{"SKU-003":1},[("removed","SKU-003")]),
 "ocultacion":("20d52459",{"SKU-001":1},[]),
 "turia-unica":("f3f02652",{},[("placed","SKU-002")]),
 "turia-apiladas":("90a46689",{"SKU-002":1},[("placed","SKU-002")]),
}
def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
def main():
    config={}
    for name,(suffix,initial,actions) in CASES.items():
        src=next(SOURCE.glob(f"*{suffix}.mp4"))
        video=OUT/f"{name}.mp4"
        shutil.copyfile(src,video)
        config[name]=dict(source=src.name,sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                          initial=initial,actions=actions,roi=ROI)
    save(OUT/"referencias.json",config)
    results={}
    for name,data in config.items():
        video=OUT/f"{name}.mp4"
        probe.OUT,probe.roi,probe.video=OUT,ROI,video
        probe.trace(name,"models/candidates/yolo26s-campaign.pt",416,False,.25)
        frames=json.loads((OUT/f"{name}.json").read_text(encoding="utf-8"))
        expected=Counter(data["initial"])
        for event,sku in data["actions"]:
            expected[sku]+=1 if event=="placed" else -1
        results[name]={"expected":dict(+expected)}
        for label,cls in (("current",EventCounter),("experimental",FragmentProbe)):
            row=replay(frames,ROI,video,cls,.25)
            stock=Counter()
            for e in row["events"]:
                if e["kind"] in ("placed","removed"):
                    stock[e["sku"]]+=1 if e["kind"]=="placed" else -1
            results[name][label]=dict(inventory=dict(+stock),**row)
        save(OUT/"resultados.json",results)
        print(name,results[name]["expected"],[(k,results[name][k]["inventory"],len(results[name][k]["suppressed"])) for k in ("current","experimental")],flush=True)

if __name__=="__main__":
    main()