"""Import hand-reviewed crop annotations into a separate YOLO26s training split."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import yaml

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"outputs/v2/datasets"
SOURCE=DATA/"trainval_plus150"
TARGET=DATA/"trainval_yolo26s_targeted"
AUDIT=ROOT/"outputs/v2/audit/yolo26s-targeted"

# Photo coordinates read from the 600x400 review grids. Box encloses visible
# faces of one crate. Crops exclude pallet racks with ambiguous background crates.
MANUAL={
 "agent03_mix_p2_p3_0001":((76,19,516,380),[(0,100,29,249,185),(1,218,49,366,199),(1,337,61,484,232),(1,91,173,207,285),(0,198,181,321,304),(0,311,194,473,326)]),
 "agent02_same_p1_0017":((146,50,536,380),[(1,215,59,324,113),(1,185,104,309,207),(1,189,194,307,292),(1,199,250,302,325),(1,345,77,446,133),(1,311,116,442,254),(1,319,222,429,310),(1,326,279,416,354)]),
 "agent02_same_p2_0017":((100,55,477,369),[(0,161,75,252,131),(0,165,116,282,260),(0,170,235,283,331),(0,279,63,374,117),(0,286,102,414,237),(0,293,213,408,300)]),
 "realistic_019":((138,0,500,394),[(2,259,0,415,190),(2,195,94,305,257),(2,296,145,407,256),(2,201,245,301,302),(2,298,246,403,302)]),
 "realistic_011":((166,34,467,355),[(2,234,41,349,155),(2,181,120,286,283),(2,313,107,418,259)]),
 "agent05_occlusion_0019":((129,32,545,397),[(2,238,33,349,151),(0,153,119,327,320)]),
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    rows=json.loads((SOURCE/"split_manifest.json").read_text())
    refs={r["filename"]:r for r in json.loads((ROOT/"outputs/dataset_v1_source/source_integrity.json").read_text())}
    held={r["group"] for n in ("comparison_original","difficult_test") for r in json.loads((DATA/n/"split_manifest.json").read_text()) if r["split"]=="test"}
    used={r["group"] for r in rows}|held
    previews=AUDIT/"previews"
    previews.mkdir(exist_ok=True)
    shutil.copytree(SOURCE,TARGET,ignore=shutil.ignore_patterns("*.cache","qa"))
    added=[]
    for stem,(crop,boxes) in MANUAL.items():
        name=stem+".png"
        group=refs[name]["group"]
        assert group not in used
        used.add(group)
        path=ROOT/"dataset"/name
        assert sha(path)==refs[name]["sha256"]
        im=cv2.imread(str(path))
        scale=[im.shape[1]/600,im.shape[0]/400]
        x1,y1,x2,y2=crop
        ix1,iy1,ix2,iy2=(round(x1*scale[0]),round(y1*scale[1]),round(x2*scale[0]),round(y2*scale[1]))
        im=im[iy1:iy2,ix1:ix2]
        png=TARGET/"images/train"/f"target_{name}"
        txt=TARGET/"labels/train"/f"target_{stem}.txt"
        if not cv2.imwrite(str(png),im):
            raise OSError(png)
        lines=[]
        for cls,a,b,c,d in boxes:
            a,b,c,d=(max(a,x1),max(b,y1),min(c,x2),min(d,y2))
            assert 0<=cls<=2 and x1<=a<c<=x2 and y1<=b<d<=y2
            lines.append(f"{cls} {(a+c-2*x1)/(2*(x2-x1)):.8f} {(b+d-2*y1)/(2*(y2-y1)):.8f} {(c-a)/(x2-x1):.8f} {(d-b)/(y2-y1):.8f}")
        assert len(set(lines))==len(boxes)
        txt.write_text("\n".join(lines)+"\n",encoding="utf-8")
        for line in lines:
            cls,x,y,w,h=map(float,line.split())
            height,width=im.shape[:2]
            cv2.rectangle(im,(round((x-w/2)*width),round((y-h/2)*height)),(round((x+w/2)*width),round((y+h/2)*height)),
                          [(22,56,255),(255,170,28),(41,227,251)][int(cls)],3)
        if not cv2.imwrite(str(previews/f"{stem}.jpg"),im):
            raise OSError(stem)
        added.append(dict(filename=png.name,parent=name,group=group,split="train",annotation="manual_visible_box_crop",
                          crop_review_pixels=crop,sha256=sha(png),label_sha256=sha(txt),boxes=len(boxes)))
    settings=yaml.safe_load((SOURCE/"data.yaml").read_text())
    settings["path"]=str(TARGET)
    (TARGET/"data.yaml").write_text(yaml.safe_dump(settings),encoding="utf-8")
    (TARGET/"split_manifest.json").write_text(json.dumps(rows+added,indent=2),encoding="utf-8")
    (AUDIT/"new_groups.json").write_text(json.dumps(added,indent=2),encoding="utf-8")
    print("New distinct groups",len(added),"boxes",sum(r["boxes"] for r in added),"train",sum(r["split"]=="train" for r in rows+added))

if __name__=="__main__":
    main()