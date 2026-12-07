"""Build an isolated training subset for localization on stacked crates."""
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import yaml

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"outputs/v2/datasets"
SRC=DATA/"refined_trainval"
DST=DATA/"stack_localization_trainval"
rng=random.Random(44)

def main():
    if DST.exists():
        raise FileExistsError(DST)
    rows=json.loads((SRC/"split_manifest.json").read_text())
    held={r["group"] for n in ("comparison_original","difficult_test") for r in json.loads((DATA/n/"split_manifest.json").read_text()) if r["split"]=="test"}
    train=[r for r in rows if r["split"]=="train" and "parent" not in r]
    rng.shuffle(train)
    def count(r):
        file=SRC/"labels/train"/Path(r["filename"]).with_suffix(".txt")
        return Counter(int(line.split()[0]) for line in file.read_text().splitlines())
    by_id={r["filename"]:count(r) for r in train}
    def classes(r):
        return by_id[r["filename"]]
    stacked=[r for r in train if classes(r)[1] and sum(classes(r).values())>=3 and
             (r.get("annotation")=="visual_manual" or any(term in r["filename"] for term in ("occlusion","mix","difficult","realistic")))]
    selection=stacked[:28]
    chosen={r["filename"] for r in selection}
    for cls in (0,1,2):
        subset=[r for r in train if r["filename"] not in chosen and classes(r)[cls]]
        for r in subset[:16]:
            selection.append(r)
            chosen.add(r["filename"])
    selection.extend([r for r in train if not classes(r)])
    val=[r for r in rows if r["split"]=="val"]
    assert {r["group"] for r in selection}.isdisjoint(held|{r["group"] for r in val})
    for r in selection+val:
        for folder,file in (("images",r["filename"]),("labels",Path(r["filename"]).with_suffix(".txt").name)):
            relative=Path(folder)/r["split"]/file
            dest=DST/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(SRC/relative,dest)
    config=yaml.safe_load((SRC/"data.yaml").read_text())
    config["path"]=str(DST)
    (DST/"data.yaml").write_text(yaml.safe_dump(config),encoding="utf-8")
    (DST/"split_manifest.json").write_text(json.dumps(selection+val,indent=2),encoding="utf-8")
    print("train",len(selection),"TURIA mixed priority",min(28,len(stacked)),"val",len(val),"counts",sum((classes(r) for r in selection),Counter()))

if __name__=="__main__":
    main()