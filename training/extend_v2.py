"""Produce a new training iteration while keeping existing splits frozen."""
from pathlib import Path
import json
import shutil
import yaml

from import_review_v2 import OUT, ROOT, sha, validate_boxes

def main():
    source=OUT/"datasets/recovery_trainval"
    target=OUT/"datasets/refined_trainval"
    rows=json.loads((source/"split_manifest.json").read_text())
    original=json.loads((ROOT/"outputs/dataset_v1/split_manifest.json").read_text())
    heldout=json.loads((OUT/"datasets/difficult_test/split_manifest.json").read_text())
    signatures=json.loads((ROOT/"outputs/dataset_v1_source/source_integrity.json").read_text())
    groups={r["filename"]:r["group"] for r in signatures}
    occupied={r["group"] for r in rows+original+heldout}
    staged=[]
    for bundle in sorted((OUT/"audit/next_iteration").iterdir()):
        for name,review in json.loads((bundle/"review.json").read_text(encoding="utf-8")).items():
            if "boxes" not in review:
                continue
            group=groups[name]
            if group in occupied:
                raise ValueError(f"{name}: grupo ya presente o reservado")
            occupied.add(group)
            image=ROOT/"dataset"/name
            label=bundle/"labels"/Path(name).with_suffix(".txt")
            if validate_boxes(label)!=review["boxes"]:
                raise ValueError(f"{name}: recuento no coincide")
            staged.append((image,label))
            rows.append(dict(filename=name,group=group,split="train",sha256=sha(image),
                label_sha256=sha(label),annotation="visual_manual",**review))
    shutil.copytree(source,target,ignore=shutil.ignore_patterns("*.cache"))
    for image,label in staged:
        shutil.copyfile(image,target/"images/train"/image.name)
        shutil.copyfile(label,target/"labels/train"/label.name)
    config=yaml.safe_load((target/"data.yaml").read_text())
    config["path"]=str(target)
    (target/"data.yaml").write_text(yaml.safe_dump(config),encoding="utf-8")
    (target/"split_manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(f"Added {len(staged)} isolated visual annotations")

if __name__=="__main__":
    main()