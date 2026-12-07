"""Build a reproducible 150-pair train-only lot from reviewed V2 scenes."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/v2/datasets"
SOURCE = DATA / "refined_trainval"
TARGET = DATA / "trainval_plus150"
PLAN = {"occlusion": 40, "lighting": 30, "video": 25, "reframe": 25, "negative": 20, "control": 10}
REVIEWED_PERSPECTIVE = frozenset(('agent05_occlusion_0001.png', 'realistic_013.png', 'agent03_mix_p1_p2_0007.png', 'realistic_007.png', 'agent01_individual_p3_0002.png', 'img_002.png', 'agent02_same_p2_0006.png', 'agent01_negative_0004.png', 'realistic_030.png', 'agent01_individual_p1_0001.png', 'agent01_negative_0003.png', 'agent04_difficult_low_0012.png', 'agent02_same_p3_0006.png', 'img_020.png', 'realistic_026.png', 'agent02_same_p1_0001.png', 'img_033.png', 'img_004.png', 'agent01_individual_p1_0004.png', 'realistic_049.png', 'agent04_difficult_low_0016.png', 'agent02_same_p2_0013.png', 'img_031.png', 'agent01_individual_p3_0005.png', 'agent04_difficult_low_0015.png', 'agent03_mix_p1_p2_p3_0003.png', 'agent05_occlusion_0014.png', 'realistic_034.png', 'agent03_mix_p2_p3_0006.png', 'agent05_picking_place_0001.png', 'realistic_024.png', 'agent05_occlusion_0029.png', 'agent01_negative_0002.png', 'realistic_005.png', 'img_011.png', 'agent02_same_p1_0013.png', 'img_038.png', 'single_cacaolat_004.png', 'agent01_individual_p3_0004.png', 'agent02_same_p3_0004.png', 'agent04_difficult_medium_0003.png', 'realistic_020.png', 'agent02_same_p2_0002.png', 'single_cacaolat_001.png', 'img_024.png', 'agent04_difficult_low_0005.png', 'agent01_individual_p1_0005.png', 'realistic_028.png', 'agent03_mix_p1_p2_0003.png', 'single_turia_005.png', 'realistic_010.png', 'agent02_same_p2_0009.png', 'agent02_same_p1_0004.png', 'agent01_individual_p2_0005.png', 'realistic_004.png', 'agent02_same_p2_0015.png', 'agent03_mix_p1_p3_0006.png', 'agent02_same_p1_0002.png', 'realistic_002.png', 'single_damm_005.png', 'realistic_046.png', 'realistic_043.png', 'agent02_same_p2_0005.png', 'realistic_006.png', 'realistic_014.png', 'agent02_same_p1_0009.png', 'img_021.png', 'agent03_mix_p1_p3_0004.png', 'img_048.png', 'img_050.png', 'single_cacaolat_005.png', 'agent02_same_p3_0005.png', 'agent02_same_p2_0001.png', 'agent02_same_p2_0003.png', 'agent02_same_p2_0007.png', 'agent02_same_p2_0008.png', 'agent02_same_p3_0002.png', 'agent02_same_p3_0003.png', 'agent02_same_p3_0007.png', 'agent03_mix_p1_p2_0005.png', 'agent03_mix_p1_p2_0006.png', 'agent04_difficult_low_0009.png', 'agent04_difficult_low_0022.png', 'agent05_occlusion_0002.png', 'agent05_occlusion_0009.png', 'img_005.png', 'img_009.png', 'img_013.png', 'img_017.png', 'agent02_same_p1_0007.png', 'agent02_same_p3_0010.png', 'agent02_same_p3_0014.png', 'agent02_same_p3_0017.png', 'img_006.png', 'img_022.png', 'img_026.png', 'img_039.png', 'img_041.png', 'img_042.png', 'img_044.png', 'img_046.png'))
COLORS = [(75, 75, 239), (255, 175, 36), (32, 225, 251)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_labels(path):
    return [tuple(map(float, line.split())) for line in path.read_text().splitlines()]


def pixel_boxes(rows, side):
    for cls, x, y, w, h in rows:
        yield int(cls), np.array([(x-w/2)*side, (y-h/2)*side, (x+w/2)*side, (y+h/2)*side])


def render(image, labels, kind, rng):
    n = 896
    h, w = image.shape[:2]
    base = min(n / w, n / h)
    width, height = round(w * base), round(h * base)
    x, y = 0, 0
    canvas = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    angle = float(rng.uniform(-7, 7) if kind == "reframe" else rng.uniform(-3, 3))
    zoom = float(rng.uniform(1.12, 1.23) if kind == "reframe" else rng.uniform(1.05, 1.12))
    shift = rng.uniform(-.045, .045, 2) * n if kind == "reframe" else rng.uniform(-.022, .022, 2) * n
    matrix = cv2.getRotationMatrix2D((width/2, height/2), angle, zoom)
    matrix[:, 2] += shift
    parameters = dict(angle=angle, zoom=zoom, shift=shift.tolist())
    result = cv2.warpAffine(canvas, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    adjusted = []
    for cls, cx, cy, bw, bh in labels:
        a, b = x + (cx-bw/2)*width, y + (cy-bh/2)*height
        c, d = x + (cx+bw/2)*width, y + (cy+bh/2)*height
        corners = np.array([[a,b],[c,b],[c,d],[a,d]], dtype=np.float64)
        transformed = corners @ matrix[:, :2].T + matrix[:, 2]
        lo, hi = transformed.min(axis=0), transformed.max(axis=0)
        if np.any(hi <= 0) or np.any(lo >= [width, height]):
            continue
        lo, hi = np.clip(lo, 0, [width, height]), np.clip(hi, 0, [width, height])
        if np.any(hi-lo < 5):
            return None, None, {}
        adjusted.append((int(cls), *((hi+lo)/2/[width,height]), *((hi-lo)/[width,height])))
    if labels and len(adjusted) != len(labels):
        return None, None, {}
    if kind in ("lighting", "negative", "occlusion"):
        exposure = float(rng.uniform(.60, 1.32) if kind != "occlusion" else rng.uniform(.81, 1.15))
        temperature = float(rng.uniform(-.19, .19))
        slope = float(rng.uniform(-.30, .30))
        orientation = int(rng.integers(2))
        field = np.linspace(1-slope, 1+slope, width if orientation else height)
        field = field[None, :, None] if orientation else field[:, None, None]
        stats = np.array([1-temperature, 1, 1+temperature]) * exposure
        result = np.clip(result.astype(np.float32) * field * stats, 0, 255).astype(np.uint8)
        parameters.update(exposure=exposure, temperature=temperature, light_gradient=slope, gradient_axis=orientation)
    if kind == "video":
        resolution = int(rng.integers(230, 475))
        quality = int(rng.integers(26, 62))
        size = int(rng.choice([3,5,7,9]))
        kernel = np.eye(size, dtype=np.float32) / size
        result = cv2.filter2D(result, -1, kernel)
        small = cv2.resize(result, (round(width*resolution/n), round(height*resolution/n)), interpolation=cv2.INTER_AREA)
        noise = rng.normal(0, 2.5, (*small.shape[:2], 1))
        small = np.clip(small + noise, 0, 255).astype(np.uint8)
        ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise OSError("JPEG degradation failed")
        result = cv2.resize(cv2.imdecode(data, cv2.IMREAD_COLOR), (width,height), interpolation=cv2.INTER_LINEAR)
        parameters.update(intermediate_resolution=resolution, jpeg_quality=quality, motion_kernel=size)
    return result, adjusted, parameters


def tile(image, labels, title):
    thumb = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    for cls, (a,b,c,d) in pixel_boxes(labels, 256):
        cv2.rectangle(thumb,(round(a),round(b)),(round(c),round(d)),COLORS[cls],2)
    thumb = cv2.copyMakeBorder(thumb, 0, 22, 0, 0, cv2.BORDER_CONSTANT, value=(25,25,25))
    cv2.putText(thumb,title,(6,272),cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),1,cv2.LINE_AA)
    return thumb


def main():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    cv2.setNumThreads(3)
    manifest = json.loads((SOURCE/"split_manifest.json").read_text())
    held = []
    for name in ("comparison_original","difficult_test"):
        held.extend(r for r in json.loads((DATA/name/"split_manifest.json").read_text()) if r["split"]=="test")
    reserved = {r["group"] for r in held}
    reserved_hashes = {r["sha256"] for r in held}
    sources = []
    for row in manifest:
        if row["split"] != "train" or "parent" in row:
            continue
        assert row["group"] not in reserved and row["sha256"] not in reserved_hashes
        name = row["filename"]
        if name not in REVIEWED_PERSPECTIVE:
            continue
        path = SOURCE/"labels/train"/Path(name).with_suffix(".txt")
        source_path = SOURCE/"images/train"/name
        assert sha(path) == row["label_sha256"] and sha(source_path) == row["sha256"]
        sources.append((row, read_labels(path)))
    rng = np.random.default_rng(20261205)
    rng.shuffle(sources)
    negatives = [(r,b) for r,b in sources if not b]
    positives = [(r,b) for r,b in sources if b]
    used = Counter()
    shutil.copytree(SOURCE,TARGET,ignore=shutil.ignore_patterns("*.cache"))
    previews = TARGET/"qa"
    previews.mkdir()
    new_rows, sheet = [], []
    hashset = {r["sha256"] for r in manifest} | reserved_hashes
    for kind, count in PLAN.items():
        pool = negatives if kind == "negative" else positives
        for index in range(count):
            if kind == "occlusion":
                row, labels = min(pool,key=lambda p:(used[p[0]["filename"]], not("occlusion" in p[0]["filename"] or p[0].get("annotation")=="visual_manual"),-len(p[1])))
            else:
                row, labels = min(pool,key=lambda p:used[p[0]["filename"]])
            parent = row["filename"]
            source = cv2.imread(str(SOURCE/"images/train"/parent))
            if source is None:
                raise ValueError(parent)
            used[parent] += 1
            for _ in range(24):
                seed = int(rng.integers(2**32))
                image, boxes, parameters = render(source, labels, kind, np.random.default_rng(seed))
                if image is not None:
                    break
            else:
                raise ValueError(f"No valid crop: {parent}")
            filename = f"v2new_{len(new_rows)+1:03d}_{kind}.png"
            png = TARGET/"images/train"/filename
            txt = TARGET/"labels/train"/Path(filename).with_suffix(".txt")
            if not cv2.imwrite(str(png),image,[cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise OSError(png)
            txt.write_text("".join(f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for c,x,y,w,h in boxes),encoding="utf-8")
            verified = read_labels(txt)
            for c,x,y,w,h in verified:
                assert c in (0,1,2) and w>0 and h>0
                assert -1e-7 <= x-w/2 <= x+w/2 <= 1+1e-7
                assert -1e-7 <= y-h/2 <= y+h/2 <= 1+1e-7
            assert len(verified)==len(set(verified))==len(labels)
            assert cv2.imread(str(png)).shape == image.shape
            digest=sha(png)
            assert digest not in hashset
            hashset.add(digest)
            new_rows.append(dict(filename=filename, parent=parent, group=row["group"],split="train",transform=kind,
                                 seed=seed,parameters=parameters,sha256=digest,label_sha256=sha(txt),boxes=len(boxes)))
            sheet.append(tile(image,verified,filename.removesuffix(".png")))
            if len(sheet)==15:
                grid=np.vstack([np.hstack(sheet[i:i+5]) for i in range(0,15,5)])
                assert cv2.imwrite(str(previews/f"hoja-{len(new_rows)//15:02}.jpg"),grid)
                sheet.clear()
    assert len(new_rows)==150
    (TARGET/"batch_manifest.json").write_text(json.dumps(new_rows,indent=2),encoding="utf-8")
    (TARGET/"split_manifest.json").write_text(json.dumps(manifest+new_rows,indent=2),encoding="utf-8")
    data=yaml.safe_load((SOURCE/"data.yaml").read_text())
    data["path"]=str(TARGET)
    (TARGET/"data.yaml").write_text(yaml.safe_dump(data),encoding="utf-8")
    with (previews/"inventory.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=("filename","parent","group","transform","boxes"),extrasaction="ignore")
        writer.writeheader()
        writer.writerows(new_rows)
    print("New pairs:",len(new_rows),"source images:",len(used),"group count:",len({r["group"] for r in new_rows}))
    print("Train before/after:",sum(r["split"]=="train" for r in manifest),sum(r["split"]=="train" for r in manifest+new_rows))
    print("Instances:",Counter(int(b[0]) for row in new_rows for b in read_labels(TARGET/"labels/train"/Path(row["filename"]).with_suffix(".txt"))))

if __name__=="__main__":
    main()