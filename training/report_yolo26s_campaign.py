"""Render YOLO26s campaign curves and comparable, provenance-labelled outcomes."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path("outputs/v2")
EXP=("yolo26s-plus150-main","yolo26s-plus150-targeted")

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def main():
    report=["# Campaña YOLO26s","",
            "El modelo predeterminado se decide por evidencia de conteo. Los vídeos conocidos son diagnósticos; el tercer clip es simulado y se anotó antes de esta evaluación.",""]
    fig,ax=plt.subplots(figsize=(8,4))
    drawn=False
    for name in EXP:
        file=ROOT/"experiments"/name/"results.csv"
        if not file.exists():
            continue
        with file.open(newline="") as source:
            rows=list(csv.DictReader(source))
        if not rows:
            continue
        series=[(int(r["epoch"]),float(r["metrics/mAP50-95(B)"])) for r in rows]
        maximum=max(series,key=lambda point:point[1])
        report.append(f"- {name}: {len(rows)} épocas completadas. Pico mAP50–95 del entrenador {maximum[1]:.3f} en época {maximum[0]}.")
        ax.plot(*zip(*series),label="Principal" if name==EXP[0] else "Refinamiento",marker="o",markersize=3)
        drawn=True
    if drawn:
        ax.set(xlabel="Época",ylabel="mAP50–95",title="Validación durante el entrenamiento")
        ax.grid(alpha=.22)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(ROOT/"yolo26s-curvas-validacion.png",dpi=160)
    plt.close(fig)
    path=ROOT/"yolo26s-selection.json"
    if path.exists():
        pack=read(path)
        winner=pack["selection"]
        report+=["","## Selección en desarrollo","",
                 "| Modelo | Resolución | Confianza | F1 val | FPS | Omisiones / extras | TURIA antes de 6 s | DAMM segundo clip |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in pack["settings"]:
            report.append(f"| {row['name']} | {row['imgsz']} | {row['confidence']:.2f} | {row['val_f1']:.3f} | {row['video_fps']:.2f} | {row['video_missed']} / {row['video_extra']} | {row['early_turia_count']} | {row['second_damm']} |")
        report+=["",f"Seleccionado: {winner['tag']}. Los tests son consultados después de esta selección.","",
                 "## Conjuntos reservados de imagen","",
                 "P/R/F1 reportados con confianza 0,50 e IoU de emparejamiento 0,50 para todos. Las resoluciones figuran en cada fila.",
                 "",
                 "| Modelo | Conjunto | Resolución | P | R | F1 | mAP50–95 | FP / FN |",
                 "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name in ("yolo11n-campaign-control","yolo26s-speed","yolo26m-plus150-416",winner["name"]):
            for split in ("original","difficult"):
                file=ROOT/"evaluations"/name/split/"metrics.json"
                if not file.exists():
                    continue
                m=read(file)
                f=m["fixed_operating_point"]
                report.append(f"| {name} | {split} | {m['imgsz']} | {f['precision_micro']:.3f} | {f['recall_micro']:.3f} | {f['f1_micro']:.3f} | {m['map50_95']:.3f} | {f['counts'].get('fp',0)} / {f['counts'].get('fn',0)} |")
        report+=["","## Tercer vídeo simulado reservado para esta selección","",
                 "| Perfil | FPS | Eventos emparejados | Omisiones / extras | Inventario | Resultado |",
                 "|---|---:|---:|---:|---|---|"]
        for tag in ("winner","yolo11n","yolo26m"):
            file=ROOT/"system"/f"yolo26s-third-{tag}.json"
            if not file.exists():
                continue
            r=read(file)
            e=r["event_metrics"]
            status=r["verification"]
            inv=", ".join(f"{key}={value}" for key,value in sorted(status["inventory"].items()))
            report.append(f"| {tag} | {r['fps']:.2f} | {e['matched_events']} | {e['missed_placements']+e['missed_removals']} / {e['extra_events']} | {inv} | {status['result']} |")
    (ROOT/"yolo26s-campana.md").write_text("\n".join(report)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()