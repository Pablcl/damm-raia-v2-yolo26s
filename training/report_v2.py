"""Render available experiment metrics, including failures and omissions."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs/v2"
labels = {
    "yolo11n-original": "YOLO11n histórico",
    "yolo11n-original-control": "YOLO11n original (control nuevo)",
    "yolo26m-original": "YOLO26m original",
    "yolo11n-expanded": "YOLO11n ampliado",
    "yolo26m-expanded": "YOLO26m ampliado",
    "yolo26m-refined": "YOLO26m refinado",
    "yolo26s-speed": "YOLO26s piloto de velocidad",
    "yolo26m-plus150": "YOLO26m +150",
    "yolo26m-plus150-conservative": "YOLO26m +150 conservador",
}
def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def main():
    report = [
        "# Comparativa DAMM RAIA V2", "",
        "Inferencia de imagen a 320 px en los tres conjuntos. P/R/F1 de punto operativo con confianza 0,50 e IoU de emparejamiento 0,50. AP de Ultralytics. Original y difícil son sintéticos. El conjunto difícil es exploratorio.", "",
        "| Modelo | Conjunto | P | R | F1 | mAP50 | mAP50–95 | FP / FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in labels.items():
        for split in ("validation","original","difficult"):
            path=OUT/"evaluations"/key/split/"metrics.json"
            if not path.is_file():
                report.append(f"| {name} | {split} | No evaluado |  |  |  |  |  |")
                continue
            metric=load(path)
            fixed=metric["fixed_operating_point"]
            counts=fixed["counts"]
            report.append(f"| {name} | {split} | {fixed['precision_micro']:.3f} | {fixed['recall_micro']:.3f} | {fixed['f1_micro']:.3f} | {metric['map50']:.3f} | {metric['map50_95']:.3f} | {counts.get('fp',0)} / {counts.get('fn',0)} |")
    report += ["","## Vídeo de regresión histórico","",
               "Los resultados de vídeo corresponden a un clip simulado ya usado en V1. Los cambios de ID brutos no equivalen a cambios de identidad erróneos. CPU indica el porcentaje del proceso, donde 100 % corresponde a un núcleo ocupado.",
               "",
               "| Perfil | FPS | Mediana / p95 (ms) | RAM (MiB) | CPU (%) | Eventos coincidentes | Omisiones / Extras | Resultado |",
               "|---|---:|---:|---:|---:|---:|---:|---|"]
    for path in sorted((OUT/"system").glob("*.json")):
        row=load(path)
        if "event_metrics" not in row:
            continue
        ev=row["event_metrics"]
        report.append(f"| {path.stem} | {row['fps']:.2f} | {row['median_ms']:.0f} / {row['p95_ms']:.0f} | {row['rss_max_sampled_mib']:.0f} | {row['cpu_percent']:.0f} | {ev['matched_events']} | {ev['missed_placements']+ev['missed_removals']} / {ev['extra_events']} | {row['verification']['result']} |")
    (OUT/"comparativa.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print(OUT/"comparativa.md")

if __name__=="__main__":
    main()