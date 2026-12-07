"""Export an explicit approval CSV and a local, read-only queue of uncertain images."""

import csv
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = ROOT / "annotations/v1"
    reviews = json.loads((directory / "review.json").read_text(encoding="utf-8"))
    signatures = json.loads(
        (ROOT / "outputs/dataset_v1_source/source_integrity.json").read_text()
    )
    groups = {r["filename"]: r["group"] for r in signatures}
    with (directory / "approval.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "review_status",
                "source_group",
                "negative",
                "note",
            ],
        )
        writer.writeheader()
        writer.writerows(
            dict(
                filename=r["filename"],
                review_status="approved"
                if r["status"] == "accepted"
                else "needs_review",
                source_group=groups[r["filename"]],
                negative=str(r["status"] == "accepted" and not r["boxes"]).lower(),
                note=r.get("reason", r.get("note", "")),
            )
            for r in reviews
        )
    pending = [r for r in reviews if r["status"] != "accepted"]
    with (directory / "needs_review.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "reason"])
        writer.writeheader()
        writer.writerows(
            dict(filename=r["filename"], reason=r["reason"]) for r in pending
        )
    cards = []
    for r in pending:
        filename = html.escape(r["filename"])
        reason = html.escape(r["reason"])
        rectangles = "".join(
            f'<rect x="{b["xyxy"][0] * 100}" y="{b["xyxy"][1] * 100}" width="{(b["xyxy"][2] - b["xyxy"][0]) * 100}" height="{(b["xyxy"][3] - b["xyxy"][1]) * 100}" stroke="{["#ff3344", "#00e5ff", "#ffe000"][b["class_id"]]}"/>'
            for b in r.get("candidates", [])
        )
        cards.append(
            f'<article data-name="{filename}"><a href="../../dataset/{filename}" target="_blank"><div class="photo"><img src="../../dataset/{filename}" loading="lazy" alt="{filename}"><svg viewBox="0 0 100 100" preserveAspectRatio="none">{rectangles}</svg></div></a><h2>{filename}</h2><p>{reason}</p><b>EXCLUIDA DEL ENTRENAMIENTO V1</b></article>'
        )
    page = (
        """<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Revisión de anotaciones v1</title><style>body{margin:35px;background:#f4f5f0;color:#263828;font:14px system-ui}header{max-width:1000px}h1{font-size:32px}header p{line-height:1.9;color:#6e7e65}input{width:min(500px,90%);padding:14px;margin:20px 0;border:1px solid #bdcbb4;border-radius:5px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:22px}article{background:white;border:1px solid #d5dfcc;padding:15px;border-radius:7px}.photo{position:relative;aspect-ratio:4/3}img{width:100%;height:100%;object-fit:fill}svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}rect{fill:none;stroke-width:.35}h2{font-size:14px;overflow-wrap:anywhere}article p{font-size:12px;color:#78866d;line-height:1.8}article b{font-size:10px;color:#a06a32}footer{margin-top:35px;color:#849176}</style><header><h1>Anotaciones pendientes de revisión · v1</h1><p>Estas imágenes no se han utilizado para entrenar ni evaluar el modelo v1. Los recuadros son propuestas genéricas sin aprobar: pueden faltar cajas, existir contornos fusionados o clases incorrectas. Abre la imagen original para revisar cada instancia. La revisión final debe aprobar todas las cajas identificables; una etiqueta ausente no significa un negativo.</p><p>Clases: rojo = DAMM · cian = TURIA · amarillo = CACAOLAT. No deducir el producto por los códigos p1/p2/p3 del nombre del archivo.</p><input id="search" aria-label="Buscar imagen" placeholder="Buscar por nombre de archivo…"><p id="count"></p></header><main>"""
        + "".join(cards)
        + """</main><footer>Revisión visual asistida por IA. No equivale a una auditoría humana independiente.</footer><script>const cards=[...document.querySelectorAll('article')];function filter(){const q=document.querySelector('input').value.toLowerCase();let n=0;cards.forEach(c=>{c.hidden=!c.dataset.name.toLowerCase().includes(q);if(!c.hidden)n++});document.querySelector('#count').textContent=n+' imágenes pendientes'}document.querySelector('input').addEventListener('input',filter);filter();</script></html>"""
    )
    (directory / "review_queue.html").write_text(page, encoding="utf-8")
    print("Pending review:", len(pending))


if __name__ == "__main__":
    main()
