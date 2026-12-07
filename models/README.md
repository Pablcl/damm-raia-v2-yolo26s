# Detector activo

`best_v1.pt` contiene YOLO11n entrenado para 0 DAMM, 1 TURIA y 2 CACAOLAT.
`active.json` selecciona los pesos y la resolución. `best_v1.json` conserva el hash,
las métricas y la procedencia. Consulta [la ficha](MODEL_CARD_V1.md) y el
[procedimiento de ampliación](../training/README.md).

La compatibilidad con el catálogo no certifica calidad industrial. El backend
comprueba tarea/clases y registra versión/SHA-256 por sesión. No sustituye pesos
con un detector genérico cuando faltan. Sin active.json admite best.pt como ruta
manual heredada. Promueve versiones nuevas mediante training/promote.py, sin
sobrescribir las anteriores.
