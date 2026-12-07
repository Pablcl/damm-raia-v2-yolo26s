# Pallet Vision · Modelo v1

## Estado y procedencia

Modelo propio entrenado, evaluado y activado el 24 de noviembre de 2026.
Archivo: `models/best_v1.pt` (5.487.066 bytes).
SHA-256: `d3cd8fcbcb18e404d2ff6713dfabdd53e3de4ec6ade3bc873023e5c5dd41e5b0`.
Arquitectura YOLO11n; fine-tuning desde `yolo11n.pt` público preentrenado.
Clases: 0 DAMM, 1 TURIA, 2 CACAOLAT. Los SKU del catálogo siguen siendo ejemplos.

Hardware local: Ryzen 7 5800H, 15,4 GB RAM, CPU sin CUDA. Resolución 512,
lote 8, seis hilos, workers 0, AdamW, lr inicial 0,001, semilla 42, caché RAM.
Se ejecutaron 24 de un máximo de 50 épocas; parada temprana con paciencia 12.
Mejor checkpoint: época 12. Duración informada por Ultralytics: 0,150 horas
(aproximadamente 9 minutos). No se promete reproducción binaria por caché RAM.

## Dataset

339 imágenes sintéticas inventariadas; 162 aprobadas y 177 excluidas pendientes.
445 cajas (DAMM 166, TURIA 144, CACAOLAT 135) y cuatro imágenes negativas.
Las propuestas de contornos proceden de YOLO-World local y se corrigieron/revisaron
visualmente por agente. No son etiquetas auditadas por una persona independiente.
No se usaron p1/p2/p3 como equivalencias universales de clase.

| Conjunto | Imágenes | DAMM | TURIA | CACAOLAT | Negativos |
|---|---:|---:|---:|---:|---:|
| Entrenamiento | 112 | 122 | 93 | 90 | 3 |
| Validación | 25 | 32 | 18 | 31 | 1 |
| Test | 25 | 12 | 33 | 14 | 0 |

Separación por grupos de origen y similitud SHA-256/dHash/pHash. Ningún grupo
registrado ni duplicado exacto cruza splits. Los hashes de las 339 imágenes
originales se comprobaron tras entrenar: ninguna cambió. La similitud perceptual
no garantiza descubrir todas las relaciones entre imágenes sintéticas.
Los casos excluidos no se usaron como negativos ni en entrenamiento/evaluación.

## Resultados medidos

Checkpoint elegido por validación: precisión 95,8 %, recall 91,9 %, mAP50 94,4 %,
mAP50-95 73,6 %. Test se ejecutó después de completar el entrenamiento.

Test sintético reservado (25 imágenes, 59 cajas), confianza fija 0,5,
IoU de emparejamiento 0,5; emparejamiento por confianza, clase y mayor IoU:

| Clase | TP | FP | FN | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| DAMM | 12 | 0 | 0 | 100 % | 100 % | 100 % |
| TURIA | 33 | 4 | 0 | 89,2 % | 100 % | 94,3 % |
| CACAOLAT | 13 | 2 | 1 | 86,7 % | 92,9 % | 89,7 % |
| Total micro | 58 | 6 | 1 | **90,6 %** | **98,3 %** | **94,3 %** |

mAP50: **99,3 %**; mAP50-95: **75,7 %**. Estas métricas integran un barrido de
confianza y no equivalen al punto operativo anterior. Las curvas y la matriz
exportadas por Ultralytics usan el umbral bajo del cálculo AP (0,001), por lo
que esa matriz no representa los falsos positivos a confianza 0,5.
Media observada de inferencia por imagen: 28,9 ms en esa evaluación, sin incluir
carga, tracking, conteo, codificación y transporte; no garantiza FPS de la app.

Los seis falsos positivos aparecen en difficult_low_0019/0021/0028 e img_014/016;
la omisión es CACAOLAT en agent01_individual_p2_0003. Los nombres completos y
conteos por imagen están en metrics.json. No se ajustó el modelo al test.

## Integración comprobada

`models/active.json` selecciona v1 a resolución 512. El backend carga los pesos
propios, verifica el catálogo y conserva versión/hash en el informe de sesión.
Se ejecutó una carga HTTP y sesión en modo real con YOLO + ByteTrack + conteo:
60 fotogramas derivados de una imagen estática reservada single_damm_009.png.
Resultado: una caja, un evento de colocación a 0,6 s, cero duplicados y cero
alertas; vídeo AVI anotado exportado. No se simuló el detector.
Esta prueba de integración no es vídeo real de picking ni mide retiradas/oclusiones.
Se ejecutaron además las 43 pruebas automatizadas, todas correctas.

## Límites y revisión

Dataset sintético pequeño; no hay validación industrial independiente. Test sin
negativos: faltan palés vacíos, productos ajenos, iluminación y cámaras reales.
No se ha medido precisión del conteo sobre vídeos reales con eventos anotados.
Las pilas, oclusiones e identidades reaparecidas requieren evaluación específica.
Las 177 imágenes dudosas se reservan para revisión antes de usarlas.

## Artefactos y ampliación

- [Métricas completas](../outputs/evaluation_v1_test/metrics.json).
- [Entrenamiento y pesos originales](../outputs/training/damm_v1).
- [Cola de revisión](../annotations/v1/review_queue.html).
- [Decisiones de anotación](../annotations/v1/review.json).
- [Integridad y separación](../outputs/integrity_v1.json).
- [Prueba de integración](../outputs/integration_v1/report.json).
- [Imagen anotada por el detector](../outputs/integration_v1/annotated_frame.jpg).
- [Entorno de entrenamiento](../outputs/training_environment_v1.txt).
- [Procedimiento para añadir imágenes, entrenar, evaluar y activar v2](../training/README.md).

Las versiones futuras conservan los grupos reservados, exigen anotaciones
aprobadas y guardan checkpoint, métricas y hash antes de activar. Revisar la
licencia de Ultralytics y los pesos antes de distribuir un producto comercial.


## Cambio de inferencia posterior: contraste de detecciones débiles

La aplicación utiliza la política `corroborated_multiscale_v1`: principal 512 y
contraste 640 para candidatas débiles concordantes, antes de ByteTrack. Los pesos
no se reentrenaron. Cada informe registra la política y la resolución secundaria.
Las métricas anteriores describen la inferencia original, no esta política.
El control diagnóstico sobre el mismo test consultado dio TP58/FP7/FN1 a 0,5:
un FP adicional frente a TP58/FP6/FN1. Se mantienen los límites industriales.
Véase [el diagnóstico y sus trazas](../outputs/diagnosis_cropped/DIAGNOSTICO.md).
