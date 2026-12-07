# Entrenamiento local y ampliación del dataset

## Primera versión ejecutada

El inventario original contiene 339 PNG sintéticos. Se revisaron visualmente las
propuestas y se corrigieron las clases/contornos que podían determinarse. Las
anotaciones son revisiones de un agente visual, no una auditoría humana independiente.
No se etiquetaron cajas basándose en los códigos p1/p2/p3: su significado cambia
entre las distintas series. Se mantuvo el catálogo 0 DAMM, 1 TURIA, 2 CACAOLAT.

162 imágenes quedaron aprobadas, con 445 cajas y cuatro negativos explícitos.
177 quedaron excluidas por contornos incompletos/fusionados, oclusión o instancias
del fondo dudosas. **No son negativos y no entran en ningún split.**

- Etiquetas YOLO: `annotations/v1/labels`.
- Decisiones y procedencia: `annotations/v1/review.json` y `decisions.json`.
- Manifiesto editable para próximas versiones: `annotations/v1/approval.csv`.
- Cola de revisión: abre `annotations/v1/review_queue.html` en un navegador.
- Lista de excluidas con motivo: `annotations/v1/needs_review.csv`.
- Correcciones superpuestas: `annotations/v1/verification_sheets`.
- Propuestas genéricas originales: `outputs/annotation_v1/proposals.json`.

Las propuestas proceden de YOLO-World y CLIP, ejecutados localmente, y no se
consideran anotaciones aprobadas por sí mismas. Este modelo genérico no se integra
en la aplicación. En las etiquetas aceptadas se cuenta una caja por instancia,
nunca una caja por pila. No se anotan envoltorios o paquetes del almacén como
si fueran cajas objetivo identificables.

Se copiaron las imágenes aprobadas a una instantánea y se agruparon por SHA-256,
dHash y pHash para mantener duplicados y variantes próximas en el mismo conjunto.
La agrupación automática ayuda, pero no garantiza detectar todos los derivados;
en material nuevo debe indicarse también el vídeo/escena de origen.

División v1: 112 entrenamiento, 25 validación, 25 test. Cajas por clase DAMM/TURIA/
CACAOLAT: entrenamiento 122/93/90, validación 32/18/31, test 12/33/14. Los negativos
quedaron en entrenamiento (3) y validación (1); **el test v1 no mide falsos positivos
en palés vacíos**. Es un test sintético pequeño; no demuestra rendimiento industrial.

Hardware: AMD Ryzen 7 5800H, 16 procesadores lógicos, 15,4 GB RAM y gráfica AMD
integrada sin CUDA. Se seleccionó YOLO11n (2,59 millones de parámetros para estas
tres clases), con fine-tuning desde pesos públicos preentrenados, resolución 512,
CPU, seis hilos, lotes de 8, workers=0, AdamW, 50 épocas máximas y paciencia 12.
La mejor época se elige usando validación. El test se evalúa después del entrenamiento.
La configuración y los datos se conservan; el uso de caché RAM y las versiones de
las librerías pueden impedir reproducir el checkpoint bit a bit.

Los resultados finales se guardan en `outputs/evaluation_v1_test/metrics.json` y
la ficha del modelo en `models/best_v1.json`. El entrenamiento terminó tras 24
épocas (~9 minutos), con mejor checkpoint en la época 12; v1 está activada.
Consulta también `models/MODEL_CARD_V1.md`. `metrics.json` distingue las métricas de curvas/AP de Ultralytics de la
precisión, recall y F1 micro calculados a confianza fija 0,5 e IoU 0,5, coherente con
el umbral predeterminado de conteo. Estas métricas describen detección, no seguimiento
ni errores de colocación/retirada sobre vídeo.

## Incorporar imágenes y entrenar v2

1. Añade las imágenes nuevas a `dataset` sin modificar las originales.
2. Crea el espacio de revisión de la nueva versión:

```powershell
.venv\Scripts\python.exe training\new_version.py v2
```

Esto copia las etiquetas anteriores y conserva sus estados. Las imágenes nuevas
entran como `needs_review`. No altera v1 ni inicia entrenamiento automáticamente.

3. Etiqueta las nuevas imágenes y resuelve las excluidas en
   `annotations/v2/labels/<nombre>.txt`, con cualquier editor de anotaciones YOLO.
   Revisa clase, contorno y exhaustividad: no pueden quedar cajas identificables
   sin etiquetar. Un archivo vacío solo se admite para un negativo revisado.
4. En `annotations/v2/approval.csv`, marca `review_status=approved` únicamente tras
   revisar la imagen entera. Completa `source_group`: todas las imágenes del mismo
   vídeo, escena o imagen fuente y sus derivados comparten grupo. Para un negativo
   vacío, indica además `negative=true`. Conserva el motivo en `note`.
5. Ejecuta el proceso completo con un único comando:

```powershell
.venv\Scripts\python.exe training\retrain.py --version v2 --manifest annotations\v2\approval.csv --labels annotations\v2\labels --base models\best_v1.pt --epochs 50 --activate
```

El comando filtra imágenes no aprobadas, valida etiquetas, copia una instantánea,
agrupa duplicados, conserva los splits de las escenas ya usadas en v1, entrena,
evalúa sobre test y activa la nueva versión solo si todo termina correctamente.
Un nuevo derivado de una escena reservada para test también queda en test.
Las imágenes nuevas se dividen por grupos; no se deben mover manualmente ejemplos
difíciles al entrenamiento después de mirar sus métricas de test.

Para versiones posteriores indica el manifiesto de división previo:

```powershell
.venv\Scripts\python.exe training\retrain.py --version v3 --manifest annotations\v3\approval.csv --labels annotations\v3\labels --base models\best_v2.pt --previous-split outputs\dataset_v2\split_manifest.json --activate
```

Cada versión exige carpetas de salida nuevas y no sobrescribe entrenamientos ni
pesos anteriores. Omite `--activate` para evaluar sin cambiar el modelo de la app.
La selección activa está centralizada en `models/active.json`. Los análisis ya
iniciados conservan el detector que cargaron y registran su versión y SHA-256.
La aplicación comprueba la disponibilidad del nuevo modelo al pulsar **Comprobar
modelo** en Configuración; una sesión nueva utilizará los pesos activos.

Con imágenes de almacén reales, reserva vídeos/escenas completos de origen real
para evaluación independiente. Además de AP, mide el conteo con eventos temporales
de verdad de referencia mediante `evaluate_counting.py`. La prueba de integración
con un vídeo derivado de una imagen estática no sustituye esta evaluación.

Referencias: [YOLO11](https://docs.ultralytics.com/models/yolo11/),
[formato de etiquetas](https://docs.ultralytics.com/datasets/detect/),
[validación](https://docs.ultralytics.com/modes/val/).


## Pruebas de colocaciones antes de activar

El refinamiento mantiene v1 activo y guarda v2 como candidato descartado para
activación. Sus métricas de imágenes mejoran pero sus eventos de vídeo empeoran.
Consulta outputs/refinement_v2/README.md para la comparación ejecutada.

Para nuevas versiones, añade pruebas de vídeo a la orden de reentrenamiento:

```powershell
.venv\Scripts\python.exe training\retrain.py --version v2 --manifest annotations\v2\approval.csv --labels annotations\v2\labels --base models\best_v1.pt --video-checks outputs\refinement_v2\video_checks.json --activate
```

Cada registro del JSON contiene video, roi (polígono o informe con roi), order,
truth y source_group. Si la evaluación de eventos falla, no se ejecuta promote.py.
No pongas fotogramas de esos vídeos ni sus recortes en entrenamiento. Reserva
escenas nuevas de origen distinto cuando estén disponibles.

Para evaluar unos pesos sin activarlos:

```powershell
.venv\Scripts\python.exe training\evaluate_video.py --weights models\best_v1.pt --video RUTA_VIDEO --roi RUTA_ROI_JSON --truth RUTA_EVENTOS_JSON --output outputs\evaluacion_nueva --require-exact
```

Los tiempos de verdad describen el apoyo observado, no el instante posterior de
confirmación. Ajusta y documenta la tolerancia según ese criterio, no para ocultar
omisiones. Un original y su recorte son una misma escena.


## Publicar métricas de la configuración actual en la web

`evaluate_runtime.py` evalúa el detector activo con la misma corroboración a dos
escalas de la aplicación, sin mezclar tracking entre fotografías. Calcula P/R/F1
micro a confianza 0,5 e IoU 0,5 y AP usando el emparejamiento de Ultralytics en
IoU 0,5:0,95 sobre propuestas desde confianza 0,1. La AP queda identificada con ese
protocolo, diferente del test histórico. Con `--video-checks` repite además los
eventos del vídeo a través de Session. `--publish` copia atómicamente el informe
completo a models/metrics/latest.json; no cambia los pesos. Si cambia el modelo
activo o la configuración durante la ejecución, no publica el informe.
La web lee el informe guardado y avisa si deja de corresponder al modelo activo.


## Registro automático

Al completar train.py, se registran hash de pesos, división de imágenes, épocas,
ajustes y fecha de finalización en models/metrics/index.json. Las ejecuciones
recuperadas antiguas declaran explícitamente el origen de su fecha.
Al publicar evaluate_runtime.py, se archiva una copia con identificador estable
en models/metrics/history y se actualiza latest.json. Consultar una evaluación
histórica en la web no activa ese modelo ni reejecuta el test. Los ensayos sin AP
calculada conservan valores nulos, nunca cifras inventadas.
