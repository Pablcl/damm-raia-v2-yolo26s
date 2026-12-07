# 4.4. Evaluate Models

**Estado actual.** El perfil predeterminado es `yolo26s-campaign` mediante `models/active.json`. Usa su checkpoint de campaña a 416 px, una escala, confianza del detector 0,10, confianza del contador 0,25, rama one-to-many, NMS IoU 0,50 y ByteTrack. YOLO11n corresponde a V1 y se conserva como referencia histórica.

## Evaluación publicada tras la activación del perfil

El 7 de diciembre de 2026 se ejecutó `training/evaluate_runtime.py` con el test
original sintético de 25 imágenes y 59 cajas. Se usaron los pesos y parámetros
del perfil activo, con 416 px, una escala, *one-to-many* y NMS IoU 0,50.
A confianza 0,25 y con emparejamiento a IoU 0,50, fueron **59 TP, 1 FP y 0 FN**.
Precisión 0,9833, recall 1,0000 y F1 0,9916. El barrido iniciado en confianza
0,10 dio mAP50 0,9950 y mAP50–95 0,7012. Esta medición se realizó antes de
ByteTrack. Su protocolo difiere de las tablas de campaña situadas más abajo.

[Informe publicado](../../models/metrics/latest.json) · [Copia archivada de esta ejecución](../../models/metrics/history/eval_a320e93618efb593.json) · [Artefacto original](../../outputs/v2/evaluations/runtime-yolo26s-campaign-20261207-113714/metrics.json)

## 2. Evaluate Models

### 2.1. Inventario de evaluaciones

| Evaluación | Pesos y datos | Qué mide |
|---|---|---|
| Validación durante el entrenamiento | EMA de cada época de `main` y `targeted`, 25 imágenes | Evolución, parada temprana y elección de `best.pt` |
| Evaluación de imágenes de la campaña | `targeted/best.pt`, mismo hash que el candidato. 25 imágenes de validación, 25 de test original, 8 de test difícil | AP por barrido y clasificación/localización en un umbral fijo |
| Selección con vídeos | `main` y `targeted`, 416, una escala, umbrales del contador 0,25 y 0,35 | Eventos, estados transitorios, inventario y FPS |
| Tercer vídeo simulado | Campaña YOLO26s, YOLO11n y YOLO26m identificados en el informe | Generalización del sistema a otro clip reservado para esa selección |
| Archivo de métricas de la aplicación | Evaluación histórica de YOLO11n V1, 512/640 | Métricas de una ejecución anterior del pipeline |
| Escenas difíciles y Flow posteriores | Baseline de campaña en los controles, candidatos del piloto y, en pruebas concretas de Flow, `hard-pilot` | Regresiones, asociación, conteo y filtro de fondo |

[Evaluaciones del checkpoint final](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/evaluations/yolo26s-plus150-targeted>) · [Benchmarks de vídeo](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/system>) · [Piloto posterior](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/docs/V2-piloto-escenas-dificiles.md>)

### 2.2. Metodología

`training/evaluate.py` ejecuta **dos mediciones** con los mismos pesos y tamaño de entrada:

- **Evaluación nativa** mediante `model.val(...)`, batch 8, CPU, cero workers y seis hilos de PyTorch. Usa predicciones desde confianza `0,001` y NMS IoU `0,70`. Evalúa AP a diez umbrales de IoU, de 0,50 a 0,95.
- **Punto fijo** mediante `fixed_threshold_metrics(...)`, con `model.predict(conf=0.5, iou=0.7)` y asociación con anotaciones a IoU mínimo `0,50`. Calcula TP, FP, FN y métricas micro sumando el total de objetos. También registra tiempos y guarda muestras.

La aplicación usa otros valores para operar. El detector de campaña trabaja con `conf=0,10` e IoU de NMS `0,50`. El contador utiliza `0,25`. Por tanto, ni P/R/F1 a 0,50 ni el mAP del barrido equivalen a la tasa de acierto del checkout de un pedido. [Evaluación del proyecto](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/evaluate.py:11>) · [Detector del backend](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/backend/app/detection.py:33>)

### 2.3. Correspondencia entre predicciones y anotaciones

En punto fijo, las detecciones se recorren por confianza descendente. Para cada una se busca la anotación aún libre de **la misma clase** con mayor IoU. Si alcanza 0,50, se registra TP y se reclama esa anotación. Una detección sin pareja es FP. Una anotación sin reclamar al finalizar es FN. Un duplicado puede sumar FP aunque la primera detección de la caja sea correcta.

El `match_predictions` instalado también recorre predicciones en orden descendente de confianza. Mantiene una máscara de anotaciones reclamadas **independiente para cada umbral de IoU**. Primero anula los pares con clase distinta. Incluye una opción de asignación húngara, desactivada en el flujo observado. La matriz de confusión tiene su propio emparejamiento geométrico a IoU mayor de 0,50 y puede mostrar intercambios entre clases. Sus **filas son predicciones** y sus **columnas son referencias**. La última fila y columna representan fondo. [Emparejamiento del validador](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/engine/validator.py:395>) · [Matriz de confusión](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/metrics.py:411>)

### 2.4. Definición y cálculo de métricas

- **IoU** es el área de intersección dividida por el área de unión. El IoU de NMS compara dos predicciones. El IoU de evaluación compara una predicción con una anotación.
- **Precisión** es `TP/(TP+FP)`. **Recall** es `TP/(TP+FN)`. **F1** es la media armónica de precisión y recall. En punto fijo, los TP, FP y FN se suman antes de calcularlos. En las métricas nativas, P y R son medias de las curvas por clase leídas en el punto de máximo F1 medio suavizado. El campo `f1_from_mean_precision_recall` es la media armónica de esas dos medias.
- **AP** integra la curva precisión–recall con envolvente de precisión e interpolación de 101 puntos. **mAP50** promedia por clase con IoU 0,50. **mAP50–95** promedia sobre clases y los diez umbrales. Una predicción puede contar a IoU 0,50 y perder correspondencia a IoU más exigentes.
- En detección de objetos, el fondo admite un número indefinido de regiones. Por eso las tablas de esta investigación usan detecciones, objetos y errores observados, en lugar de una *accuracy* basada en verdaderos negativos de fondo.

[Implementación de AP y curvas](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/metrics.py:775>) · [Cálculos y campos de salida del proyecto](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/evaluate.py:92>)

### 2.5. Resultados finales del checkpoint de campaña

| Conjunto | Imágenes / objetos | P nativa | R nativo | mAP50 | mAP50–95 | P / R / F1 a conf. 0,50 | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---|---|
| Validación | 25 / 81 | 0,9620 | 0,9519 | 0,9611 | **0,6614** | 0,9733 / 0,9012 / 0,9359 | 73 / 2 / 8 |
| Test original | 25 / 59 | 0,9916 | 1,0000 | 0,9950 | **0,7062** | 0,9672 / 1,0000 / 0,9833 | 59 / 2 / 0 |
| Test difícil | 8 / 48 | 0,9012 | 0,9318 | 0,9077 | **0,3997** | 0,9130 / 0,8750 / 0,8936 | 42 / 4 / 6 |

| Conjunto | Clase | Objetos | P / R nativos | AP50 / AP50–95 | TP / FP / FN a conf. 0,50 |
|---|---|---:|---|---|---|
| Validación | DAMM | 32 | 0,965 / 0,856 | 0,940 / 0,668 | 24 / 1 / 8 |
| Validación | TURIA | 18 | 0,939 / 1,000 | 0,949 / 0,642 | 18 / 1 / 0 |
| Validación | CACAOLAT | 31 | 0,983 / 1,000 | 0,995 / 0,674 | 31 / 0 / 0 |
| Original | DAMM | 12 | 0,994 / 1,000 | 0,995 / 0,765 | 12 / 0 / 0 |
| Original | TURIA | 33 | 0,996 / 1,000 | 0,995 / 0,585 | 33 / 2 / 0 |
| Original | CACAOLAT | 14 | 0,985 / 1,000 | 0,995 / 0,768 | 14 / 0 / 0 |
| Difícil | DAMM | 16 | 0,790 / 0,812 | 0,735 / 0,254 | 11 / 2 / 5 |
| Difícil | TURIA | 20 | 0,952 / 0,983 | 0,993 / 0,467 | 19 / 2 / 1 |
| Difícil | CACAOLAT | 12 | 0,962 / 1,000 | 0,995 / 0,479 | 12 / 0 / 0 |

Las cifras nativas por clase se transcriben con la precisión del log. Los JSON de evaluación guardan el hash, el split, el tamaño, las métricas agregadas y los recuentos a punto fijo. [Validación](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/evaluations/yolo26s-plus150-targeted/validation/metrics.json>) · [Test original](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/evaluations/yolo26s-plus150-targeted/original/metrics.json>) · [Test difícil](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/evaluations/yolo26s-plus150-targeted/difficult/metrics.json>) · [Filas por clase del registro](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-long-followup.log:940>)

### 2.6. Gráficos y recursos

Cada carpeta de evaluación contiene curvas `BoxPR_curve.png`, `BoxF1_curve.png`, `BoxP_curve.png` y `BoxR_curve.png`, matrices de confusión absoluta y normalizada, lotes con anotaciones y predicciones, y muestras `test_prediction_*.jpg` del punto fijo. Revisé las leyendas de las tres curvas PR del candidato. Muestran los AP50 correspondientes al split.

La matriz bruta del test difícil a confianza 0,001 es la siguiente. La cantidad de detecciones en la columna de fondo corresponde a ese corte bajo del barrido. Para hablar de falsas alarmas a confianza 0,50, la cifra apropiada es **4 FP** del punto fijo.

| Predicción ↓ / referencia → | DAMM | TURIA | CACAOLAT | Fondo |
|---|---:|---:|---:|---:|
| DAMM | 14 | 0 | 0 | 183 |
| TURIA | 1 | 20 | 0 | 322 |
| CACAOLAT | 0 | 0 | 12 | 190 |
| Fondo | 1 | 0 | 0 | 0 |

[Figuras de validación](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/evaluations/yolo26s-plus150-targeted/validation>) · [Figuras del test original](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/evaluations/yolo26s-plus150-targeted/original>) · [Figuras del test difícil](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/evaluations/yolo26s-plus150-targeted/difficult>)

### 2.7. Análisis de resultados

- **DAMM concentra las omisiones a punto fijo.** Tiene las ocho de validación y cinco de las seis del test difícil. Es la clase con menor AP50–95 en el test difícil, 0,254.
- **TURIA y CACAOLAT muestran sensibilidad al criterio geométrico.** En el difícil alcanzan AP50 de 0,993 y 0,995, respectivamente, y AP50–95 de 0,467 y 0,479. La caída al exigir mayor solapamiento es consistente con errores de localización. Hace falta inspeccionar pares concretos de predicción y anotación para determinar qué cajas se desplazan, se recortan o abarcan dos productos.
- **La matriz acredita un intercambio DAMM → TURIA en el barrido.** El registro agregado indica que existe. Para publicar el fotograma exacto y el IoU de ese par haría falta recuperar el emparejamiento por imagen. Las muestras visuales existentes sirven para ilustrar el dominio y preparar esa comprobación.
- **El resultado por caja no garantiza el resultado por pedido.** En el tercer vídeo simulado, YOLO26s emparejó los cinco eventos esperados y añadió una TURIA. El inventario final fue incorrecto. Esa prueba mide conjuntamente el detector, el seguimiento y el contador.

[Resultados del test difícil](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/evaluations/yolo26s-plus150-targeted/difficult/metrics.json>) · [Benchmark del tercer vídeo de campaña](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/system/yolo26s-third-winner.json>)

### 2.8. Rendimiento computacional

La pasada fija de evaluación de imágenes registró una media aproximada de **60,97 ms** en validación, **57,90 ms** en test original y **59,49 ms** en test difícil. Son tiempos del envoltorio de predicción de imágenes en el script. En el tercer clip de 190 fotogramas, el benchmark del programa registró **13,73 FPS para YOLO26s**, **9,48 FPS para YOLO11n** y **6,38 FPS para YOLO26m** con sus respectivas configuraciones. El benchmark de vídeo incluye etapas del pipeline y usa una configuración de hilos distinta de la evaluación de imágenes. La diferencia de FPS caracteriza esos perfiles en esa prueba. [Evaluación de imágenes](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/evaluate.py:11>) · [Benchmark de vídeo y opciones](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/benchmark_v2.py:109>) · [Resultados de campaña](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-campana.md>)

### 2.9. Comparación de alternativas

Los valores de P/R/F1 corresponden a confianza 0,50 e IoU de emparejamiento 0,50. El mAP corresponde al barrido nativo. `YOLO11n control` identifica el control de esta campaña, distinto de la referencia activa de la aplicación.

| Candidato | Entrada | Original P / R / F1 | Original mAP50–95 | Difícil P / R / F1 | Difícil mAP50–95 |
|---|---:|---|---:|---|---:|
| YOLO11n control de campaña | 416 | 0,922 / 1,000 / 0,959 | **0,740** | 0,833 / 0,521 / 0,641 | 0,359 |
| YOLO26m +150 | 416 | 0,921 / 0,983 / 0,951 | 0,685 | **0,950** / 0,792 / 0,864 | **0,432** |
| YOLO26s, variante velocidad | 320 | 0,887 / 0,797 / 0,839 | 0,541 | 0,905 / 0,396 / 0,551 | 0,304 |
| **YOLO26s campaña** | **416** | **0,967 / 1,000 / 0,983** | 0,706 | 0,913 / **0,875 / 0,894** | 0,400 |

**YOLO26s campaña obtuvo el mejor F1 fijo en ambos tests.** En el difícil recuperó **42 de 48** objetos, frente a 38 de YOLO26m y 25 del control YOLO11n. YOLO26m obtuvo el mayor mAP50–95 en el difícil y fue el único con inventario exacto en el tercer vídeo simulado, a 6,38 FPS. El control YOLO11n obtuvo el mayor mAP50–95 en el original. La variante de velocidad tiene pesos y configuración propios, por lo que su comparación con el candidato a 416 caracteriza dos alternativas completas. [Comparación homogénea de la campaña](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-campana.md>)

### 2.10. Vigencia y reproducibilidad

Los tres `metrics.json` del candidato son atribuibles a los pesos documentados mediante el **SHA-256**. Sus resultados permanecen ligados a los splits, el tamaño y el procedimiento registrados. La evaluación separada de validación dio **0,6613953** de mAP50–95. El **0,65914** pertenece al CSV del entrenador. Son dos ejecuciones registradas. La evidencia disponible no permite asignar la pequeña diferencia a un ajuste concreto.

Antes de activar YOLO26s, la aplicación publicaba métricas históricas de V1 asociadas a 512/640. La evaluación archivada registró **58 TP, 7 FP y 1 FN**, F1 **0,93548** y mAP50–95 **0,75826** bajo su método. El fingerprint archivado del pipeline difiere del actual. La comprobación de vigencia del backend da `matches_active=False`, en la comprobación histórica, cuando YOLO11n aún estaba activo. Este archivo sirve como referencia histórica. El proyecto V2 inspeccionado carece de historial Git consultable en su raíz. Para reconstruir la evolución usé directorios de resultados, metadatos y registros. [Comprobación de vigencia en el backend](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/backend/app/main.py:128>) · [Gestión del histórico](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/backend/app/metrics_history.py>) · [Evaluador de runtime](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/evaluate_runtime.py>)

## 4. Comprobaciones adicionales y pruebas pendientes

Las comprobaciones nuevas de esta investigación fueron la apertura de los checkpoints, comparación de hashes y tamaños, inspección de la implementación instalada y contraste cruzado de CSV, registros, gráficos y JSON. Estos son los experimentos que quedan pendientes, ordenados por su influencia en las conclusiones. Los comandos presuponen PowerShell en la raíz de la V2 y destinos nuevos fuera del proyecto.

### 4.1. Prioridad 1 · Prueba independiente con vídeo de cámara real

**Falta** una medición de inventario, eventos y falsas alarmas en cámara real, con anotación previa de las colocaciones y retiradas. Los clips sintéticos permiten diagnosticar, pero dejan sin medir la transferencia a ese dominio. Preparar `video`, `truth`, `order` y la calibración ROI de la cámara si procede. Ejecutar el mismo protocolo con cada candidato.

```powershell
$dest = 'C:\Users\monde\Documents\DAMM-RAIA-pruebas-report'
New-Item -ItemType Directory -Force -Path $dest
.\.venv\Scripts\python.exe training/benchmark_v2.py --weights models/candidates/yolo26s-campaign.pt --video "$dest\camara-real-01.mp4" --truth "$dest\camara-real-01-truth.json" --order "$dest\camara-real-01-order.json" --roi "$dest\camara-real-01-roi.json" --imgsz 416 --confidence 0.25 --nms-iou 0.50 --single-scale --threads 3 --trace --output "$dest\camara-real-01-campaign.json"
```

**Recoger** inventario por SKU, altas y retiradas correctas, eventos extra u omitidos, falsas alarmas junto al borde, FPS y trazas de los fotogramas de error. Los cuatro archivos de entrada de ese comando son prerrequisitos pendientes. Los `*-truth.json` y `*-order.json` existentes sirven de referencia de formato. [Casos anotados de Flow](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/flow-dec07>) · [Benchmark](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/benchmark_v2.py:109>)

### 4.2. Prioridad 2 · Regenerar el punto de referencia de imágenes con la versión instalada

**Falta** verificar numéricamente la repetición con el código local actual y conservar un registro de versión junto a los nuevos JSON. Los históricos ya permiten documentar las métricas de campaña. Esta repetición serviría para auditar su estabilidad y regenerar visuales bajo un entorno fijado.

```powershell
$dest = 'C:\Users\monde\Documents\DAMM-RAIA-pruebas-report'
.\.venv\Scripts\python.exe training/evaluate.py --weights models/candidates/yolo26s-campaign.pt --data outputs/v2/datasets/original_trainval/data.yaml --split val --imgsz 416 --device cpu --output "$dest\repro-validation"
.\.venv\Scripts\python.exe training/evaluate.py --weights models/candidates/yolo26s-campaign.pt --data outputs/v2/datasets/comparison_original/data.yaml --split test --imgsz 416 --device cpu --output "$dest\repro-original"
.\.venv\Scripts\python.exe training/evaluate.py --weights models/candidates/yolo26s-campaign.pt --data outputs/v2/datasets/difficult_test/data.yaml --split test --imgsz 416 --device cpu --output "$dest\repro-difficult"
```

**Recoger** AP, P/R/F1, TP/FP/FN, hash y versiones. Si se quieren publicar **pares concretos** de error de localización o clasificación, hace falta además exportar a un archivo externo el emparejamiento por imagen con filename, clase, confianza, caja GT, caja predicha e IoU. El `evaluate.py` existente genera agregados y muestras, por lo que la repetición por sí sola no produce ese inventario. Para esa salida adicional no encontré un comando existente que entregue todos esos campos. [Evaluador de imágenes](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/evaluate.py>)

### 4.3. Prioridad 3 · Aislar red, seguimiento y contador en los clips de regresión

**Falta** una comparación bajo el pipeline actual con las mismas anotaciones, el mismo vídeo y trazas por etapa para cada candidato. El replay histórico ya identifica la DAMM duplicada y el apilado de TURIA. La retirada de CACAOLAT sigue siendo prioritaria.

```powershell
$dest = 'C:\Users\monde\Documents\DAMM-RAIA-pruebas-report'
.\.venv\Scripts\python.exe training/benchmark_v2.py --weights models/candidates/yolo26s-campaign.pt --video "$dest\retirada-cacaolat.mp4" --truth "$dest\retirada-cacaolat-truth.json" --order "$dest\retirada-cacaolat-order.json" --imgsz 416 --confidence 0.25 --nms-iou 0.50 --single-scale --threads 3 --trace --output "$dest\retirada-cacaolat-campaign-trace.json"
```

**Recoger** cuadros antes y después del tracker, IDs, eventos del contador, marcas temporales e inventario vivo. Los nombres del comando identifican las copias externas del clip y sus referencias. El fallo deberá clasificarse con la traza: detección ausente o errónea, asociación incorrecta, o transición de inventario omitida. No hace falta volver a entrenar para realizar ese diagnóstico. [Captura y trazas por fotograma](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/benchmark_v2.py:34>)

## Prueba de integración tras la activación

El predictor verificado en ejecución usó 416 px, confianza 0,10, IoU de NMS
0,50, `nms=True`, `end2end=False`, `BYTETracker` y una sola escala. La API
entregó 0,25 en la configuración del contador.

En un clip sintético conocido de 240 fotogramas, FastAPI finalizó con pedido
correcto e inventario 2 DAMM, 2 TURIA y 2 CACAOLAT. El visor Unity Windows
recibió y decodificó fotogramas del endpoint de RA, con cuatro marcadores
en el último fotograma registrado. React mostró el informe vigente como
YOLO26s. La prueba de Streamlit cargó un pedido de ejemplo por la API.
Estas comprobaciones verifican la integración local y no constituyen una
validación en almacén.
