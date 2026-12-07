# Investigación técnica de Manage Data — DAMM RAIA

## 0. Identificación del dataset del checkpoint

**El checkpoint `yolo26s-campaign.pt` se obtuvo refinando YOLO26s con `trainval_yolo26s_targeted`: 409 imágenes de entrenamiento y 25 de validación.** Las 409 imágenes de entrenamiento contienen **1.471 objetos etiquetados**. El YAML de ese entrenamiento no declara un conjunto de test. Las evaluaciones de imagen utilizaron dos conjuntos externos de 25 y 8 imágenes.

La vinculación se puede demostrar con tres evidencias:

1. **Identidad del checkpoint.** El SHA-256 de `models/candidates/yolo26s-campaign.pt` coincide byte por byte con `outputs/v2/experiments/yolo26s-plus150-targeted/weights/best.pt`: `bf1e8bf19047a5f93ababee797b97a1acdc0385b785804e709d62844d2bfa212`. El perfil `yolo26s-campaign` apunta a esa copia. [Perfil](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/profiles/yolo26s-campaign.json>) · [Checkpoint](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/candidates/yolo26s-campaign.pt>)
2. **Configuración registrada.** El `args.yaml` del refinamiento apunta a `trainval_yolo26s_targeted/data.yaml` y toma como inicialización el `best.pt` de `yolo26s-plus150-main`. A su vez, el entrenamiento principal parte de `yolo26s.pt` y declara `trainval_plus150/data.yaml`, con **403 imágenes de train y 25 de validación**. [Argumentos del refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-targeted/args.yaml:1>) · [Argumentos de la fase principal](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-main/args.yaml:1>)
3. **Continuidad del dataset.** Comparé los manifiestos. El manifiesto de `trainval_yolo26s_targeted` contiene todas las filas de `trainval_plus150` sin cambios, seguidas de **seis recortes nuevos, todos en train, con 30 cajas**. Los nombres, hashes de imagen y hashes de etiqueta de validación coinciden con la partición original. También comprobé que el manifiesto histórico `dataset_v1` coincide en `Proyecto DAMM IA`, `Proyecto DAMM RA+IA` y V2. [Manifiesto final](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/split_manifest.json>) · [Registro de los seis recortes](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/audit/yolo26s-targeted/new_groups.json>)

El checkpoint **`yolo26s-hard-pilot` pertenece a experimentos posteriores**. Sus imágenes de ImageGen, los palés densos y las secuencias compuestas de esa ronda quedan fuera de las cifras de `yolo26s-campaign`.

## 1. Collect — Obtención y generación

### Corpus original y referencias

Conté **339 PNG** en `dataset/`. La documentación de entrenamiento los describe como sintéticos. Los registros de generación mencionan **tres fotografías de referencia suministradas**, una por producto. Se utilizaron para reproducir los rasgos físicos de las cajas DAMM, TURIA y CACAOLAT. En los archivos revisados pude identificar las referencias por producto y su función, pero **no pude vincular cada fotografía original con un archivo fuente verificable** ni reconstruir la herramienta, el prompt y la referencia exacta para cada uno de los 339 PNG. Los registros sí identifican **ImageGen** en algunos lotes iniciales, por ejemplo el piloto del agente 03 y el lote del agente 04. [Corpus fuente](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/dataset>) · [Registro del agente 03](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/dataset/agent03_progress.md>) · [Manifiesto del agente 04](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/dataset/agent04_manifest.csv>)

| Familia en el corpus bruto | PNG encontrados | Qué documenta la familia |
|---|---:|---|
| `agent01_*` | 20 | Cajas individuales y negativos |
| `agent02_*` | 55 | Varias cajas de la misma referencia |
| `agent03_*` | 32 | Combinaciones de dos o tres referencias |
| `agent04_*` | 36 | Diferentes dificultades visuales y degradaciones de cámara |
| `agent05_*` | 36 | Oclusiones y una escena de colocación |
| `img_*` | 50 | Familia previa sin trazabilidad de generación individual completa |
| `realistic_*` | 50 | Familia previa sin trazabilidad de generación individual completa |
| `single_*` | 60 | 20 archivos por nombre de producto |
| **Total** | **339** | **Archivos fuente, antes de aprobar etiquetas** |

Los CSV de los cinco agentes contienen **4, 9, 4, 7 y 4 registros**, respectivamente. Son registros parciales y el número de PNG de cada prefijo es mayor. Tampoco se pueden interpretar los códigos `p1`, `p2` y `p3` como clases YOLO: por ejemplo, `p1` significa DAMM en el registro del agente 01 y TURIA en el del agente 02. La clase se decidió mirando el producto. [Manifiesto del agente 01](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/dataset/agent01_manifest.csv>) · [Registro del agente 02](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/dataset/agent02_progress.md>) · [Documentación V1](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/README.md:5>)

### Qué se intentó representar

Los registros describen cámara elevada desde el toro, vistas oblicuas y algunas más próximas a cenitales, cajas centradas o descentradas, rotaciones, palés completos o recortados y distintas distancias. Se buscó variar la iluminación fría y cálida, sombras, reflejos, ruido, compresión y desenfoque. También se contemplaron cajas del fondo, horquillas, film, palés vacíos, apilado, manos y oclusión entre cajas. Algunos documentos son **objetivos de generación**. Por ejemplo, el registro del agente 05 enumera retiradas y recolocaciones previstas. Eso no demuestra que esas acciones estén representadas con la frecuencia indicada en el dataset final. [Registro de oclusiones y picking](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/dataset/agent05_progress.md>) · [Registro experimental V2](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/docs/V2-experimentos.md>)

**Motivo documentado:** el diseño buscaba reproducir el encuadre del toro y cubrir condiciones difíciles con escenas variadas y etiquetables. **Límite de la evidencia:** no encontré una justificación original completa del recurso a datos sintéticos ni evidencia de que se incorporaran fotografías industriales reales al entrenamiento. Las fotos de referencia, los PNG sintéticos base, sus derivados y los vídeos de prueba cumplen funciones distintas.

### Reconstrucción de la ampliación

| Etapa | Train | Val | Qué se añadió o reutilizó |
|---|---:|---:|---|
| V1 / `original_trainval` | 112 | 25 | Parte de las 162 imágenes aprobadas. Otras 25 quedaron en test |
| `expanded_trainval` | 224 | 25 | 112 derivados de train. Una variante por imagen |
| `recovery_trainval` | 241 | 25 | 17 imágenes fuente recuperadas mediante revisión visual. Otras 8 se reservaron para el test difícil |
| `refined_trainval` | 253 | 25 | 12 imágenes recuperadas más, con 91 cajas |
| `trainval_plus150` | 403 | 25 | 150 derivados de 101 imágenes madre, con 623 cajas y 20 negativos |
| **`trainval_yolo26s_targeted`** | **409** | **25** | **6 recortes de escenas recuperadas, con 30 cajas** |

La composición final de train, contada a partir del manifiesto y los TXT, es **112 imágenes V1 con 305 cajas + 112 derivados básicos con 305 cajas + 29 recuperadas con 208 cajas + 150 derivados del lote ampliado con 623 cajas + 6 recortes con 30 cajas**. Son **147 grupos registrados de train**. Un grupo identifica una relación de procedencia o similitud registrada, por lo que 409 archivos no equivalen a 409 escenas independientes. [Manifiesto del lote +150](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_plus150/batch_manifest.json>) · [Inventario histórico V2](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/audit/inventory.csv>)

Los vídeos históricos se usaron para **selección operativa o evaluación del conteo**. Los dos vídeos de desarrollo intervinieron en la selección del perfil. El tercero se reservó para contrastarlo después. No encontré fotogramas de esos vídeos incorporados en la genealogía del dataset final. Hay además una prueba de integración V1 que repite **60 veces una imagen estática del test**. Ese vídeo comprueba la integración, pero aporta una sola escena y reutiliza material del test. [Script de selección y evaluación](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/run_yolo26s_long_followup.py:64>) · [Procedencia de la prueba de integración V1](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/integration_v1/provenance.json>)

## 2. Explore — Estadísticas calculadas sobre imágenes y TXT

Las cifras de esta sección proceden de los **archivos presentes en disco**. Los porcentajes de la primera tabla se calculan sobre los objetos etiquetados de cada fila. Una imagen puede aparecer en el recuento de presencia de varias clases.

| Partición | Imágenes | Objetos | DAMM `0` | TURIA `1` | CACAOLAT `2` |
|---|---:|---:|---:|---:|---:|
| Train | 409 | 1.471 | 533 · 36,23 % | 451 · 30,66 % | 487 · 33,11 % |
| Validation | 25 | 81 | 32 · 39,51 % | 18 · 22,22 % | 31 · 38,27 % |
| **Train + Validation** | **434** | **1.552** | **565 · 36,40 %** | **469 · 30,22 %** | **518 · 33,38 %** |
| Test original externo | 25 | 59 | 12 · 20,34 % | 33 · 55,93 % | 14 · 23,73 % |
| Test difícil externo | 8 | 48 | 16 · 33,33 % | 20 · 41,67 % | 12 · 25,00 % |

| Partición | Imágenes con DAMM / TURIA / CACAOLAT | Negativas | Una clase | Varias clases | Mín. / máx. cajas | Media / mediana |
|---|---:|---:|---:|---:|---:|---:|
| Train | 206 / 197 / 209 | 26 | 249 | 134 | 0 / 12 | 3,60 / 3 |
| Validation | 13 / 12 / 13 | 1 | 15 | 9 | 0 / 10 | 3,24 / 3 |
| Test original | 9 / 14 / 11 | 0 | 20 | 5 | 1 / 5 | 2,36 / 2 |
| Test difícil | 4 / 5 / 3 | 1 | 4 | 3 | 0 / 9 | 6,00 / 6 |

Por número de objetos, train está relativamente repartido entre marcas, con una diferencia de **5,57 puntos porcentuales** entre la más y la menos representada. Validation tiene menos instancias de TURIA y el test original está dominado por esa clase. El test difícil concentra escenas más densas. **El equilibrio por clase no mide el equilibrio por escena**, especialmente con derivados de una misma imagen.

### Tablas listas para graficar

**Número de imágenes por cantidad exacta de cajas**

| Partición \ cajas | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 26 | 128 | 23 | 66 | 36 | 30 | 37 | 8 | 16 | 14 | 8 | 11 | 6 |
| Validation | 1 | 11 | 0 | 2 | 3 | 2 | 4 | 0 | 1 | 0 | 1 | 0 | 0 |
| Test original | 0 | 11 | 3 | 4 | 5 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Test difícil | 1 | 0 | 0 | 0 | 1 | 0 | 3 | 0 | 1 | 2 | 0 | 0 | 0 |

**Centros de las cajas.** Cada serie contiene frecuencias en cinco intervalos de ancho 0,20, desde `0–0,20` hasta `0,80–1`. El eje `x` parte de la izquierda y el `y`, de arriba. Son distribuciones marginales por eje.

| Partición | Centro X | Centro Y |
|---|---|---|
| Train | 30 / 378 / 633 / 393 / 37 | 99 / 542 / 532 / 287 / 11 |
| Validation | 0 / 24 / 35 / 21 / 1 | 5 / 28 / 36 / 12 / 0 |
| Test original | 3 / 13 / 29 / 14 / 0 | 0 / 31 / 25 / 3 / 0 |
| Test difícil | 0 / 13 / 22 / 13 / 0 | 2 / 19 / 22 / 5 / 0 |

**Tamaño de las cajas.** El área es `w × h` en coordenadas YOLO. Cada cifra cuenta objetos, no imágenes.

| Partición | Área <1 % | 1–2,5 % | 2,5–5 % | 5–10 % | 10–20 % | ≥20 % |
|---|---:|---:|---:|---:|---:|---:|
| Train | 13 | 81 | 484 | 619 | 159 | 115 |
| Validation | 1 | 6 | 28 | 30 | 6 | 10 |
| Test original | 0 | 1 | 19 | 32 | 1 | 6 |
| Test difícil | 0 | 8 | 23 | 16 | 1 | 0 |

| Partición | Anchura / altura normalizadas, medianas | Área mediana | Relación ancho/alto en píxeles, mediana | Relación, rango |
|---|---:|---:|---:|---:|
| Train | 0,1925 / 0,3211 | 5,90 % | 1,0005 | 0,2265–2,8780 |
| Validation | 0,1809 / 0,3026 | 5,55 % | 0,9744 | 0,5222–1,4001 |
| Test original | 0,1800 / 0,3296 | 6,10 % | 1,0211 | 0,7502–1,6008 |
| Test difícil | 0,1612 / 0,2444 | 4,48 % | 1,0758 | 0,5759–2,3514 |

Para graficar relaciones de aspecto en píxeles, con cortes `0 / 0,75 / 1 / 1,333333 / 2 / ∞`, los recuentos son **137/594/512/200/28** en train, **3/47/29/2/0** en validation, **0/24/32/3/0** en test original y **5/14/15/10/4** en test difícil. La relación se calculó como `(w × ancho_imagen)/(h × alto_imagen)`, porque dividir directamente `w/h` mezcla la forma de la caja con la relación de aspecto de la imagen.

### Resolución, formato y revisión visual

Los **467 archivos inspeccionados son PNG**. Las resoluciones corresponden a los archivos guardados, antes del redimensionado de Ultralytics.

| Partición | Resolución en píxeles, ancho × alto, y frecuencia |
|---|---|
| Train | `1672×941` 130, `896×504` 108, `1536×1024` 68, `1448×1086` 19, `1369×1149` 16, `896×597` 16, `896×672` 16, `1086×1448` 5, `672×896` 4, `1673×940` 3. Con 2 cada una: `1595×986`, `1199×1312`, `1671×941`, `1594×987`, `1312×1199`, `1542×1020`, `896×503`, `896×554`. Con 1 cada una: `1087×776`, `1050×739`, `1062×980`, `1160×859`, `838×755`, `1008×927`, `896×505`, `819×896`. |
| Validation | `1672×941` 9, `1536×1024` 9, `1448×1086` 5, `1199×1312` 1, `1086×1448` 1 |
| Test original | `1672×941` 20, `1369×1149` 2, `1536×1024` 2, `1586×992` 1 |
| Test difícil | `1672×941` 6, `1448×1086` 2 |

Inspeccioné una muestra visual dirigida de **diez imágenes**, con escenas individuales, mixtas, apiladas, ocluidas, negativas y de evaluación. Se ven horquillas, distintas inclinaciones de cámara, pasillos, palés a varias distancias, brillos del suelo, cajas abiertas y manipulación con manos. La muestra sirve para identificar ejemplos y contrastar la intención de los lotes. La frecuencia de oclusiones, los ángulos efectivos y el realismo físico de todo el conjunto requerirían un etiquetado específico adicional.

| Ejemplo inspeccionado | Qué muestra |
|---|---|
| [DAMM individual, train](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/images/train/agent01_individual_p1_0001.png>) | Una DAMM abierta, centrada sobre el palé, con frente y contenido visibles |
| [Tres TURIA, train](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/images/train/agent02_same_p1_0001.png>) | Tres cajas del mismo producto y sus límites visibles desde arriba |
| [Recorte de manipulación, train](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/images/train/target_agent05_occlusion_0019.png>) | Una DAMM manipulada con las manos y una CACAOLAT detrás |
| [Derivado +150, train](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/images/train/v2new_001_occlusion.png>) | Palé denso con las tres referencias. Ejemplo de una transformación sobre una escena existente |
| [Negativo, train](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/images/train/agent01_negative_0002.png>) | Palé vacío con horquillas y elementos del almacén |
| [Escena mixta, validation](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/images/val/agent04_difficult_low_0030.png>) | Varias cajas, pasillo industrial y vista elevada más distante |
| [Negativo, test difícil](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/difficult_test/images/test/agent01_negative_0005.png>) | Contenedor azul, carga envuelta y suelo industrial |

## 3. Clean — Control de calidad

### A. Operaciones históricas que constan en los registros

- **Cribado del corpus original.** El registro visual contiene 339 filas: **162 aceptadas y 177 pendientes de revisión**. Se corrigieron contornos y clases que podían determinarse, se añadieron cajas ausentes y se excluyeron escenas con instancias del fondo dudosas, oclusiones o recuadros fusionados o incompletos. Los cuatro negativos de V1 se aprobaron explícitamente con TXT vacío. Las imágenes pendientes quedaron fuera de los splits. [Registro de revisión](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/annotations/v1/review.json>) · [Decisiones de corrección](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/annotations/v1/decisions.json>)
- **Revisión de la generación.** Hay ejemplos documentados en los que se pidió una cantidad y se registró otra tras inspeccionar las cajas realmente visibles. El agente 02 dejó constancia de dos imágenes con **9 cajas verificables** frente a las 11 y 12 solicitadas. [Incidencias del agente 02](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/dataset/agent02_progress.md>)
- **Recuperación y cuarentena.** La primera revisión V2 aprobó 25 fuentes, repartidas en 17 para train y 8 para el test difícil, y registró cuatro en cuarentena. La iteración siguiente añadió 12 fuentes revisadas. El CSV histórico queda en **136 pendientes** tras esa recuperación. Las seis fuentes del refinamiento YOLO26s aún figuran como `pending` en ese CSV antiguo. Su admisión posterior se acredita con los seis **recortes** del manifiesto final. El listado histórico de pendientes y la composición final describen momentos distintos. [Inventario V2](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/audit/inventory.csv>) · [Importador de revisiones](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/import_review_v2.py:21>)
- **Control de etiquetas y derivados.** Los scripts validan clase, dimensiones y límites. En el lote +150 se reintenta una transformación si pierde alguna caja o deja una caja de menos de 5 píxeles en alguna dimensión. Se cotejan hashes, se comprueba que el resultado se puede leer y se guardan hojas de control. El refinamiento final excluye mediante recorte estanterías con cajas ambiguas. [Validaciones del lote +150](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/generate_plus150.py:140>) · [Recortes del refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/prepare_yolo26s_targeted.py:17>)

### B. Comprobaciones nuevas de esta auditoría

En train, validation y ambos tests detecté **cero imágenes ilegibles, cero imágenes sin TXT, cero TXT huérfanos, cero discrepancias con los SHA-256 del manifiesto, cero filas duplicadas dentro de un mismo TXT y cero etiquetas con formato, clase, valores finitos o geometría inválidos**. Para el límite de las cajas usé una tolerancia de `10⁻⁶`, por el redondeo de coordenadas normalizadas.

Calculé también los SHA-256 del corpus bruto y confirmé **seis pares de PNG idénticos**. En los cuatro conjuntos auditados encontré dos pares conservados **dentro de su propia partición**, con TXT idénticos:

| Partición | Par exacto | Consecuencia |
|---|---|---|
| Validation | `agent03_mix_p1_p2_p3_0008.png` y `realistic_042.png` | La misma imagen y sus 6 cajas se evalúan dos veces |
| Test original | `agent02_same_p1_0019.png` y `realistic_048.png` | La misma imagen y sus 2 cajas se evalúan dos veces |

Eso afecta al peso de esas escenas en las métricas. Las 25 imágenes de cada uno de esos splits representan **24 archivos visualmente únicos por SHA-256**. En train final y test difícil no encontré PNG idénticos dentro del mismo conjunto.

### C. Qué queda sin verificar

Una auditoría geométrica del TXT no comprueba si **todas** las cajas visibles están etiquetadas, si los límites corresponden al contorno correcto o si la marca coincide con la apariencia en las 467 imágenes. La documentación identifica la revisión V1 como revisión por agente visual. No encontré constancia de doble anotación independiente ni una métrica de acuerdo entre anotadores. Tampoco pude reconstruir todos los intentos de generación rechazados, los PNG descartados antes de guardarse ni sus prompts exactos.

## 4. Prepare — Etiquetado y preparación

### De las propuestas al formato YOLO

1. **Propuestas automáticas V1.** `propose_annotations.py` ejecuta YOLO-World con `yolov8s-worldv2.pt` y las consultas `red plastic bottle crate`, `black plastic bottle crate` y `yellow plastic bottle crate`. Guarda propuestas en `xyxy` normalizado, con clase y confianza. La configuración del script es 768 px, confianza 0,12 e IoU de NMS 0,40, con NMS agnóstico para generar candidatos. Encontré propuestas registradas para las 339 imágenes. [Generación de propuestas](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/propose_annotations.py:15>)
2. **Cribado y revisión visual.** `review_annotations.build()` filtra propuestas de confianza inferior a 0,30 y solapamientos IoU superiores a 0,45 con candidatos ya seleccionados. El código local aplica una heurística HSV al recorte para sugerir DAMM, CACAOLAT o TURIA según el color. Después, `materialize()` aplica las decisiones de conservar, corregir clase, añadir cajas o excluir la imagen. Aunque el README menciona YOLO-World y CLIP, el paso explícito de propuesta de marca que pude seguir en ese script es **HSV**. La decisión final consta en los archivos de revisión. [Cribado de candidatos](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/review_annotations.py:24>) · [Materialización de etiquetas](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/review_annotations.py:100>)
3. **Anotación manual V2.** Las recuperaciones registran contornos rectangulares de la parte visible identificable de cada caja. En los seis recortes finales, `prepare_yolo26s_targeted.py` contiene las cajas `xyxy` y las ventanas de recorte medidas sobre cuadrículas de revisión de 600 × 400. Traslada las ventanas a la resolución fuente, limita las cajas al recorte, convierte a centro y tamaño normalizados y escribe el TXT con ocho decimales. [Preparación de los seis recortes](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/prepare_yolo26s_targeted.py:31>)

Cada instancia se escribe como `clase xc yc w h`. Para esquinas en píxeles `(x1,y1,x2,y2)` y una imagen de ancho `W` y alto `H`:

```text
xc = (x1 + x2) / (2W)       yc = (y1 + y2) / (2H)
w  = (x2 - x1) / W          h  = (y2 - y1) / H
```

### Transformaciones guardadas en el dataset

| Generación | Transformación y efecto sobre las etiquetas |
|---|---|
| **112 variantes básicas** | `prepare_v2.transform()` aplica 36 cambios de luz/color, 41 degradaciones de vídeo y 35 desenfoques diagonales. Conserva la geometría y copia el TXT. La semilla por imagen sale de los primeros 12 dígitos hexadecimales del SHA-256 de la fuente. [Transformaciones básicas](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/prepare_v2.py:40>) |
| **150 variantes +150** | Selección de madres revisadas por perspectiva, semilla `20261205` y semilla individual archivada. Redimensiona el lado mayor a 896, y aplica rotación, zoom y desplazamiento. Transforma las cuatro esquinas de cada caja, obtiene la envolvente rectangular, recorta al lienzo y renormaliza. Algunas familias añaden exposición, dominante, gradiente, desenfoque, ruido y compresión JPEG intermedia. Las salidas se guardan como PNG. [Generador +150](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/generate_plus150.py:35>) |
| **6 recortes finales** | Cambian el encuadre de seis imágenes recuperadas, excluyen fondo ambiguo y generan nuevas etiquetas relativas al recorte. |

**Matiz importante para el report:** los 40 derivados llamados `occlusion` seleccionan escenas fuente apropiadas y les aplican reencuadre y cambios fotométricos. El código de esa rama **no dibuja oclusores nuevos**. El lote tiene 40 `occlusion`, 30 `lighting`, 25 `video`, 25 `reframe`, 20 `negative` y 10 `control`. Los negativos proceden de fuentes ya anotadas como negativas.

Estas operaciones son **preparación offline** y producen archivos que existen en disco. La configuración de Ultralytics del refinamiento registra, por separado, resolución de entrenamiento 416, variaciones HSV, rotación de hasta 10°, traslación `0,05`, escala `0,20` y `fliplr=0,5`. `mosaic` y `mixup` figuran en `0,0`. Esas opciones corresponden a **Train Models**. No las he contado como imágenes adicionales del dataset. [Configuración de aumentos del entrenamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-targeted/args.yaml:96>)

### YAML y ejemplo concreto

Este es el contenido del [YAML que utilizó el refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/data.yaml>):

```yaml
names:
  0: DAMM
  1: TURIA
  2: CACAOLAT
path: C:\Users\monde\VSCodeProjects\Proyecto DAMM RAIA V2 YOLO26m\outputs\v2\datasets\trainval_yolo26s_targeted
train: images/train
val: images/val
```

La estructura tiene `images/train`, `images/val`, `labels/train` y `labels/val`. Cada PNG se empareja por su nombre base con el TXT de la misma partición.

**Ejemplo:** el [PNG `target_agent05_occlusion_0019.png`](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/images/train/target_agent05_occlusion_0019.png>) mide **1160 × 859 píxeles**. El [TXT emparejado](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/labels/train/target_agent05_occlusion_0019.txt>) contiene exactamente:

```text
2 0.39543269 0.16438356 0.26682692 0.32328767
0 0.26682692 0.51369863 0.41826923 0.55068493
```

La primera fila corresponde a la **CACAOLAT amarilla** que se ve detrás. Su centro está en `(0,39543269; 0,16438356)` y su tamaño es `(0,26682692; 0,32328767)` respecto a la anchura y altura del recorte. Aplicando la conversión inversa, su caja en píxeles es aproximadamente **`xyxy = (303,94; 2,35; 613,46; 280,06)`**. La segunda fila corresponde a la **DAMM roja** manipulada en primer plano, con centro `(0,26682692; 0,51369863)` y tamaño `(0,41826923; 0,55068493)`.

## 5. Split — División y riesgo de fuga

### Cómo se hizo la división

La V1 usa un **holdout fijo por grupos**. `prepare()` une grupos si las imágenes comparten SHA-256 o superan el criterio de similitud perceptual, definido como distancia Hamming **dHash ≤6 o pHash ≤8**. Baraja los grupos con **semilla 42 por defecto** y asigna aproximadamente 70 % a train, 15 % a val y el resto a test. Comprueba que cada partición incluya las tres clases. El código no estratifica para igualar el número de instancias de cada marca. La división materializada fue **112/25/25**, equivalente a **69,14 % / 15,43 % / 15,43 %** por archivos. [Método de división V1](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/prepare.py:100>) · [Manifiesto histórico](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/dataset_v1/split_manifest.json>)

La V2 **heredó esa validación y ese test original**. Las 112 variantes básicas, el lote +150 y los seis recortes se añadieron a train después de fijar la separación. Los derivados heredan el grupo de la madre. Los ocho archivos del test difícil se reservaron explícitamente por nombre al importar las recuperaciones. No consta validación cruzada para esta campaña. El YAML del test difícil contiene referencias a carpetas de train y val por requisitos del cargador, pero el script de campaña lo usa con `split=test` y los `args.yaml` de entrenamiento apuntan a otros YAML. [Reserva del test difícil](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/import_review_v2.py:12>) · [YAML del test difícil](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/difficult_test/data.yaml>)

| Denominador | Train | Validation | Test original | Test difícil |
|---|---:|---:|---:|---:|
| **434 imágenes del YAML final** | 409 · 94,24 % | 25 · 5,76 % | Fuera del YAML | Fuera del YAML |
| **467 imágenes inventariadas contando pruebas externas** | 409 · 87,58 % | 25 · 5,35 % | 25 · 5,35 % | 8 · 1,71 % |

El segundo renglón es un inventario conjunto para el report. La separación histórica se hizo sobre imágenes fuente agrupadas. Los porcentajes actuales cambiaron porque los derivados se añadieron exclusivamente a train.

### Auditoría de *data leakage*

| Qué comprobé | Resultado |
|---|---|
| SHA-256 de imagen entre las cuatro particiones | **Cero coincidencias cruzadas** |
| Grupos registrados entre particiones | **Cero grupos compartidos** |
| Archivos madre declarados en el manifiesto | **Cero cruces** entre las particiones |
| Similitud perceptual con la receta histórica de `prepare.py` | **Cero pares cruzados** para dHash ≤6 o pHash ≤8 |
| Duplicados exactos dentro de una partición | Un par en validation y un par en test original |
| Referencia fotográfica, sesión de generación o semilla compartida | Trazabilidad incompleta para el corpus original. No pude verificar independencia por estos criterios |

Los hashes perceptuales comprueban similitud de imagen. Tienen cobertura limitada frente a recortes fuertes, composiciones y diferentes generaciones que comparten referencia o escena. **La conclusión defendible es que no encontré fuga cruzada por los mecanismos verificables**, con la salvedad de que la procedencia original no está registrada imagen por imagen.

Sobre la **separación de decisiones**, `yolo26s-selection.json` declara que se eligió el perfil con validación y dos vídeos de desarrollo. El script guarda esa elección antes de evaluar los tests de imagen y el tercer vídeo. Los dos tests de imagen ya se habían usado en comparativas de iteraciones previas del proyecto. Por tanto, estuvieron separados del entrenamiento y del ranking de esta campaña, aunque **ya eran conocidos a escala del proyecto**. Una evaluación industrial independiente sigue siendo una validación distinta. [Selección registrada](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-selection.json>) · [Comparativas históricas](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/docs/V2-experimentos.md>)

## 6. Resumen y trazabilidad para preparar el apartado 4.2

```mermaid
flowchart TD
    A["Tres fotos de producto y 339 PNG sintéticos fuente"] --> B["YOLO-World, cribado visual y corrección de etiquetas"]
    B --> C["162 PNG aprobados con TXT YOLO"]
    C --> D["Split V1 por grupos: 112 train, 25 val, 25 test"]
    D --> E["Train: +112 derivados y +29 recuperaciones"]
    D --> F["25 val congeladas y 25 test original externo"]
    E --> G["refined_trainval: 253 train"]
    G --> H["generate_plus150.py: 403 train"]
    H --> I["prepare_yolo26s_targeted.py: 409 train"]
    F --> I
    H --> J["YOLO26s principal"]
    J --> K["Refinamiento desde best.pt"]
    I --> K
    K --> L["yolo26s-campaign.pt, verificado por SHA-256"]
    E --> M["8 fuentes recuperadas reservadas como test difícil"]
```

En el diagrama, la conexión de las **25 val congeladas** con el dataset de refinamiento representa únicamente validation. El test original permanece externo.

**Cronología reconstruida.** Los registros de los lotes de generación del **23 de noviembre de 2026** describen los pilotos por escenario. La V1 revisó los 339 PNG, materializó 162 etiquetas aprobadas y fijó el split. V2 copió esa base, creó 112 variantes de train, recuperó imágenes pendientes y reservó el test difícil. Después creó el lote +150. La campaña YOLO26s entrenó su fase principal con 403 imágenes y refinó con 409. La coincidencia de SHA-256 cierra la trazabilidad hasta el checkpoint documentado. La semilla `20261205` del lote +150 identifica la generación reproducible del script. Por sí sola no acredita una fecha de ejecución.

| Decisión técnica | Motivo documentado o inferido |
|---|---|
| Agrupar imágenes por procedencia y similitud antes de dividir | **Documentado en código.** Mantener duplicados y escenas relacionadas en el mismo split |
| Conservar validation y test original de V1 | **Documentado y comprobado.** Comparar iteraciones sobre los mismos archivos |
| Generar derivados solo desde train | **Documentado y comprobado.** Proteger los conjuntos reservados y variar las condiciones de imagen |
| Usar TXT vacío para negativos revisados | **Documentado en código.** Distinguir un negativo confirmado de una imagen pendiente de etiquetar |
| Añadir seis recortes con cajas visibles y excluir estanterías ambiguas | **Documentado.** Obtener ejemplos focalizados de una caja vista por varias caras, apilado y oclusión |
| Interpretar 409 imágenes como cobertura de muchas escenas independientes | **Inferencia limitada.** Hay 147 grupos registrados y 262 derivados básicos o +150. El volumen de archivos sobrestima la cantidad de escenas independientes |

Para **4.2**, usaría la genealogía hasta `trainval_yolo26s_targeted`, las tablas auditadas, el ejemplo de TXT y la separación de ambos tests. Para **4.5**, dejaría la comparación de iteraciones. El registro de argumentos vincula `yolo26m-pilot` con `pilot`, el control original con `original_trainval`, los ensayos ampliados de YOLO11n y YOLO26m con `recovery_trainval`, `yolo26m-refined` y `yolo26s-speed` con `refined_trainval`, y las dos continuaciones +150 de YOLO26m con `trainval_plus150`. El ajuste `yolo26m-stack416` usa otro conjunto, `stack_localization_trainval`. El piloto posterior `yolo26s-hard-pilot` y sus nuevas imágenes también deben quedar identificados por separado. [Configuraciones históricas de experimentos](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments>) · [Informe del piloto posterior](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/docs/V2-piloto-escenas-dificiles.md>)

**Limitaciones que deben acompañar a las cifras:** dominio sintético, trazabilidad parcial de las imágenes fuente y los prompts, concentración de objetos en ciertas posiciones y escalas, test difícil de solo ocho imágenes, ausencia de negativos en el test original y un duplicado exacto dentro de validation y otro dentro del test original. La auditoría fue de solo lectura y no se entrenó ningún modelo.
