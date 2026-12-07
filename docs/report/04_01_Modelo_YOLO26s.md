# 4.1. Modelo YOLO26s

**Estado actual.** El perfil predeterminado es `yolo26s-campaign` mediante `models/active.json`. Usa su checkpoint de campaña a 416 px, una escala, confianza del detector 0,10, confianza del contador 0,25, rama one-to-many, NMS IoU 0,50 y ByteTrack. YOLO11n corresponde a V1 y se conserva como referencia histórica.

## Arquitectura y dimensiones verificadas

**El YOLO26s de DAMM usa la rama *one-to-many* con NMS durante la inferencia.** Lo verifiqué ejecutando `Detector.process()` sobre fotogramas del proyecto. Se ejecutaron las ramas `cv2` y `cv3` del Head y comprobé llamadas efectivas a `torchvision.ops.nms` con **IoU 0,50**. En un fotograma, NMS recibió 40 candidatos y conservó 4 antes de ByteTrack.

La comprobación corresponde al checkpoint **`models/candidates/yolo26s-campaign.pt`**, con **Ultralytics 8.4.218** y **PyTorch 2.15.0+cpu**. El checkpoint también registra Ultralytics 8.4.218 como versión de entrenamiento. El perfil `yolo26s-campaign` selecciona este modelo expresamente. En esa comprobación aún se seleccionaba el perfil de campaña expresamente. Desde su activación, es también el arranque predeterminado de la V2. [Perfil YOLO26s](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/profiles/yolo26s-campaign.json>) · [Configuración predeterminada](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/active.json>)

## Resolución de entrada

El perfil usa **`imgsz=416`**, una sola escala y preprocesado rectangular **`rect=True`**. La dimensión exacta del tensor depende de la relación de aspecto. Medí estas dos entradas con el detector del proyecto:

| Imagen original | Tensor que llega a la red, `B × C × H × W` | Posiciones que predice el Head |
|---|---:|---:|
| Cuadrada, 416 × 416 | `1 × 3 × 416 × 416` | 3.549 |
| Fotograma del proyecto, 1280 × 720 | `1 × 3 × 256 × 416` | 2.184 |

Para el report, la formulación precisa es **«inferencia con resolución nominal de 416 píxeles y preprocesado rectangular. El vídeo de 1280 × 720 produce un tensor de entrada de 256 × 416 píxeles»**. [Detector.process()](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/backend/app/detection.py:79>)

## Capas y dimensiones verificadas

La tabla recoge los **24 módulos principales** del checkpoint en orden de ejecución. Las dimensiones son `canales × alto × ancho`, con el tamaño de lote `B=1` omitido. «Anterior» indica la salida del módulo inmediatamente anterior. Así, cada fila permite identificar tanto la entrada como la salida del módulo.

| Nº | Módulo | Entrada desde | Salida cuadrada | Salida vídeo 16:9 |
|---:|---|---|---:|---:|
| 0 | Conv 3×3, stride 2 | Imagen | `32×208×208` | `32×128×208` |
| 1 | Conv 3×3, stride 2 | Anterior | `64×104×104` | `64×64×104` |
| 2 | C3k2 | Anterior | `128×104×104` | `128×64×104` |
| 3 | Conv 3×3, stride 2 | Anterior | `128×52×52` | `128×32×52` |
| 4 | C3k2 | Anterior | `256×52×52` | `256×32×52` |
| 5 | Conv 3×3, stride 2 | Anterior | `256×26×26` | `256×16×26` |
| 6 | C3k2 | Anterior | `256×26×26` | `256×16×26` |
| 7 | Conv 3×3, stride 2 | Anterior | `512×13×13` | `512×8×13` |
| 8 | C3k2 | Anterior | `512×13×13` | `512×8×13` |
| 9 | SPPF | Anterior | `512×13×13` | `512×8×13` |
| 10 | C2PSA | Anterior | `512×13×13` | `512×8×13` |
| 11 | Upsample ×2, vecino más cercano | Anterior | `512×26×26` | `512×16×26` |
| 12 | Concat por canales | 11 y 6 | `768×26×26` | `768×16×26` |
| 13 | C3k2 | Anterior | `256×26×26` | `256×16×26` |
| 14 | Upsample ×2, vecino más cercano | Anterior | `256×52×52` | `256×32×52` |
| 15 | Concat por canales | 14 y 4 | `512×52×52` | `512×32×52` |
| 16 | C3k2, **P3** | Anterior | `128×52×52` | `128×32×52` |
| 17 | Conv 3×3, stride 2 | Anterior | `128×26×26` | `128×16×26` |
| 18 | Concat por canales | 17 y 13 | `384×26×26` | `384×16×26` |
| 19 | C3k2, **P4** | Anterior | `256×26×26` | `256×16×26` |
| 20 | Conv 3×3, stride 2 | Anterior | `256×13×13` | `256×8×13` |
| 21 | Concat por canales | 20 y 10 | `768×13×13` | `768×8×13` |
| 22 | C3k2, **P5** | Anterior | `512×13×13` | `512×8×13` |
| 23 | Detect | 16, 19 y 22 | `7×3549` | `7×2184` |

El **backbone** ocupa los módulos 0–10. La **fusión de características** ocupa 11–22. `Detect` recibe **128, 256 y 512 canales** en P3, P4 y P5, con *strides* **8, 16 y 32**, respectivamente. Estos valores se obtuvieron cargando el [checkpoint de DAMM](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/candidates/yolo26s-campaign.pt>) y midiendo entradas y salidas con *hooks* en PyTorch.

## Head y NMS

En cada escala, el Head que se ejecuta tiene dos salidas:

- **Regresión (`cv2`)**. Dos convoluciones 3×3 con 32 canales intermedios y una convolución 1×1 que entrega **4 valores por posición**. El checkpoint tiene `reg_max=1`.
- **Clasificación (`cv3`)**. Dos bloques con convolución *depthwise* 3×3 y convolución 1×1, con ancho intermedio de 128 canales. La convolución final 1×1 entrega **3 puntuaciones por posición**, una para DAMM, TURIA y CACAOLAT.

Tras decodificar la geometría y reunir las tres escalas, la salida que recibe el posprocesado es **`[1, 7, 2184]`** para el vídeo medido. Los siete canales se componen de **4 valores geométricos y 3 puntuaciones de clase**. El checkpoint contiene ambas ramas de detección. En la ejecución del backend observé `end2end=False` y actividad solo en los módulos *one-to-many*. En esa medición histórica, `nms=None` aplicó el comportamiento predeterminado, que fue **NMS activada**. El perfil actual declara `nms: true` e IoU de NMS 0,50 de forma explícita. [Implementación local de `Detect`](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/nn/modules/head.py:190>) · [Documentación oficial de ambas ramas](https://docs.ultralytics.com/models/yolo26/#dual-head-architecture)

| Parámetro efectivo | Valor |
|---|---:|
| Confianza mínima de candidatos que entran al posprocesado | **0,10** |
| Umbral IoU de NMS | **0,50** |
| NMS agnóstica de clase | `False`, se aplica por clase |
| Máximo de detecciones devueltas por imagen tras NMS | **300** |
| Filtro explícito de clases | Ninguno. El Head tiene las tres clases de DAMM. |
| Umbral de confianza del contador en el perfil | **0,25**, aplicado después, en la lógica de conteo |

La secuencia que corresponde documentar es **YOLO26s *one-to-many* → NMS por clase → ByteTrack → contador de DAMM**. El `0,50` es el IoU de supresión, el `0,10` filtra candidatos del detector y el `0,25` pertenece al contador. [Llamada local a NMS](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/models/yolo/detect/predict.py:55>) · [Perfil de conteo](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/profiles/yolo26s-campaign.json>)

## Auditoría del Head y del postprocesamiento

He comprobado el checkpoint `yolo26s-campaign.pt` con **Ultralytics 8.4.218** y he ejecutado `Detector.process()` sobre un fotograma del proyecto. Capturé la salida del Head, la entrada y salida de NMS y el objeto `Results` inmediatamente antes de ByteTrack. La instrumentación se hizo en memoria, sin modificar archivos ni la configuración del proyecto.

**Resultado principal.** Este perfil usa la rama **one-to-many con NMS**. El Head devuelve `1 × 7 × 2184`, con cuatro coordenadas en formato `xywh` y tres puntuaciones de clase. El detector aplica confianza **`> 0,10`**, NMS por clase con IoU **`0,50`** y un máximo de **300 detecciones por imagen**. El `0,25` del perfil corresponde al umbral de conteo de DAMM. [Perfil `yolo26s-campaign`](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/profiles/yolo26s-campaign.json>) · [Detector.process](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/backend/app/detection.py:79>) · [Configuración del contador](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/backend/app/main.py:82>)

## 1. Head

La rama de regresión devuelve **cuatro distancias directas `(l, t, r, b)`** por posición, en unidades de la cuadrícula del mapa de características. Representan las distancias desde el punto de referencia hasta los lados izquierdo, superior, derecho e inferior del recuadro. El checkpoint tiene `reg_max=1`, por lo que `self.dfl` es `Identity` y esos cuatro valores pasan directamente al decodificador. En la ejecución, el tensor de regresión tenía dimensiones `1 × 4 × 2184` y el de logits de clase `1 × 3 × 2184`. [Head, `reg_max` y `forward_head`](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/nn/modules/head.py:139>)

Para cada celda de columna `j` y fila `i`, `make_anchors` coloca el punto de referencia en **`(j + 0,5, i + 0,5)`**. Las posiciones se recorren por filas y se concatenan por nivel. Verifiqué estos tres mapas a la entrada del Head:

| Nivel | Mapa `B × C × H × W` | Stride | Posiciones |
|---|---:|---:|---:|
| P3 | `1 × 128 × 32 × 52` | 8 | 1.664 |
| P4 | `1 × 256 × 16 × 26` | 16 | 416 |
| P5 | `1 × 512 × 8 × 13` | 32 | 104 |
| **Total** | | | **2.184** |

Si el punto de referencia es `(ax, ay)` y el stride es `s`, `dist2bbox` obtiene primero las esquinas en unidades del mapa. Después, el Head las expresa como centro y tamaño y multiplica por el stride:

```text
x1 = ax − l                 y1 = ay − t
x2 = ax + r                 y2 = ay + b

xc = ((x1 + x2) / 2) × s    yc = ((y1 + y2) / 2) × s
w  = (x2 − x1) × s          h  = (y2 − y1) × s
```

Por tanto, el orden de los siete canales en la salida de inferencia que recibe el postprocesador es **`[xc, yc, w, h, p_DAMM, p_TURIA, p_CACAOLAT]`**. Las cuatro coordenadas están en píxeles de la **entrada con padding**. El Head aplica la sigmoide **independientemente** a cada logit de clase. No hay un canal adicional de *objectness* ni una multiplicación de *objectness* por la puntuación de clase. Verifiqué `end2end=False` y `xyxy=False` en la ejecución. El checkpoint cargado contiene ambas ramas, pero la inferencia observada usa `one2many` y la fusión elimina la rama `one2one` del modelo de inferencia en memoria. [Puntos de referencia y `dist2bbox`](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/tal.py:540>) · [Selección de rama, decodificación y sigmoide](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/nn/modules/head.py:194>) · [Fusión del Head](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/nn/modules/head.py:290>)

## 2. Postprocesamiento antes de ByteTrack

1. **Prefiltrado por confianza.** `non_max_suppression` toma el tensor de inferencia y marca cada posición cuyo **máximo de las tres puntuaciones** es estrictamente mayor que `0,10`. Después transpone el tensor a `1 × 2184 × 7` y conserva las filas marcadas.
2. **Conversión a esquinas y selección de clase.** En las filas supervivientes convierte `xywh` a `xyxy`. Luego, con `multi_label=False`, usa `max` sobre las tres puntuaciones para obtener **una clase y una confianza por recuadro**, y vuelve a comprobar `conf > 0,10`. En esta ejecución `classes=None`, así que no se excluye ninguna de las tres clases por configuración. [Prefiltrado, conversión y clase ganadora](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/nms.py:82>)
3. **NMS por clase.** Con `agnostic_nms=False`, Ultralytics suma temporalmente `id_clase × 7680` a las cuatro coordenadas para separar las clases durante NMS. La operación considera primero el recuadro con mayor confianza y suprime los restantes que se solapan con él con **IoU `> 0,50`**. El IoU es el área de intersección dividida por el área de unión. El proceso se repite en orden descendente. Las clases distintas quedan separadas por el desplazamiento y la salida recupera las coordenadas originales de las filas seleccionadas. En CPU, la ejecución siguió la ruta `torchvision.ops.nms`. El límite previo de `max_nms` es 30.000 candidatos y el límite **posterior** es `max_det=300`. Ninguno de esos dos límites se alcanzó en este fotograma. [Separación por clase y límites](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/nms.py:138>) · [Selección de la implementación de NMS](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/nms.py:160>)
4. **Escalado a la imagen original.** Tras NMS, `construct_result` llama a `scale_boxes` sobre las cuatro columnas `xyxy`. Esta función resta el padding, divide por los factores de escala y recorta los extremos a los límites de la imagen original. [Construcción del resultado](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/models/yolo/detect/predict.py:118>) · [Inversión del padding y la escala](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/ops.py:214>)
5. **Entrega a ByteTrack.** El predictor construye un `Results` para el fotograma, con `orig_img`, `orig_shape`, `names` y `boxes`. Antes del callback de ByteTrack, `Boxes.data` tiene forma **`N × 6`** y cada fila contiene **`[x1, y1, x2, y2, confianza, clase]`** en píxeles originales. En la captura comprobé `boxes.id=None` y `boxes.is_track=False`. El callback del tracker se ejecuta después de construir esos resultados. [Results y Boxes](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/engine/results.py:1002>) · [Callback de seguimiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/trackers/track.py:99>)

### Ejemplo de padding medido

El fotograma de **1280 × 720** se redimensiona con factor `416 / 1280 = 0,325` y queda en **416 × 234**. Con `rect=True`, `LetterBox` aplica el padding mínimo para respetar el stride máximo de 32. Añade **11 píxeles arriba y 11 abajo**, sin padding horizontal, y obtiene **416 × 256**. Al volver al fotograma original, divide ambas `x` por `0,325` y aplica `(y − 11) / 0,325` a ambas `y`. En otros tamaños, `scale_boxes` usa los factores horizontal y vertical derivados de las dimensiones redondeadas. [LetterBox en el predictor](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/engine/predictor.py:228>) · [Cálculo y reparto del padding](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/data/augment.py:1801>)

## 3. Ejecución real

Usé el fotograma de **índice 175**, contando desde cero, del vídeo `Worker_stacking_crates_on_pallet_fb4d5944.mp4`. [Vídeo analizado](<C:/Users/monde/Downloads/Worker_stacking_crates_on_pallet_fb4d5944.mp4>)

| Medición | Resultado observado |
|---|---:|
| Tensor de entrada `B × C × H × W` | `1 × 3 × 256 × 416`, `float32` |
| Tensor de salida del Head | `1 × 7 × 2184` |
| Posiciones de predicción iniciales | **2.184** |
| Candidatos con alguna clase `> 0,10` | **37** |
| Detecciones tras NMS | **4** |
| `Results.boxes.data` antes de ByteTrack | `4 × 6` |

La detección de mayor confianza fue **DAMM**, clase `0`, con **`0,831309`**. En la posición global `1887`, el Head produjo las distancias `(4,2816; 1,5412; 1,5113; 3,5317)`. Esa posición pertenece al mapa con stride 16 y usa el punto de referencia `(15,5; 8,5)`.

| Etapa | Coordenadas de la misma detección |
|---|---|
| Head, `xywh` en entrada con padding | `(225,8377; 151,9238; 92,6877; 81,1673)` |
| Después de NMS, `xyxy` en entrada con padding | `(179,4938; 111,3402; 272,1815; 192,5075)` |
| En `Results.boxes`, `xyxy` en imagen original | `(552,2886; 308,7391; 837,4818; 558,4845)` |

La clase y la confianza se mantuvieron durante el escalado. **Las cuatro detecciones son el resultado medido en ese fotograma**, no una afirmación de que hubiera cuatro cajas físicas. El tamaño del tensor y el número de posiciones son los comprobados para esta entrada rectangular concreta.
