# 5. Investigación técnica del backend de verificación · DAMM RAIA

Documento de trabajo para el report. Las referencias backend y librería indicadas como archivo:línea se refieren a esta copia de la V2. Las rutas cortas se resuelven desde la raíz del proyecto. Se distinguen **lectura del código**, **replay nuevo**, **registro histórico** y **ejemplo ilustrativo**. El capítulo 4 contiene la arquitectura, entrenamiento y AP de YOLO. Aquí se analiza cómo una observación acaba, o no, convertida en una unidad de inventario.

## A. Arquitectura y entradas

### A.1. Configuración identificada e inventario de componentes

`models/active.json` selecciona `models/profiles/yolo26s-campaign.json`: pesos `models/candidates/yolo26s-campaign.pt`, versión `v2-yolo26s-campaign`, tamaño 416, una escala, confianza detector 0,10, contador 0,25, NMS activada (rama one-to-many) e IoU de NMS 0,50. Ultralytics 8.4.218. El hash esperado y comprobable es `bf1e8bf19047a5f93ababee797b97a1acdc0385b785804e709d62844d2bfa212`. El override documentable es `DAMM_MODEL_PROFILE`; sin override se lee el perfil activo. `model_settings` acepta también configuraciones antiguas con los pesos directamente en active.json y fallback manual a best.pt si falta el activador. Restringe los pesos al directorio models, valida el perfil, tamaño múltiplo de 32 entre 128 y 1536 y umbrales de configuración. No se usó hard-pilot como predeterminado. YOLO11n queda como referencia histórica.

| Módulo | Entrada, llamada y salida | Uso |
|---|---|---|
| [main.py](../../backend/app/main.py) | FastAPI, Pydantic, rutas, uploads y sesiones en memoria, comprobación del modelo, control y descargas | Entrada del backend |
| [model_config.py:9](../../backend/app/model_config.py#L9) | Entorno y JSON → ruta/versionado/parámetros | Activo |
| [orders.py:14](../../backend/app/orders.py#L14) y [products.json](../../backend/app/config/products.json) | Fichero/pedido serializado → catálogo y Order validado | Activo |
| [processing.py:18](../../backend/app/processing.py#L18) | OpenCV extrae metadatos. Session coordina detector, contador, verificador, anotación y persistencia | Activo |
| [detection.py:12](../../backend/app/detection.py#L12) | Carga Ultralytics y adapta Results/Boxes de ByteTrack a registros Detection | Activo |
| [color_support.py:7](../../backend/app/color_support.py#L7) | Caja sobre imagen BGR → indicio local de color | Activo |
| [multiscale.py:4](../../backend/app/multiscale.py#L4) | Dos listas sin tracking → corroboración de débiles | Opcional, desactivado |
| [counting.py:69](../../backend/app/counting.py#L69) y [counting.json](../../backend/app/config/counting.json) | Detections + ROI + tiempo → identidades lógicas y eventos | Activo |
| [verification.py:7](../../backend/app/verification.py#L7) | Pedido + eventos → inventario, alertas, resultado | Activo con comparación por cantidades |
| [ar.py:6](../../backend/app/ar.py#L6) | Inventario + pedido + cajas visibles confiables → marcadores de un frame | Activo |
| [metrics_history.py](../../backend/app/metrics_history.py), [evaluation_config.py](../../backend/app/evaluation_config.py) | Historial y hash de configuración/pipeline | API de métricas, fuera del ciclo de inferencia |
| `Session.demo_event`, `Verification(check_sequence=True)` | Fixture sin detección y verificación secuencial opcional de la clase | La API conserva simulación explícita. Sesión ordinaria desactiva secuencia |

### A.2. Arranque, pedidos y vídeos

Al importar `main.py` se crea FastAPI y el directorio de uploads. `GET /api/model` verifica compatibilidad explícitamente y libera esa instancia. `POST /api/sessions` comprueba el modelo de nuevo y arranca un worker. Este crea su propio Detector con estado de tracking nuevo. La carga no usa pesos genéricos descargados como fallback. `load_detector` compara tarea detect y el mapa ID→nombre con el catálogo, fija seis hilos Torch y elige CUDA 0 si está disponible o CPU. Las dos cargas en la creación constituyen validación y ejecución separadas. Un cambio externo de configuración justo entre ambas podría producir divergencia porque el worker vuelve a leerla.

Pedido, `main.py:200–217`, `orders.py:14–81`. Tope 2 MiB (413). JSON valida directamente `{order_id,items}`. CSV/TXT detecta separador coma, punto y coma o tabulador en los primeros 4096 caracteres y lee UTF-8 con BOM opcional. XLSX con openpyxl usa la hoja activa, primera fila como cabecera, valores calculados disponibles y omite filas vacías. Los formatos tabulares toman el ID del nombre base y convierten secuencia y cantidad si tienen representación entera. PDF y pedidos inválidos dan 422. Se prohíben campos extra, hay de 1 a 1000 líneas, ID de 1 a 150 caracteres, ubicación de 1 a 100, cantidad entera 1–10000 y secuencia entera positiva única y creciente, sin reordenar. Se admite SKU repetido. SKU y nombre deben corresponder al catálogo (nombre comparado sin distinción de mayúsculas). La ubicación se guarda y muestra, sin corroborar la posición física del picking. El flujo recibe ficheros, sin integración SAP en estas rutas.

| ID neuronal | SKU | Producto | Color visual de recuadro | Indicio HSV |
|---:|---|---|---|---|
| 0 | SKU-001 | DAMM | #ab253c | red |
| 1 | SKU-002 | TURIA | #668aaf | dark |
| 2 | SKU-003 | CACAOLAT | #d7a334 | yellow |

[Pedido de ejemplo 2](../../examples/order_2.json): ID PEDIDO-002, líneas `(1,A-01-02,SKU-001,DAMM,1)`, `(2,A-02-04,SKU-002,TURIA,2)`, `(3,B-01-03,SKU-003,CACAOLAT,1)`. Esperados por SKU 1/2/1, total 4. Es un fichero de ejemplo, no un registro comercial.

Vídeo, `main.py:220–251`, `processing.py:18–42`. Extensiones MP4, AVI, MOV, MKV y WebM, escritas por bloques de 1 MiB bajo UUID. Límite 2 GiB. La extensión no garantiza codec compatible. OpenCV abre el archivo y exige lectura del primer frame, FPS > 0, total > 0 y área ≤ 3840×2160 px. La previsualización JPG se genera con el primer frame. Se devuelven UUID, nombre, ancho, alto, FPS, frames, duración estimada total/FPS y ruta de preview. Si falla, 422 y se borra el vídeo parcial. El modo `real` significa analizar un **archivo** mediante inferencia real. No abre un stream de cámara. Simulación no usa detector, tiene 24 pasos a 1 FPS nominal y eventos fijos.

La sesión recibe Order, modo, ID de vídeo, ROI, overrides de conteo y auto_advance. `StartRequest` requiere 3–16 puntos normalizados finitos, polígono convexo ordenado sin cruces y área ≥0,01. Solo admite claves de defaults y valores positivos finitos. Campos *_frames enteros ≤10000. Ratios y distancias enumerados en el validador, ≤1. Con `start_lock` se rechaza un segundo worker vivo (409) y un vídeo desconocido (422). La sesión conserva ROI y configuración aplicada. La prioridad es **JSON de defaults → perfil → petición** para conteo. Se comprueba cada parámetro al construir la petición, sin restricciones cruzadas sobre combinaciones de tiempo.

```mermaid
flowchart LR
  A["Pedido JSON/CSV/XLSX/TXT · main.py"] --> B["Order · orders.py"]
  V["Vídeo cargado · main.py"] --> M["Metadatos y preview · processing.py"]
  B --> S["StartRequest + ROI · main.py"]
  M --> S
  P["active.json → perfil · model_config.py"] --> S
  S --> T["Session.run · hilo de trabajo"]
  T --> D["Detector.process · YOLO/NMS → ByteTrack → HSV"]
  D --> C["EventCounter.update · ROI e identidad"]
  C --> L["Verification.apply · stock y alertas"]
  L --> O["Anotación / marcadores / resultado"]
  C --> O
  O --> U["Snapshot y descargas · main.py"]
```

## B. Vídeo, detección y seguimiento

### B.1. Orden efectivo, reloj y concurrencia

`Session.__init__` (processing.py:46) crea ledger, contador, lock reentrante, cola de órdenes, estado starting y un hilo daemon. `run` (243) carga detector/configuración una vez, abre captura y writer AVI MJPG al FPS y tamaño originales. En cada vuelta: drena comandos bajo lock → comprueba pausa/parada → lee frame fuera del lock → ejecuta inferencia/tracking fuera del lock → bajo lock incrementa número, calcula tiempo, genera y aplica eventos, anota/JPEG, escribe AVI y actualiza versión y tiempo de ejecución. La inferencia, conteo y ledger son secuenciales por vídeo. En paralelo pueden atenderse peticiones y publicar snapshots. La descarga de archivos y el reconocimiento de pedidos no forman parte del hilo del detector.

Tiempo de vídeo `(frame_number−1)/fps`, con primer frame en t=0. Ejemplo a 24 FPS: frame 16, t=0,625 s. No usa timestamp de códec por frame. No se duerme para igualar FPS en modo real. El tiempo de cómputo usa monotonic y FPS de proceso `frames/max(elapsed,0.001)`; incluye carga y pausas del worker. Simulación duerme 0,6 s por paso. Pausa consulta cola cada 50 ms, sin consumir frames ni avanzar el tiempo de vídeo. Una orden durante inferencia puede tomar efecto después de ese frame. Stop sale sin cerrar el pedido automáticamente. Fin natural: completed → incertidumbres de cierre → finalización. Lectura prematura respecto al total declarado, writer no abierto o excepción: error y mensaje. Libera recursos y guarda informes incluso tras parada o error; un fallo de escritura durante save final es un riesgo separado.

El navegador no gobierna la cadencia. El servidor guarda solo el JPEG y bloque AR más recientes en memoria y procesa todos los frames que lee. WebSocket consulta por versión cada 150 ms y AR por último número. Un cliente lento salta imágenes de visualización, con eventos acumulados disponibles en el snapshot. El AVI se escribe frame a frame independientemente de los clientes.

### B.2. Contrato y orden de detectores

`Detector.process` (detection.py:84) llama `YOLO.track(frame,persist=True,tracker="bytetrack.yaml",imgsz=416,...)` con conf 0,10, nms true e iou 0,50. NMS compara recuadros del detector por clase antes del tracking. `Results.boxes` contiene inicialmente xyxy en píxeles de la imagen original, confianza y clase. El callback de Ultralytics añade ID y sustituye caja por geometría del track. El formato de salida de STrack agrega índice para seleccionar la fila de origen, que se retira al construir Boxes. Si no hay tracks puede quedar un Results sin IDs o vacío. El adaptador omite `id is None`; por tanto ninguna observación sin ID llega al contador. Traduce clase→SKU y divide x por ancho e y por alto. Ejemplo ilustrativo, frame 1280×720 y track 7 con (128,144,384,360), clase 0, conf 0,74 → `Detection(7,"SKU-001",.74,(.10,.20,.30,.50),color_sku)`. La ROI no recorta la imagen ni restringe NMS o ByteTrack.

Perfil activo sin segunda escala. Si está habilitada, detection.py:63 registra antes del tracking un callback adicional, escala secundaria 1,25× redondeada al siguiente múltiplo de 32, tope 1536. Solo dispara si hay caja primaria débil. A 512 → 640. `corroborate` prioriza confianza, omite fuertes y débiles solapadas ≥0,50 con una fuerte, exige pareja de la misma clase y IoU ≥0,50, secundaria ≥umbral y media geométrica ≥umbral. Pareja no reutilizable. Sustituye geometría y confianza en la fila primaria. Ejemplo, 0,4×0,8 → raíz 0,566. No agrega predicciones exclusivas de la segunda escala.

### B.3. ByteTrack instalado, no una identidad física

Fuentes locales: `.venv/Lib/site-packages/ultralytics/trackers/track.py:29,99,145`, `byte_tracker.py:56,81,103,116,133,257,274,323,388,438,462,490,505,527`, `utils/kalman_filter.py:37,57,91,128,201`, `utils/matching.py:18,62,145` y `cfg/trackers/bytetrack.yaml` relativo al paquete Ultralytics. ByteTrack no usa ReID de apariencia en este flujo. La clase y el score de un STrack se actualizan con la última medición. La asociación geométrica no exige coincidencia de clase.

**Kalman XYAH.** Estado (cx,cy,a,h,vx,vy,va,vh), centros, altura en píxeles, a=ancho/alto y velocidades por actualización. Medición (cx,cy,a,h). La inicialización copia la medida y usa velocidades cero, con covarianza diagonal. Transición de velocidad constante con dt=1, F suma velocidades a la posición. Se propagan media Fμ y covarianza FPFᵀ+Q. Proyección H selecciona las primeras cuatro coordenadas. Corrección con innovación z−Hμ y ganancia obtenida de la covarianza proyectada y ruido R, mediante álgebra lineal SciPy. El código pondera el ruido espacial con altura y coeficientes 1/20 (posición) y 1/160 (velocidad), y usa términos específicos para a. Para tracks sin estado Tracked, se anula la velocidad de altura en la predicción. Ese movimiento estimado sirve para asociar, no constituye una trayectoria exterior confirmada para el contador.

| Paso de update | Regla y valores efectivos |
|---|---|
| Clasificar candidatos | Caja válida y conf ≥0,25 es alta. Estrictamente 0,10 < conf < 0,25 es baja. El detector ya filtra a 0,10. |
| Primera asociación | Predice posiciones de confirmados y perdidos. Coste base 1−IoU y con fuse_score true, 1−IoU×conf. Asignación LAPJV con cost_limit 0,8. Match sobre perdido reactiva sin nuevo ID. |
| Segunda | Solo tracks aún Tracked sin pareja alta contra bajas. IoU sin fusión, coste límite 0,5. Los activos restantes se marcan perdidos. Las bajas no crean tracks ni recuperan los ya perdidos en esa fase. |
| No confirmados | Altas restantes contra tracks tentativos a coste 0,7 (con fusión). Tentativos sin pareja se marcan removidos. |
| Nacimiento | Alta restante con score ≥0,25. En la primera actualización puede activarse directamente. Posteriores normalmente requieren la siguiente asociación para emitirse. |
| Expiración y salida | `max_frames_lost = track_buffer = 30`; elimina si frame_id − end_frame > 30. El callback llama update incluso sin detecciones. El buffer va en actualizaciones, sin reescala automática por FPS. A 24 FPS, 30 updates son 1,25 s. La etapa de expiración ocurre tras asociaciones. Se emiten confirmados activos; el backend descarta observaciones sin ID. |

Al final de cada actualización, ByteTrack fusiona listas de activos y recuperados, descuenta sus IDs de perdidos y reduce las duplicidades entre esos dos grupos. El código de la librería usa distancia IoU <0,15 y prioriza el track de vida más larga. Retiene hasta 1000 entradas en la lista histórica de removidos. Esta deduplicación entre pools es distinta de la supresión entre cajas de un frame que hace el contador. Véase la implementación instalada en trackers/utils/stracks.py:18,109.
Ejemplo ilustrativo. IDs 7 y 8 para dos cajas adyacentes. Predicción de 7 con IoU 0,65 y score 0,80 da coste 0,48 y puede ganar la asignación frente a otro coste 0,84. Una observación 0,18 e IoU 0,70 da coste 0,30 en segunda fase y mantiene 7 si sigue activo, aunque el contador solo la use para historial. Si no se observa y vuelve con alta y geometría compatible, 7 puede reactivarse. Si la asociación falla, puede nacer ID 12. El contador puede unir 12 a su UID previo si hay evidencia suficiente. Si dos cajas compiten, la asignación global no elige dos veces una fila; eso no garantiza acertar la identidad física de cada una.

### B.4. Indicio de color después de ByteTrack

`crate_color` (color_support.py:7) recorta la caja en píxeles al frame, devuelve None si un lado <12 px, reescala 48×48 INTER_AREA y convierte BGR a HSV OpenCV (H 0–179, S/V 0–255). Fracciones por píxel: rojo H≤10 o ≥170 con S≥100 y V≥65; amarillo H18–40 con S≥100 y V≥80; oscuro V≤65 y S≤130. Devuelve rojo si fracción ≥0,22 y ≥2×amarillo, luego amarillo con regla simétrica; oscuro si ≥0,55 y max(rojo,amarillo)<0,08. Si ninguno, None. Ejemplo 0,28 rojo y 0,10 amarillo → DAMM como indicio; voto de clase DAMM con conf 0,60 pesa 0,69, pero confianza sigue 0,60. Solo refuerza el voto cuando coincide con el SKU neuronal. No cambia predicción, ID, confianza ni threshold, no inventa detecciones y no es una etapa de ByteTrack. El comentario documenta soporte localizado en varias partes de la caja.

## C. Conteo e identidad lógica

### C.1. Estado y orden de EventCounter.update

`counting.py:19–50,69–78`. Detection contiene `track_id,sku,confidence,box,color_sku`. `boxes[uid]` representa la identidad lógica, `aliases[track_id]=uid` redirige el ID al objeto. UID entero creciente desde 1, local a sesión, se serializa como `box_id` en eventos. Una incertidumbre sin identidad lógica usa `track-{id}`. `BoxState` conserva último ID, rectángulo y tiempo, historial de votos, clase elegida, estado y bandera counted, contadores y relojes de estabilidad y salida, ancla inferior, aviso emitido, instante y geometría de depósito, UID de cobertura, indicios de aproximación, identidades coexistentes y aviso de posible reaparición ambigua. El stock vive en Verification y es distinto de boxes. No se debe reconstruir el stock contando objetos cuyo campo counted vale true: un objeto en removed mantiene el historial, y el ledger ya recibió la baja.

1. **Reloj, deduplicación, historial** (168–213). Tiempo estrictamente creciente. Limpia `visible_confirmed` y ordena observaciones primero por alias existente, luego por confianza. Suprime del update las observaciones de la misma clase con IoU ≥0,85 respecto a una ya retenida. Los recuadros originales siguen disponibles para anotación. Por ejemplo, IoU 0,88 y track conocido 0,58 frente a track nuevo 0,90: conserva el conocido. Registra por track hasta 48 tuplas (tiempo, centro, dentro, SKU) desde confianza ≥0,10. Expira la trayectoria tras más de 4 s desde la última observación. En cambio, no hay barrido general de expiración para BoxState. Solo las observaciones con conf ≥0,25 participan en present_ids, votos, estabilidad, salida y visibilidad.
2. **Recuperación ante cruce de clase** (140–166, 214). Si un ID de caja confirmada pasa a detectar otra clase dentro, busca una caja aún sin contar de esa clase que había estado fuera, cuyo ID no está presente, vista hace ≤0,15 s y con distancia al nuevo centro menor que min(0,07, distancia de la caja ya contada al nuevo centro). Una sola candidata transfiere el alias a la entrante y deja la anterior sin ID. Protege dos cajas que ByteTrack habría mezclado; no relabela stock.
3. **Alias, reasociación inmediata o nacimiento** (217–303). Obtiene el UID por alias y consume cada UID como máximo una vez en el update. Un removed, con el mismo alias y aún fuera, se ignora. Si reaparece dentro pone pending, counted=false, reinicia estabilidad/salida/aviso y requiere confirmación completa. Para ID sin alias busca objetos compatibles con SKU (o aún sin clase), no removed, no usados, anterior ID ausente, último avistamiento ≤4 s y distancia entre centros <0,07. Una candidata transfiere el alias, retirando el anterior. Si hay objeto contado compatible por ubicación aunque más antiguo, o múltiples opciones dentro o con posibles unidades contadas, emite uncertain y suspende esa detección. Caso especial exterior: múltiples candidatas recientes sin contar pueden crear un objeto sin emitir alerta. Al crear un UID, inicializa el ancla al pie, `seen_outside` y `observed_motion` a partir de trayectoria previa de esa clase. Distancia se mide con math.dist en coordenadas normalizadas, no en metros.
4. **Reaparición pendiente con solapamiento** (115–138, 304–332). Una candidata todavía sin contar acumula UIDs contados y simultáneos de misma clase. Si estaba pending, está dentro y nunca se vio fuera, puede corresponder a una caja contada, con geometría de depósito, mismo SKU, vista en los últimos 4 s, depósito/oclusión/cobertura, no usada, ID ausente y sin coexistencia conocida. Exige intersección / menor área ≥0,65. Para una sola compatibilidad reapunta al UID anterior y elimina el provisional. Varias opciones disparan uncertain una vez y reinician estabilidad mientras persista el bloqueo sin entrada observada. Ejemplo: área de fragmento 0,012 y área depositada 0,030, intersección 0,009 → 0,75. La tolerancia permite reconocer un fragmento cuyo centro se desplazó. No fusiona por esta ruta una caja que se observó acercarse desde fuera o coexistiendo.
5. **Voto de clase** (333–359). Acumula confianza ×1,15 si el indicio de color coincide, ×1 en caso contrario. Descarta muestras con edad >1,0 s. Suma por clase y compara peso mayoritario / total ≥0,70. Ejemplo: 0,69 DAMM y 0,30 TURIA → 0,697, todavía insuficiente. Antes de contar puede cambiar SKU al ganador aun sin alcanzar ratio. Tras contar conserva SKU, y si el ganador cambia genera aviso de clasificación una vez mientras warned siga activo. En caso de empate, el orden del historial contribuye al desempate de Counter. El aviso por clase y por pérdida comparten bandera, de modo que pueden influirse.
6. **Actualización espacial y temporal** (360–457), descrita a continuación. Guarda última caja y tiempo de observación aceptada. Publica como visible confirmada solo una caja `deposited` con voto consistente y `voted == det.sku == obj.sku`. Una observación débil no actualiza ese estado.
7. **Ausentes y cierre** (458–512). Los UIDs que no se usaron no avanzan salida y pueden perder estabilidad. La cobertura y la revisión por desaparición no retiran stock. `closing_events` solicita revisión por `missing` en contadas aún occluded o moving al cerrar, aunque no hayan transcurrido 2 s. Aplica al cierre real natural/manual, no automáticamente al pulsar stop.

### C.2. ROI y fondo

`in_load_zone` (80–87) construye el rectángulo xyxy como polígono y llama OpenCV `intersectConvexConvex` con área del rectángulo limitada inferiormente a 1e−9. Acepta si el punto de apoyo (promedio x, y2) está dentro **o en el borde**, o si intersección/área de caja ≥0,30. A una caja de área 0,040 con contacto exterior e intersección 0,012 le basta el 30 %. Intersección 0,010 se queda en 25 % y es exterior. Una caja vertical parcialmente fuera con pie dentro sigue siendo candidata. La relación es cobertura de bbox por ROI, no IoU. Admite cajas apiladas cuyo pie proyectado queda fuera. La unidad de área es proporción de la imagen. A 1280×720, distancia 0,025 en un solo eje equivale a 32 px horizontales o 18 px verticales.

Las esquinas y estanterías siguen siendo visibles para YOLO y ByteTrack. Un objeto fuera puede alimentar trayectoria y aparecer en la anotación. Para contar debe estar dentro de forma estable. La corrección de fondo documentada en `outputs/v2/roi-background-filter/informe.md` evita además que varios candidatos **exteriores, no contabilizados** generen una falsa revisión por ambigüedad. Si uno corresponde a inventario ya contado se conserva el control. No es una máscara de entrada ni una eliminación general de detecciones exteriores. Una estantería cuya proyección penetre en la ROI aún puede cumplir la geometría. La evidencia de posición/movimiento etiqueta el evento y no se exige para confirmar: también existe stock inicial estático.

### C.3. Transiciones comprobadas

| Situación | Condición, cambios y efecto |
|---|---|
| approaching y outside | El UID nace approaching. En el mismo update puede pasar a pending dentro o outside si no contado. Exterior reinicia estabilidad y actualiza ancla. |
| pending dentro | Usa punto de apoyo inferior. Distancia al ancla >0,025 reinicia reloj y contador y cambia ancla. Un gap >0,15 s reinicia estabilidad y salida. Cada frame admitido dentro incrementa stable_frames. |
| placed → deposited | Voto ≥0,70, ≥6 frames y ≥0,6 s desde la estabilidad simultáneamente. Cambia counted, placed_at y deposited_box. Evento placed con UID. evidence es entry_then_settled si se observó exterior o movimiento; de otro modo stationary_in_zone. A 24 FPS ideal, empezando en frame 1 el umbral temporal se supera en frame 16, aunque ya había 6 observaciones antes. |
| Desplazamiento dentro | El estado de una contada sigue deposited. No hay alta nueva. Su pose de depósito solo se actualiza al cumplir estabilidad completa y separarse >0,07 entre centros. Esto preserva el tamaño histórico ante una oclusión parcial. |
| moving fuera | Si contada y fuera, inicia/incrementa exit_frames y reloj. No baja inmediata. Cualquier regreso dentro o interrupción sin observación rompe continuidad. |
| removed | ≥5 observaciones exteriores y duración ≥0,4 s, o ≥0,2 s y avance por recorte lateral. Derecho x2≥0,995 y x1 aumenta >0,005 desde la observación previa. Izquierdo x1≤0,005 y x2 disminuye >0,005. Exactamente estar en borde sin avanzar no acelera la baja. A 24 FPS ideal hacen falta 11 observaciones desde el primer exterior para la ruta normal, 6 para la acelerada. Emite removed una vez. |
| covered | Si falta contada, busca otra contada, depositada estrictamente después y observada en ese timestamp, no removed, que cubra ≥0,35 del área de depósito anterior. Elige mayor cobertura, UID como desempate. Evento covered al cambiar de tapadora. Ejemplo 0,012 de 0,030 → 40 %. Geometría 2D, no prueba de profundidad. |
| occluded | Ausencia sin cobertura. Estado inmediato; tras >2 s y sin warned, uncertain missing. Inventario intacto. Un cierre antes del timeout también pide revisión. |
| Reaparición | Alias existente o reasociación. `uncovered` si antes covered/occluded, coincide SKU y había covered_by o warned. Limpia ambas marcas. La observación vuelve a deposited si dentro o a moving si fuera. Conserva la unidad. |
| Reincorporación | Mismo alias retirado que entra requiere nuevo depósito, usando UID conocido. Un nuevo ID no se reasocia directamente a removed. Ledger puede dar de alta de nuevo el UID porque ya se había retirado. |

En el bucle de ausentes, `covering_box` emplea `deposited_box` si está disponible y comprueba el timestamp de la otra caja, pero no exige explícitamente que su estado sea deposited. La etiqueta `moving` del código corresponde a salida observada de una caja contada, no a cualquier movimiento detectado en el vídeo. Los nombres UI se proyectan después en `Session.annotate`. `review` es un texto de anotación sin UID, no un estado adicional de BoxState.

```mermaid
stateDiagram-v2
  [*] --> approaching
  approaching --> outside: observación exterior
  approaching --> pending: dentro
  outside --> pending: dentro
  pending --> outside: vuelve fuera antes de confirmar
  pending --> deposited: estabilidad y voto / placed
  deposited --> deposited: visible dentro / reposición sin alta
  deposited --> moving: visible fuera
  deposited --> covered: ausente y solapamiento explicable
  deposited --> occluded: ausente sin cobertura
  covered --> occluded: deja de haber una cobertura válida
  occluded --> covered: se identifica una cobertura válida
  covered --> deposited: reaparece dentro
  occluded --> deposited: reaparece dentro
  covered --> moving: reaparece fuera
  occluded --> moving: reaparece fuera
  moving --> deposited: regresa dentro
  moving --> covered: deja de verse con cobertura
  moving --> occluded: deja de verse sin cobertura
  moving --> removed: salida sostenida / removed
  removed --> pending: mismo alias regresa dentro
```

### C.4. Parámetros efectivos y precedencia

| Nombre | Valor default → campaña | Unidad y efecto |
|---|---|---|
| min_confidence | 0,50 → **0,25** | score mínimo para voto y estados |
| confirm_frames / confirm_seconds | 6 / 0,6 | observaciones y segundos de vídeo requeridos |
| stability_distance | 0,025 | distancia de pie normalizada para reiniciar estabilidad |
| exit_frames / exit_seconds | 5 / 0,4 | observaciones exteriores y segundos; atajo del borde usa 0,2 s |
| occlusion_seconds | 2,0 | segundos, comparación estricta > |
| reconcile_seconds / reconcile_distance | 4,0 / 0,07 | ventana ≤ y distancia de centro < para reasociar |
| class_vote_ratio / class_vote_seconds | 0,70 / 1,0 | fracción de peso ≥ y ventana temporal |
| roi_overlap | 0,30 | intersección dividida por área del recuadro |
| confirmation_gap_seconds | 0,15 | reset si mayor; búsqueda cross-class si ≤ |
| coverage_ratio | 0,35 | fracción del área depositada cubierta |
| Constantes de counting.py | IoU 0,85; solapamiento sobre menor 0,65; 48 muestras; conf trayectoria 0,10; voto ×1,15 | no son campos de la petición |
| Clipping | x2≥0,995 o x1≤0,005 y avance >0,005 | posiciones y desplazamientos horizontales normalizados |
| Detector / ByteTrack | 416, conf 0,10, IoU NMS 0,50, thresholds en §B.3 | perfil/YAML, no umbrales de conteo |

Todas las claves de counting.json listadas se referencian en la implementación. El valor base 0,50 sigue disponible y es histórico para el perfil V1. La petición tiene precedencia en las claves de conteo. Las constantes y la configuración del tracker no son modificables desde StartRequest. Los umbrales geométricos se observan en código; no encontré ensayo aislado que justifique cada número.

### C.5. Replay nuevo con el perfil activo

Se volvieron a decodificar los tres MP4 sintéticos de [flow-new](../../outputs/v2/flow-new), 192 frames por clip a 24 FPS. Se instanció un Detector nuevo para cada vídeo con el perfil activo y se invocaron `EventCounter.update` y `Verification.apply` secuencialmente. ROI de [referencias.json](../../outputs/v2/flow-new/referencias.json): (0,27;0,31), (0,59;0,31), (0,68;0,74), (0,23;0,74). Se usaron pedidos diagnósticos de 1 DAMM, 1 CACAOLAT y 2 TURIA respectivamente. Para retirada, el objetivo físico del clip era **inventario final vacío**; el pedido de 1 CACAOLAT se usó solo para mantener un Order válido y comprobar que la incertidumbre bloquea un resultado correcto aunque el ledger coincida en cantidad. Captura tras ByteTrack; UID, ROI y estado se leen tras update. Señal focal de cada fila, excluidos recuadros ajenos al diagnóstico. Copia temporal de trazas en `%TEMP%/damm-report05-replay/{ocultacion,retirada,turia-apiladas}.json`.

| Clip | Frame / s | track → UID | Conf | ROI / estado posterior | Evento | Stock SKU focal antes → después |
|---|---:|---|---:|---|---|---|
| Oclusión DAMM | 1 / 0,000 | 1 → 1 | 0,8464 | dentro / pending | — | 0→0 |
| Oclusión DAMM | 16 / 0,625 | 1 → 1 | 0,8404 | dentro / deposited | placed | 0→1 |
| Oclusión DAMM | 96 / 3,958 | sin observación focal | — | UID 1 occluded | — | 1→1 |
| Oclusión DAMM | 105 / 4,333 | 6 → 2 | 0,7053 | dentro / pending | — | 1→1 |
| Oclusión DAMM | 106 / 4,375 | 6 → 1 | 0,6745 | dentro / deposited | — | 1→1 |
| Retirada CACAOLAT | 16 / 0,625 | 1 → 1 | 0,8072 | dentro / deposited | placed | 0→1 |
| Retirada CACAOLAT | 81 / 3,333 | 1 → 1 | 0,3608 | dentro / deposited | — | 1→1 |
| Retirada CACAOLAT | 84 / 3,458 | sin observación focal | — | UID 1 occluded | — | 1→1 |
| Retirada CACAOLAT | 91 / 3,750 | 11 → 4 | 0,4308 | fuera / outside | — | 1→1 |
| Retirada CACAOLAT | 131 / 5,417 | 11 → 4 | 0,7766 | fuera / outside. UID 1 sigue occluded | uncertain missing para UID 1 | 1→1 |
| Retirada CACAOLAT | 192 / 7,958 | sin observación focal | — | cierre con UID 1 occluded | uncertain missing de cierre | 1→1 |
| Apilado TURIA | 16 / 0,625 | 1 → 1 | 0,8771 | dentro / deposited | placed | 0→1 |
| Apilado TURIA | 34 / 1,375 | 2 → 2 | 0,5026 | fuera / outside | — | 1→1 |
| Apilado TURIA | 63 / 2,583 | 2 → 2 | 0,3345 | dentro / pending | — | 1→1 |
| Apilado TURIA | 91 / 3,750 | 2 → 2 | 0,8610 | dentro / deposited | placed | 1→2 |

DAMM conserva UID 1 y solo hay un placed. La reasociación 6→1 no exige que aparezca `uncovered`: la ausencia fue breve y no había caja tapadora ni aviso. En CACAOLAT hay observaciones exteriores de la clase con otro UID, así que el contador nunca acumula una salida continua **del UID contabilizado**. El replay demuestra fallo en la continuidad ID→UID y su efecto en el ledger. Por sí solo no atribuye la pérdida inicial a una predicción previa al tracker. En el apilado se observaron dos altas y ninguna extra. Aísla ese clip y esos pesos. No invalida el histórico de una tercera TURIA con otro candidato o con otro vídeo.

## D. Verificación del pedido y de las alertas

### D.1. Ledger y orden de picking

`Verification.__init__` (verification.py:8–21) agrega cantidades por SKU y crea `stock[box_id]=(sku,line)`. En sesión ordinaria, `Session(...,check_sequence=False)` y `line=None`. `apply` (64–135) copia el evento y trata placed, removed, uncovered e uncertain. `covered` se guarda como evento sin mutar el stock. Alta repetida para UID ya en stock retorna antes de tocar nada. Baja de UID válido retira la clase guardada y corrige el SKU del evento al del ledger. Baja de UID desconocido abre incertidumbre. `reconcile` se ejecuta tras eventos aceptados y al cerrar. Las altas y bajas son idempotentes respecto al stock en el sentido anterior; una baja repetida puede dejar alerta de retirada sin alta, y un evento `uncertain` repetido puede aparecer varias veces en la lista de eventos.

`line_quantity` (137–152) asigna cantidades del SKU a líneas repetidas en orden: resta lo esperado en apariciones previas, aplica suelo 0, limita al cupo en las que tienen una aparición posterior, deja posible exceso en la última. Ejemplo líneas DAMM 2+3 y stock DAMM 6: se muestran 2 y 4. La suma física sigue siendo seis. `check_sequence=True` mantiene otra ruta, con línea actual, `wrong_product`, avance, confirmaciones, excesos y faltantes por línea. Está comprobada en tests directos y no es la verificación ordinaria. `auto_advance` no activa por sí solo esta ruta. El pedido conserva secuencia y ubicación, sin exigir que el operario coloque en ese orden.

### D.2. Alertas y resolución

| Tipo / clave | Se abre al | Se resuelve al |
|---|---|---|
| unexpected_product / unknown:SKU | alta de un SKU del catálogo ausente del pedido | cantidad de ese SKU vuelve a 0 |
| excess / excess:SKU | stock del SKU > esperado | stock ≤ esperado |
| shortage / final:SKU | pedido finalizado y stock < esperado | stock ≥ esperado |
| uncertain / uncertain:UID:motivo | continuidad, clasificación o desaparición ambigua; cierre puede abrir missing | revisión manual o uncovered para la clave missing del UID. El resto de motivos no se resuelve por uncovered |
| uncertain / removal:UID | baja sin existencia en stock | revisión manual |
| removal / removed:UID | baja observada válida | cuando stock del SKU vuelve a exactamente la cantidad pedida, o revisión manual |
| wrong_product / wrong:UID | solo secuencial: clase distinta a línea actual | retirada de ese UID |
| line-excess:i / short:i | solo secuencial: exceso de línea; déficit tras confirmación/finalización | corrección de la cantidad de esa línea |

`alert` (23–54) deduplica por clave activa, actualiza detected/mensaje y conserva momento de origen. IDs positivos secuenciales; campos `id,key,kind,message,time,sku,product,picking_location,line_index,expected,detected,status`. `resolve` (56–62) añade resolved_at y un evento `alert_resolved`. Una reactivación futura abre una fila nueva. `review` (251–264) admite solo uncertain y removal, registra reviewed, no añade ni retira stock, ni corrige excesos/ajenos/faltantes. Puede desbloquear la evaluación global si era la última incertidumbre y las cantidades coinciden. `confirm` (221–240) es no-op en ruta ordinaria. `finish` (242–249) es idempotente y aplica faltantes. OpenCV no decide si un SKU pertenece al pedido. Esa decisión se toma por el ledger y el cupo solicitado.

### D.3. Resultado, progreso y ejemplo trazable

`Verification.snapshot` (266 en adelante). Antes del cierre, resultado En preparación o Pendiente de revisión si hay incertidumbre activa. Al cerrar, prioridad a Pendiente de revisión, luego Incorrecto si diferencias de inventario o alertas activas distintas de removal, de otro modo Correcto. `quantity_result` al cierre puede ser Cantidades correctas aunque el resultado global siga en revisión. `removal` es un aviso informativo y no bloquea por sí solo el resultado. `status` técnico de Session (starting/running/paused/stopped/completed/error) es otra dimensión. Progreso de vídeo = min(1, leídos/total). Progreso de preparación = suma min(stock_SKU, esperado_SKU) / total esperado. Un exceso o un ajeno no hace superar 100 %. completed_products cuenta SKU con igualdad exacta, pending_products solo déficits. La fila presenta detectado−esperado y etiqueta Correcto, Exceso, Pendiente, En proceso o Cantidad insuficiente con prioridad visual a discrepancia secuencial/incertidumbre de SKU.

Ejemplo ilustrativo sobre la lógica real. Pedido 1 DAMM y 1 TURIA. CACAOLAT pertenece al catálogo y está fuera de este pedido. X es un UID nuevo cada vez que se deposita una caja distinta.

| Evento | Stock DAMM/TURIA/CACAOLAT | Alertas activas relevantes / efecto |
|---|---|---|
| Inicio | 0/0/0 | Sin faltante aún, progreso 0 % |
| placed DAMM A | 1/0/0 | Correcta para cupo, 50 % |
| placed DAMM B | 2/0/0 | excess:DAMM; sigue 50 % |
| placed CACAOLAT C | 2/0/1 | unexpected_product y exceso |
| A deja de verse 0,5 s | 2/0/1 | Sin baja ni alerta de 2 s. A conserva su cupo |
| A vuelve con identidad reconciliada | 2/0/1 | Sin alta nueva |
| removed DAMM B | 1/0/1 | Resuelve exceso y aviso de retirada al stock exacto |
| removed CACAOLAT C | 1/0/0 | Resuelve ajeno. Aviso informativo removal puede permanecer, al no haber cupo para ese SKU |
| placed TURIA D | 1/1/0 | Progreso 100 % |
| Fin natural | 1/1/0 | Correcto si no hay uncertain activa. Si se hubiera cerrado antes de D, shortage:TURIA e Incorrecto |

Stop interrumpe el vídeo sin aplicar faltantes de fin ni considerar terminado el pedido. `finish` manual solo en stopped/completed. Si la última vista válida deja una caja moving u occluded, el cierre crea incertidumbre aunque haya total exacto. Errores dejan informes del progreso parcial sin forzar cierre en la excepción.

## E. Contratos y resultados

### E.1. Datos por frame y por sesión

`annotate` (processing.py:165–217) proyecta ROI y recuadros en OpenCV. ROI BGR (77,65,217), línea de 2 px. Dibuja todas las detecciones con ID retornadas por el adaptador, incluso débiles o exteriores. Color del recuadro es el del catálogo, invertido RGB→BGR. Etiqueta: producto de detección, `#track_id`, confianza redondeada al % y texto de estado obtenido por alias. Ejemplo textual ilustrativo `TURIA #2 86% contada`. Las etiquetas mapean deposited→contada, covered→tapada, occluded→no visible, pending→colocandose, moving→en movimiento, removed→retirada, outside→fuera, approaching→entrando, sin UID→por comprobar. Un label no acredita que el recuadro haya influido ese frame en el contador. Frame original anotado se escribe en MJPG. Preview JPEG de calidad 75, ancho máximo 1100, conserva relación de aspecto. Simulación añade texto explícito.

`snapshot` (87–109) añade al ledger ID, modo, estado técnico, error, reloj, contador de frames, total y progreso, ROI, modelo y hash, configuración efectiva, `counting_policy=placement_memory_v2`, metadatos, elapsed, FPS, versión y JPEG base64. No publica por defecto una lista íntegra de Detections ni alias. `save` (119–127) crea `report.json` (snapshot sin frame) y `events.json` (lista del ledger). En ejecución, se guarda al controlar, al solicitar JSON y al cerrar. Los CSV se generan al descargar: encabezado `sku,producto,esperado,detectado,diferencia`, unión de claves del pedido y stock, UTF-8 BOM, orden de filas no garantizado. AVI descargable al terminar el worker. Los uploads y archivos de salida permanecen en disco. No existe rehidratación automática de los índices de vídeos y sesiones ni recuperación de tracker/contador al reiniciar. El diagnóstico por frame se obtiene con replays; no forma parte del informe normal.

### E.2. Cupos AR y coherencia

`frame_markers` (ar.py:6–17) recorre `stock` en orden de inserción (confirmación). Incrementa cupo consumido por SKU incluso por una caja oculta. Solo emite si ese UID está en `visible_confirmed`. Si ordinal ≤ pedido → correct; si el pedido tiene cupo pero ordinal superior → excess; si cupo 0 → unexpected. Una baja libera su ordinal y reasigna al siguiente UID automáticamente en el próximo frame. Una reincorporación tras baja va al final. No usa el orden de ByteTrack ni la confianza para repartir cupos. Ejemplo pedido de una DAMM: A oculta, B visible y posterior → solo marcador B excess. Retirar A deja B correct. Si A reaparece manteniendo identidad, conserva su prioridad original. El contrato de ejemplo es `{"box_id":2,"sku":"SKU-001","status":"excess","box":[0.30,0.40,0.50,0.70]}`, coordenadas normalizadas.

Session produce `{number,time,jpeg,markers}` dentro del mismo lock, a partir de la misma imagen, contador y ledger posteriores a los eventos. Las cajas ocultas se conservan en inventario sin símbolo visible. El endpoint AR devuelve `{status,mode,error,frame}`; frame se incluye si número > after. El JPEG y las marcas pertenecen al mismo frame guardado. Un control que cambia metadatos entre frames puede cambiar status sin generar un JPEG nuevo. El rendering de símbolos pertenece al capítulo 6.

### E.3. API relevante para el capítulo

| Superficie | Rol |
|---|---|
| GET /api/health, /api/config, /api/model | Salud, catálogo y defaults, compatibilidad del modelo |
| POST /api/orders, GET /api/example, POST /api/videos, GET /api/videos/{id}/preview | Adquisición y comprobación de entradas |
| POST /api/sessions, GET /api/sessions/{id}, POST …/control | Lanzar un worker, leer snapshot y controlar cola/ledger |
| WebSocket …/ws y GET …/ar | Publicación por versión y último frame coherente, respectivamente |
| GET …/download/{report,events,csv,video} | Evidencia y exportación |
| GET /api/model/metrics y rutas /history y /report | Evaluaciones guardadas ajenas a una sesión, vigencia según pesos y pipeline |

Las instantáneas y mutaciones del worker comparten `RLock`; el worker no espera visualización. `Verification.snapshot` devuelve referencias de las listas events/alerts, no una copia profunda para serialización posterior. La coherencia explícita JPEG/marcadores sí se garantiza construyendo el paquete desde el mismo frame. Los detalles de clientes, transporte y despliegue quedan en el capítulo 7.

## F. Pruebas, evidencia, visuales e índice

### F.1. Pruebas y lectura de resultados

Ejecución de esta auditoría: `python -m pytest -q -p no:cacheprovider` con `PYTHONDONTWRITEBYTECODE=1`, **93 passed**, una advertencia de depreciación Starlette/TestClient. No se entrenaron modelos. En esa suite, los vídeos defectuosos son fixtures negativas; un mensaje de OpenCV sobre un MP4 sin cabecera no implica fallo de la suite. Los tres replays de §C.5 se ejecutaron con el detector real y salidas temporales. No envían fotogramas a interfaces ni escriben resultados históricos. En el replay se usa el mismo reloj nominal y el mismo contador, sin writer ni hilos de API; sus tiempos no son un benchmark de extremo a extremo.

| Fuente | Qué valida y alcance |
|---|---|
| [test_api.py](../../tests/test_api.py), [test_model_config.py](../../tests/test_model_config.py) | Endpoints de entrada, exclusión de sesión concurrente, errores y selección/validación local. Fixtures de API no acreditan precisión del modelo. |
| [test_processing.py:18](../../tests/test_processing.py#L18) | Simulación, pausa, reanudación, stop y exportación. Real con detector controlado, incertidumbre al cerrar y vídeo defectuoso. |
| [test_counting.py:29](../../tests/test_counting.py#L29) | Depósito estable, paso fugaz, ID nuevo, oclusión breve/larga, salida continua y recortada, reposición, ambigüedad, apilado, cola de confianzas bajas, stock inicial y clipping inmóvil. |
| [test_verification.py:173](../../tests/test_verification.py#L173) | Orden libre por cantidades, líneas repetidas, diferencias, revisión, idempotencia de alta y resolución. Los tests previos del mismo archivo incluyen la ruta secuencial. |
| [test_ar.py:13](../../tests/test_ar.py#L13) | Selección de cajas confirmadas, contrato foto/marcadores, visibilidad y simulación sin marcas. |
| [test_color_support.py](../../tests/test_color_support.py), [test_multiscale.py](../../tests/test_multiscale.py) | Indicio HSV y comportamiento opcional de corroboración. |
| [benchmark_v2.py:34](../../training/benchmark_v2.py#L34), [evaluate_video.py](../../training/evaluate_video.py), [evaluate_counting.py](../../training/evaluate_counting.py) | Instrumentación offline, sesión por vídeo y comparación de eventos/referencias temporales. Verificar los flags frente al perfil del resultado. |
| [test_model_metrics.py](../../tests/test_model_metrics.py), [test_training.py](../../tests/test_training.py) | Historial, vigencia de informes y validación de utilidades experimentales. Pasar estos tests no mide seguimiento ni fiabilidad en almacén. |

### F.2. Qué fallos se han aislado

- **DAMM al reaparecer.** El replay actual muestra que track 6 pasa de UID temporal 2 a UID 1 sin nuevo placed. El comparador [antes/después](../../outputs/v2/flow-new/comparacion-reaparicion.json) permite documentar el fallo histórico con el mismo flujo de detecciones post-tracker y cambio de contador. La corrección es de identidad lógica.
- **CACAOLAT al retirar.** Sigue trazable y reproducible en el perfil activo. Se ve otra observación exterior de la clase con ID 11 y UID 4. UID 1 nunca recibe una trayectoria exterior continua. La omisión se materializa en la reasociación/retirada del contador; falta instrumentar la salida previa a ByteTrack alrededor de frames 79–91 para saber si hubo pérdida de detección, geometría inconsistente o fallo de asociación en ese intervalo. Resolverlo aceptando desaparición como baja haría fallar casos de oclusión. Los JSON históricos [retirada](../../outputs/v2/flow-new/retirada.json) y [resultado](../../outputs/v2/flow-new/resultados.json) sirven como comparación.
- **TURIA extra.** El [piloto](../V2-piloto-escenas-dificiles.md) documentó tres detecciones directas a partir del frame 125 de una prueba de dos cajas, tercer depósito a 5,75 s y persistencia al usar NMS IoU 0,55. La evidencia atribuye la observación extra al detector/postprocesado del candidato de 60 imágenes. Otro caso es el tercer clip de la campaña, con un extra al final según [su benchmark](../../outputs/v2/system/yolo26s-third-winner.json). No asignar una causa idéntica a ese otro caso sin traza. En el replay nuevo del apilado Flow, el candidato activo conservó dos unidades.
- **Fondo y falsas revisiones.** [Informe de los cuatro Flow](../../outputs/v2/flow-dec07/informe.md) ubica dos revisiones exteriores en 41be3da1 a 5,33 y 6,96 s, con el DAMM contabilizado dentro. [Regresión posterior](../../outputs/v2/roi-background-filter/informe.md) registra revisiones 2→0, estado Correcto, y 29 eventos correctos en diez secuencias compuestas. En ambos conjuntos posteriores, consultar el [JSON con pesos](../../outputs/v2/roi-background-filter/41be3da1.json): usa hard-pilot a 416, una escala, 0,25. La evidencia de fondo es histórica para esa ejecución. No hubo campaña nueva de los cuatro Flow con el perfil activo en esta auditoría. El filtro por ambigüedad exterior existe en el código actual y no modifica las detecciones.

### F.3. Material gráfico verificable

| Visual | Fuente y elaboración |
|---|---|
| Arquitectura de entradas y decisiones | Mermaid §A.2, etiquetar módulos y los límites API/Ultralytics/backend. |
| Secuencia por frame | Orden de §B.1 y contrato §B.2. Añadir carriles de hilo worker, ledger y lectura de clientes, y marcar el lock. |
| Asociación de dos cajas | Ejemplo de costes §B.3 para ilustrar el algoritmo. Superponer una cronología real del cambio ID 1→6 y UID 1 de §C.5, con [imagen histórica de referencia](../../outputs/v2/flow-new/Worker_stacking_crate_on_pallet_90a46689.jpg) solo para el apilado. |
| ROI y fondo | ROI real de `referencias.json` y capturas [Flow 07](../../outputs/v2/flow-dec07/referencias.jpg). Mostrar pie, bbox y proporción de área. Usar geometría de CACAOLAT exterior de la traza nueva para un ejemplo de borde. |
| Máquina de estados | Mermaid §C.3, separar eventos placed/removed, alertas y etiquetas visuales. Usar la tabla para condiciones completas. |
| Cronología de inventario | Tabla de §C.5 como series escalonadas de stock, una capa por UID. Para CACAOLAT diferenciar el inventario físico de referencia del ledger. |
| Ciclo de alertas | Tabla §D.2 y ejemplo §D.3. El ejemplo es ilustrativo. Alternativa real con uncertain de retirada y [regresión de fondo](../../outputs/v2/roi-background-filter/41be3da1.json). |
| Salida AR | [test_ar.py](../../tests/test_ar.py), contrato de §E.2 y [muestra guardada](../../outputs/ar-qa/most-markers.json). Verificar procedencia de la sesión antes de rotularla con una versión de pesos. Dibujar cupos y cajas invisibles sin duplicar la interfaz de Unity. |

### F.4. Índice propuesto y delimitación

| Apartado | Relato y fuentes principales |
|---|---|
| **5.1. Entradas y arquitectura de la sesión** | Pedido, catálogo, vídeo, configuración y trabajador. main.py, orders.py, model_config.py, processing.py. |
| **5.2. Del fotograma a las observaciones seguidas** | Reloj, coordenadas, ByteTrack, color, contrato Detection. processing.py, detection.py, color_support.py y trackers instalados. |
| **5.3. Identidad, zona de carga y eventos de inventario** | ROI, trayectoria, voto, relación track↔UID, colocación, oclusión y retirada. counting.py y counting.json. |
| **5.4. Comparación de cantidades y gestión de alertas** | Ledger, límites de cupo, alertas, revisión y cierre. verification.py y Session.finish_order. |
| **5.5. Resultados y proyección del estado** | Snapshots, exportación y contrato AR. processing.py, main.py y ar.py. Usar los replays para ilustrar mecanismos. |

**Fronteras.** Capítulo 4.5 desarrolla mejoras de detector y entrenamiento. El 5 desarrolla cambios del contador y del ledger. El 6 explica Unity y renderizado. El 7 cubre cliente, API como transporte, ejecución e instalación. El 8 usa casos etiquetados con criterios de aceptación por caja/pedido, latencia y evaluación en cámara real. En este capítulo los tests prueban mecanismos concretos.

**Decisiones confirmadas.** Identidad propia tras ByteTrack; no descontar por desaparición; retirada respaldada por observación exterior; permitir apilado por cobertura 2D; conservar SKU tras confirmar; verificar por cantidades y emitir revisión si la identidad no está respaldada. Las reglas se verificaron en código y tests. Los comentarios justifican preservar inventario, visibilidad conservadora y comportamiento explorado para oclusión y fondo. El motivo numérico preciso de cada umbral y su validez en cámaras distintas siguen sin verificarse.

**Discrepancias y pendientes.** `docs/V2-piloto-escenas-dificiles.md` conserva la descripción de YOLO11n activo en su momento. Hoy se carga YOLO26s campaña. La retirada de CACAOLAT sigue abierta. Instrumentar tensor post-NMS antes del callback, salida de ByteTrack y candidatos de reasociación en frames 79–91 antes de ajustar lógica. Cuando haya vídeo real independiente, medir salidas en bordes y oclusiones, distancia de proyección con cajas apiladas y errores por pedido en escenas distintas. El procedimiento actual usa fotogramas y FPS nominales, asume perspectiva calibrada mediante ROI y no mide profundidad, resolución de identidad con apariencia ni tiempo real de una cámara conectada.

