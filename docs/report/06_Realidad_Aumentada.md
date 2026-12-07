# 6. Investigación técnica · Desarrollo de la realidad aumentada

## 0. Inventario y alcance real

**Resultado comprobado.** DAMM Pallet Vision dibuja símbolos 2D con coordenadas de imagen sobre el último fotograma anotado de una verificación. Python decide el estado de cada caja; Unity transforma su recuadro al rectángulo de vídeo y dibuja el símbolo. La entrada demostrada es un vídeo grabado de una cámara externa o un clip sintético. No hay registro espacial respecto al mundo físico.

Proyecto `C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m`. La prueba de esta auditoría consultó el modelo real del backend y obtuvo `v2-yolo26s-campaign`, `models/candidates/yolo26s-campaign.pt`, 416 px, CPU. El perfil vigente define una escala, confianza detector 0,10, contador 0,25 y NMS activa a IoU 0,50. `active.json` apunta al perfil de campaña. ByteTrack se ejecuta en Python. Unity no carga pesos ni distingue arquitecturas de detector. [Activador](../../models/active.json) · [Perfil](../../models/profiles/yolo26s-campaign.json) · [Capítulo 5](05_Backend_Verificacion.md)

| Evidencia | Resultado |
|---|---|
| [ProjectVersion.txt](../../unity/ProjectSettings/ProjectVersion.txt) | Unity **6000.6.11f1**, revisión **34837772f4f8**. |
| Compilación local | C# **9.0**, verificado por `-langversion:9.0` en `unity/Library/Bee/artifacts/1900b0aE.dag/Assembly-CSharp.rsp` y respuesta del ensamblado Editor. El player incluye MonoBleedingEdge. Esto acredita el lenguaje y runtime del artefacto local, sin inferir un target de API a partir del enum serializado. |
| [ProjectSettings.asset](../../unity/ProjectSettings/ProjectSettings.asset#L44) | Producto DAMM Pallet Vision, tamaño nominal 1920×1080, Web 960×600, `resizableWindow: 0`, `fullscreenMode: 1`, `insecureHttpOption: 1`. No son medidas de una captura. El helper asigna HTTP inseguro solo en desarrollo. |
| [EditorBuildSettings](../../unity/ProjectSettings/EditorBuildSettings.asset) | Escena habilitada `Assets/Damm/Pallet.unity`, GUID afba0400517c3cc46a623efdc0727857, sin objetos de configuración registrados allí. |
| [ConfigurePallet.cs:25](../../unity/Assets/Damm/Editor/ConfigurePallet.cs#L25) | Windows standalone 64 bits, Development, destino `outputs/unity-windows/PalletVision.exe`. |
| [Binario](../../outputs/unity-windows/PalletVision.exe) | Se ejecutó el player existente, sin recompilar. A su lado UnityPlayer.dll, MonoBleedingEdge, PalletVision_Data y dependencias nativas. |
| [manifest.json](../../unity/Packages/manifest.json) y [packages-lock.json](../../unity/Packages/packages-lock.json) | Módulos Unity 1.0.0. El visor usa Engine/Core, IMGUI, UnityWebRequest, JsonUtility y ImageConversion. Rider 3.1.0 y Visual Studio 2.0.26 son integración de editor. La presencia de módulos genéricos xr, androidjni, video, ui y otros no implica su uso. |

**Plataforma.** Windows y WebGL aparecen como módulos de editor instalados. Solo hay ruta de build y player comprobado para Windows en esta auditoría. El editor usa la misma escena y script al pulsar Play; las herramientas de configuración y build quedan en Editor. No se verificó un artefacto WebGL, Android ni un dispositivo móvil. La jerarquía, los paquetes y el único script de ejecución carecen de AR Foundation, ARCore, Vuforia, XR Origin, cámara AR, detección de planos, anclajes 3D, marcadores fiduciales o geolocalización. El GameObject Camera de la escena limpia el fondo. No recibe imágenes de la cámara del toro. Tampoco se utiliza VideoPlayer: llegan JPEG independientes. No se localizaron requisitos docentes textuales que permitan certificar el cumplimiento de RA espacial. El [documento de implementación](../realidad-aumentada.md#decisiones-y-límites) ya deja esa interpretación pendiente de confirmación.

**Historia con evidencia.** La primera integración registrada describe ejecución Windows, detector YOLO11n, ByteTrack y símbolo pintado en Unity sobre JPEG anotado. `docs/realidad-aumentada.md` conserva esa descripción y las pruebas de aquella etapa. El cambio activo posterior es el perfil de detección de Python. El protocolo del player se conserva y se volvió a probar aquí con YOLO26s. La documentación anterior discutió enviar vídeo y detecciones por canales separados o dibujar los símbolos en OpenCV. Eligió el paquete único y dibujo de símbolos en Unity. Android y RA espacial se enunciaron como posibles ampliaciones. No se halló prototipo ejecutable de esas ampliaciones ni evidencia para presentar la guía secuencial de picking, marcas de faltantes o un modo de inspección de palé final como funcionalidades entregadas.

## 1. Objetivos y diseño de la solución

El recuadro diagnóstico identifica producto detectado, track y confianza, pero no señala si esa **unidad** ocupa cupo del pedido. La superposición acerca esta decisión a la caja visible. El beneficio esperado es localizar con rapidez qué caja revisar sin cruzar mentalmente tabla e imagen. No se midieron tiempo de tarea, error humano, ergonomía ni mejora de productividad.

| Situación | Símbolo en Unity | Interpretación |
|---|---|---|
| Caja contabilizada, visible y coherente, dentro de cupo | Tick verde, estado API correct | Unidad visual válida para ese pedido. No equivale al resultado global del pedido. |
| Caja contabilizada y visible que supera cupo | Cruz roja, API excess | Unidad de más de una referencia pedida. |
| Caja contabilizada y visible de SKU ajeno | La misma cruz roja, API unexpected | Referencia que no figura en el pedido. La cruz no distingue ambos motivos. Consultar el pedido/alertas en otro cliente. |
| Detección sin track, caja pendiente, observación débil, conflicto de clase, ID ambiguo, caja oculta o fuera | Sin símbolo si no pasa la selección de visibilidad | El estado de inventario se decide aparte. Una caja oculta puede seguir consumiendo cupo. Un recuadro por sí solo no garantiza marca. |
| Falta una unidad | Sin objeto físico al que apuntar | El faltante pertenece al informe de verificación. |
| Fallo de comunicación o sesión aún sin frame visible | Texto de estado/error, sin capa de vídeo y símbolos | Diferente de un frame válido con cero marcadores. |

Una caja detectada es una predicción de YOLO. Una seguida lleva ID de ByteTrack. Una contabilizada tiene identidad lógica y evento de alta en el ledger. Para que sea visible en RA, el contador exige estado deposited, voto consistente y coherencia de clase actual, votada y almacenada. Correct/excess/unexpected resulta de proyectar ese ledger sobre las cajas visibles. Sobre el mismo JPEG pueden aparecer recuadros de depuración sin símbolo y cajas correctas junto a cajas incorrectas.

**Uso.** Se prepara pedido, vídeo y ROI en React o Streamlit y se inicia la sesión en FastAPI. Se copia el ID de sesión y se conecta Unity al mismo servidor. Unity solo ofrece URL, ID y Conectar, además de imagen y estado, número de frame y tiempo. No carga pedidos, ajusta ROI, gobierna pausa/reanudación, confirma alertas ni exporta informes. La cámara elevada del toro es la perspectiva prevista. El operador viendo directamente el palé mediante móvil, gafas o pantalla montada en el toro no se ha validado.

## 2. Arquitectura e integración con el backend

```mermaid
flowchart LR
  A["Session.run · processing.py"] --> D["Detector.process · YOLO + ByteTrack"]
  D --> C["EventCounter.update · counting.py"]
  C --> V["Verification.apply · verification.py"]
  C --> M["frame_markers · ar.py"]
  V --> M
  A --> J["Session.annotate · JPEG anotado"]
  J --> P["ar_frame = number, time, jpeg, markers"]
  M --> P
  P --> H["GET /api/sessions/{sid}/ar · main.py"]
  H --> U["PalletViewer.ReadReply · textura y datos"]
  U --> R["OnGUI · FitVideo + símbolos"]
```

[Session.run:243](../../backend/app/processing.py#L243) procesa detecciones y actualiza inventario antes de llamar a [annotate:165](../../backend/app/processing.py#L165). OpenCV dibuja ROI, bounding boxes y textos sobre el frame, luego escala a ancho máximo 1100 preservando aspecto salvo redondeo entero de altura. JPEG calidad 75, guardado en texto base64. Ese mismo JPEG alimenta el preview y el paquete AR. El AVI anotado incorpora el dibujo de OpenCV, no la capa de Unity. El clip nuevo entró a **1280×720** y el JPEG final midió **1100×618**; 90.297 bytes de JPEG en esa muestra (120.396 caracteres base64 antes de JSON). No hay recorte en este paso.

[frame_markers:6](../../backend/app/ar.py#L6) consume cupo por orden de entrada al ledger, incluso si una caja está temporalmente invisible. Solo exporta las entradas presentes en `visible_confirmed`. Tras retirada, la siguiente unidad visible del mismo SKU puede convertirse en correct. Si reaparece el mismo UID sin baja conserva prioridad. El verificador trabaja por SKU y Unity ignora toda esa lógica. Los criterios completos de identidad, confirmación y retirada están en [05_Backend_Verificacion.md](05_Backend_Verificacion.md).

### Contrato y ejemplo observado

[main.py:303](../../backend/app/main.py#L303) atiende `GET /api/sessions/{sid}/ar?after=N`, con `after` entero por defecto 0 y `Cache-Control: no-store`. [Session.ar_snapshot:111](../../backend/app/processing.py#L111) devuelve HTTP 200 para sesión existente, con frame si number > after o null si no hay novedad. Sesión desconocida da 404, consulta con tipo inválido da 422 por validación de FastAPI. Error de procesamiento de sesión conocida puede venir dentro de un 200 (`status=error`). No hay mecanismo de búsqueda ni autenticación a nivel de esta ruta. Unity exige GUID formulario N de 32 hex y URI absoluta HTTP(S), recorta espacios y barra final y concatena la ruta. Predeterminado de escena `http://127.0.0.1:8001`. La asociación es por ID de sesión, no por ID de caja ni nombre de vídeo.

Extracto real del final de la prueba con campaña. Se omite el base64 y se conservan dos de cuatro marcadores:

```json
{
  "status": "completed", "mode": "real", "error": null,
  "frame": {
    "number": 240, "time": 9.958333333333334, "jpeg": "<base64 omitido>",
    "markers": [
      {"box_id": 1, "sku": "SKU-001", "status": "correct",
       "box": [0.2739758253, 0.5185093774, 0.4754620552, 0.6969711728]},
      {"box_id": 8, "sku": "SKU-003", "status": "unexpected",
       "box": [0.4634084225, 0.2346651925, 0.6781664848, 0.5588583628]}
    ]
  }
}
```

`status,mode,error` son strings (error puede ser nulo). `number` entero basado en uno, `time` segundos de vídeo (double en JSON/Python, float en C#), `jpeg` string, `markers` array de objetos. `box_id` entero de identidad lógica en emisión normal, `sku,status` strings, `box` array xyxy de cuatro números en fracciones del ancho/alto con origen superior izquierdo. Unity deserializa status/modo/error, número, tiempo, JPEG y solo status/box de cada Marker. Ignora box_id y sku. No hay confianza, orden de picking ni track_id en el paquete AR. El endpoint no transmite versión del snapshot global. `after=240` devolvió `{"status":"completed","mode":"real","error":null,"frame":null}`.

```mermaid
sequenceDiagram
    participant W as Session.run
    participant L as Contador y ledger
    participant A as FastAPI /ar
    participant U as PalletViewer
    W->>L: EventCounter.update y Verification.apply
    W->>W: annotate y frame_markers bajo RLock
    U->>A: ReadFrames GET after=N
    A->>W: ar_snapshot(N) bajo RLock
    W-->>A: Último paquete o frame=null
    A-->>U: Reply
    alt Hay frame
        U->>U: ReadReply carga JPEG, sustituye displayed y actualiza after
        U->>U: OnGUI Repaint dibuja vídeo y marks
    else Sin novedades
        U->>U: Conserva textura y displayed
    end
    U->>U: Espera 0,15 s si la sesión sigue
```

React recibe snapshots por WebSocket de sesión con número de versión. Streamlit usa REST y su fragmento periódico de monitorización. Unity usa GET REST de un paquete más pequeño y controla frescura con after. Los tres pueden observar una misma sesión; ninguno crea otro pipeline de inferencia al observarla.

## 3. Escena, ejecución y símbolos en Unity

### Escena serializada

[Pallet.unity:124–255](../../unity/Assets/Damm/Pallet.unity#L124) contiene dos GameObjects raíz:

- **Visor de verificación**, Transform identidad en origen y `Assembly-CSharp::PalletViewer` habilitado. Script GUID `0deb7c560048ebc469d652f7ee14c955`, correspondiente a su .meta. El único ajuste serializado del script es server.
- **Fondo**, Transform en origen y Camera habilitada. SolidColor RGBA (23,28,35,255), máscara de culling 0, sin geometría que aportar. No es un origen de vídeo.

Assets contiene la escena, script, helper de editor y .meta. No se hallaron Canvas, RectTransforms, RawImage, sprites/prefabs de marca, EventSystem, materiales propios ni textos serializados. Los controles son IMGUI, sobre `GUILayout.BeginArea(Rect(14,14,Screen.width−28,146))`, con labels, dos campos y botón ancho 90. Vista de vídeo en el rectángulo de §4. Sin anchors ni pivots de UI. [ConfigurePallet.CreateScene:10](../../unity/Assets/Damm/Editor/ConfigurePallet.cs#L10) recrea la escena a mano desde menú con esos objetos, la guarda y ajusta BuildSettings. No participa durante Play y no se ejecutó en esta auditoría.

### Script y ciclo de vida

| Método local | Comportamiento |
|---|---|
| [Awake:39](../../unity/Assets/Damm/PalletViewer.cs#L39) | Activa runInBackground y crea textura vídeo RGB24 de 2×2 sin mipmaps, tick y cruz. |
| [Start:47](../../unity/Assets/Damm/PalletViewer.cs#L47) | Lee `-dammServer URL`, `-dammSession ID` y `-dammTrace`; si hay ID llama Connect. |
| [Connect:66](../../unity/Assets/Damm/PalletViewer.cs#L66) | Detiene la coroutine anterior, limpia displayed, valida destino e inicia una sola coroutine ReadFrames. Cambiar solo el texto no altera la conexión hasta pulsar el botón. |
| [ReadFrames:83](../../unity/Assets/Damm/PalletViewer.cs#L83) | GET secuencial con timeout 3 s. `using` libera cada solicitud. Espera al resultado antes de iniciar la pausa de 0,15 s. |
| [ReadReply:108](../../unity/Assets/Damm/PalletViewer.cs#L108) | JsonUtility → base64 → LoadImage. Solo tras decodificar actualiza displayed y after. Registra frame con tracing. Traduce estados y decide fin de coroutine. |
| [OnGUI:146](../../unity/Assets/Damm/PalletViewer.cs#L146) | Controles y estado. En Repaint, con displayed y altura ≥200, ajusta rectángulo, dibuja textura y marcas. No hay Update. |
| [FitVideo:179](../../unity/Assets/Damm/PalletViewer.cs#L179) | Escala uniforme y centrado. |
| [CreateSymbol:186](../../unity/Assets/Damm/PalletViewer.cs#L186) y [SegmentDistance:209](../../unity/Assets/Damm/PalletViewer.cs#L209) | Rasterizan dos texturas RGBA32 una vez. |
| [OnDestroy:59](../../unity/Assets/Damm/PalletViewer.cs#L59) | Destroy para video, tick y cross. |

Fragmentos reales y efecto:

```csharp
if (!video.LoadImage(Convert.FromBase64String(reply.frame.jpeg)))
    throw new FormatException("JPEG inválido.");
displayed = reply.frame;
after = displayed.number;
```

Se reutiliza la instancia de Texture2D; LoadImage reemplaza contenido y puede cambiar dimensiones. No crea una textura de vídeo por paquete desde código propio. La entrada JSON, objetos deserializados y bytes base64 requieren asignaciones por respuesta con frame, sin pooling explícito. Un error de red retira displayed aunque la última textura siga asignada y no se dibuje. JSON/base64 inválidos capturados como ArgumentException/FormatException reinician after; no es una política general para cualquier excepción. [Unity ImageConversion.LoadImage](https://docs.unity3d.com/cn/6000.0/ScriptReference/ImageConversion.LoadImage.html)

```csharp
GUI.DrawTexture(new Rect(x, y, size, size),
    marker.status == "correct" ? tick : cross);
```

Solo correct dibuja el tick. Cualquier otro status de marcador bien formado usa cruz. No se crean GameObjects por caja. Se vuelve a recorrer el último array cada Repaint, tras dibujar el vídeo, con orden de marcadores recibido. No hay animación/interpolación, ordenación por profundidad ni evitación de solapes. Una marca posterior puede cubrir parte de otra. No se conservan instancias de símbolo vinculadas a box_id.

**Diseño rasterizado.** Cada símbolo es una textura 64×64 sin mipmaps. Tick verde RGBA (104,239,151,255), segmentos de (16,29) a (27,19) y a (48,44). Cruz roja RGBA (255,103,113,255), diagonales (19,19)→(45,45) y (19,45)→(45,19). Distancia a segmento ≤3,8 texeles; el punto más cercano se obtiene proyectando a la recta y limitando el parámetro a [0,1]. Fondo circular centrado en (32,32) y radio 29, RGBA (19,24,29,235), resto transparente. Estas coordenadas son de rasterización de textura y no del vídeo. Unity aporta coroutines, web request, JsonUtility, Texture2D, API IMGUI y pintura. El proyecto aporta selección de marca, geometría, aspecto y comportamiento de conexión.

## 4. Posicionamiento y sincronización

### 4.1. Transformación geométrica exacta

El predictor restaura las detecciones a la imagen original antes de ByteTrack. El tamaño de entrada 416 no es la referencia de la superposición. [Detector.process:84](../../backend/app/detection.py#L84) toma `box.xyxy` en píxeles de la imagen original y divide `x1,x2` por ancho, `y1,y2` por alto. Python no convierte a centro/ancho/alto al transmitir. En el JPEG reducido por OpenCV, esas fracciones conservan la referencia espacial salvo redondeo de altura y discretización. No hay recorte de imagen por ROI, espejo, giro o corrección de lente aplicada por Unity.

Para pantalla de tamaño Sw, Sh, `A=(14,164,Sw−28,Sh−178)`. Si hay frame y Sh≥200:

1. Con textura w×h, `k=min(Aw/w,Ah/h)`. `W=w×k,H=h×k`, `X=Ax+(Aw−W)/2,Y=Ay+(Ah−H)/2`. Se produce letterboxing horizontal o vertical según relación de aspecto. No se estira la imagen a llenar ambas dimensiones.
2. Para bbox normalizada `[l,t,r,b]`, tamaño común `S=clamp(0,075×H,20,52)` px.
3. Centro objetivo en X `cx=X+W×(l+r)/2`. Borde superior en Y `top=Y+H×t`. Altura de caja en vista `Hbox=H×(b−t)`. Centro objetivo en Y `cy=top+min(0,6×S,0,35×Hbox)`.
4. Rectángulo final `(clamp(cx−S/2,X,X+W−S), clamp(cy−S/2,Y,Y+H−S), S,S)`. IMGUI usa origen superior izquierdo, Y hacia abajo igual que los recuadros. Por ello no hay `1−y` en la colocación. La textura rasterizada internamente tiene su propia indexación; no cambia el sistema de coordenadas de la proyección.

Fuente: [PalletViewer.OnGUI:159–177 y FitVideo:179](../../unity/Assets/Damm/PalletViewer.cs#L159). El comentario apunta a mantener el símbolo dentro de su caja. El código limita al **área de vídeo**, y en una caja baja o estrecha el cuadrado puede sobresalir del bbox. No hay clamp contra borde de caja, únicamente contra borde de vídeo. Una ventana muy estrecha o vídeo de relación extrema podría producir W o H inferiores al tamaño mínimo 20; no se valida explícitamente ese caso. Los rectángulos de tamaño inusual tampoco se comprueban por rango ni orden de coordenadas en Unity, solo longitud 4. Para una caja junto a esquina, el clamp desplaza el cuadrado dentro del vídeo si cabe. La coordenada 0 proyecta al borde superior o izquierdo; 1 al inferior o derecho. Un punto (0,5;0,5) proyecta al centro del vídeo, que no necesariamente coincide con el centro de pantalla por el encabezado.

### 4.2. Ejemplo numérico con detección real

Bbox correct de DAMM UID 1, frame 240, §2. Aproximadamente (350,69;373,33;608,59;501,82) px a 1280×720. JPEG medido 1100×618. Se calcula en un rectángulo de pantalla **ilustrativo** de 1280×720, no medido mediante captura:

- Área disponible (14,164,1252,542). Factor 542/618 ≈0,87702. Vídeo en (157,638;164), ancho 964,725 y alto 542. El margen se reparte lateralmente.
- S=40,65 px. Centro horizontal 519,138. Top de caja 445,032. Altura de caja 96,725. Se suman min(24,390;33,854)=24,390 px. Centro vertical 469,422.
- Tick en rectángulo **(498,813;449,097;40,650;40,650)**. El clamp no altera esta posición.

La misma caja en pantalla ilustrativa 960×1000 usa vista (14;313,193;932;523,615), margen vertical y símbolo de 39,271 px, situado en (343,603;588,619). En pantalla baja 1300×300, vista de 217,152×122, símbolo de 20 px por límite inferior. Son verificaciones numéricas de la fórmula en tres relaciones de aspecto. El proyecto tiene ventana no redimensionable por configuración; no se probó arrastrar bordes en el player. No hay calibración de perspectiva, profundidad, anclaje en mundo real, compensación óptica ni conversión de coordenadas de pantalla a espacio Unity.

### 4.3. Sincronización, cadencias y comportamiento de conexión

Session mantiene el lock sobre orden de eventos, JPEG y marcas. Asigna un único diccionario `ar_frame`. La respuesta copia la referencia al paquete completo y el siguiente frame sustituye esa referencia. El número empieza en 1 y `time=(number−1)/fps`. El estado técnico puede cambiar entre frames, por ejemplo, tras detener la sesión sin cambiar la última imagen. El número y tiempo son del vídeo, no timestamp de red o reloj sincronizado.

Unity espera cada respuesta antes de emitir la siguiente. En una ejecución normal no hay respuestas simultáneas; al reconectar detiene la coroutine anterior y reinicia after. No hay verificación client-side adicional de que el número sea creciente. Confía en el filtro del servidor. `LoadImage`, `displayed` y `after` se actualizan en el mismo paso de coroutine, antes del siguiente dibujo IMGUI. Un frame nulo mantiene el último resultado, incluida una pausa. Una respuesta terminal se procesa primero y después termina el polling; deja visible el último paquete recibido. `completed,stopped,error` son terminales. El cliente no trata como terminal una 404 o un fallo de transporte. Limpia displayed, reinicia after=0 y reintenta cada ciclo. Reiniciar FastAPI elimina la sesión en memoria. Para volver a observar el flujo se necesita un ID nuevo. No hay watchdog que retire una referencia correcta mientras se espera una petición todavía en curso. No hay exportación de las marcas desde Unity.

**Cuatro cadencias diferentes.** El clip registró 24 FPS nominales. El backend lee según coste de procesar cada imagen, no según la frecuencia de dibujo. El polling espera 0,15 s después de resolver cada GET, de modo que ~6,67 solicitudes/s es cota ideal antes de añadir red, decodificación y scheduling. Actualizaciones útiles pueden ser menos que solicitudes, y OnGUI puede repintar la misma imagen varias veces. La relación 104/240 indica cobertura de paquetes nuevos en esa ejecución. No mide ni FPS visibles ni latencia extremo a extremo. Para ésta harían falta timestamps de captura, inferencia, respuesta y presentación con relojes comparables.

```mermaid
sequenceDiagram
    participant B as Último paquete backend
    participant U as ReadFrames en Unity
    B->>B: Actualiza 226, 227 y 228
    U->>B: GET after=226
    B-->>U: Paquete 228 con 4 marcas
    U->>U: Decodifica y conserva 228
    Note over U: Espera 0,15 s más scheduling
    U->>B: GET after=228
    B-->>U: Paquete 229 con 4 marcas
    Note over B,U: El log también muestra 231, 233, 236, 238 y 240
    B-->>U: Paquete 240 con 4 marcas y estado completed cuando ya ha cerrado
    U->>U: Conserva último paquete al terminar
```

La secuencia 226→228→229→231→233→236→238→240 es medida del log. La llegada del estado completed se confirmó mediante GET independiente. El log de `-dammTrace` no registra el estado técnico de cada paquete ni todos los GET sin novedades, por lo que la condición terminal del diagrama describe el protocolo y no un timestamp observado de la coroutine. Saltarse frame 227 en pantalla no implica que Python omitiera su análisis.

## 5. Validación y limitaciones

### 5.1. Evidencia histórica y nuevas pruebas

| Evidencia | Resultado y alcance |
|---|---|
| [docs/realidad-aumentada.md:106–117](../realidad-aumentada.md#L106) | Histórico con YOLO11n CPU y ByteTrack, Unity 6000.6.11f1, clip de 190 frames, 71 actualizaciones ordenadas según el informe y verificación visual de un tick y dos cruces. 71 cuenta paquetes con un número nuevo mostrado por la lógica de cliente. No son 71 detecciones ni tasa de refresco por segundo. El log local `unity.log` solo conserva una línea de frame 190 en la ejecución que contiene, con una marca; no permite reproducir las 71 líneas ni asegurar que sea la misma observación visual. |
| [unity-clean-build.log](../../outputs/v2/system/unity-clean-build.log), [unity-clean-scene.log](../../outputs/v2/system/unity-clean-scene.log) | Registros históricos de editor/build. No constituyen prueba de Android ni equivalencia visual entre editor y player. |
| [most-markers.json](../../outputs/ar-qa/most-markers.json) | Payload histórico de frame 185 a 7,6667 s, una marca correct y dos unexpected, con JPEG. Independientemente de lo reportado del último frame, este archivo por sí solo muestra el estado del frame 185 y carece de metadata del checkpoint. No atribuirlo a campaña. |
| Activación de campaña, [capítulo 4.4](04_04_Evaluate_Models.md) | Prueba guardada de 240 frames con inventario correcto para su pedido, player consumió JPEG y marcadores. Pedido diferente al de la nueva prueba. |
| **Nueva integración, 7 dic 2026** | Player Windows preexistente, modo batch, FastAPI local, CPU, modelo campaña. Clip conocido de 1280×720 y 24 FPS, `outputs/v2/system/Worker_loading_crates_onto_pallet_1103f431.mp4`, 240 frames. ROI [(0,12;0,22),(0,88;0,22),(0,95;0,94),(0,05;0,94)]. Pedido diagnóstico 1 DAMM y 2 TURIA, sin CACAOLAT. Inventario final 2/2/2, Incorrecto como correspondía para ese pedido. 104 entradas de trace de frames nuevos; último 240 con cuatro marcadores: tres correct (DAMM UID 1 y TURIA UIDs 2 y 6) y un unexpected (CACAOLAT UID 8). El número de cajas visibles no equivale al inventario. No se observó la ventana en esta ejecución ni se midió latencia. |
| **Pruebas focalizadas, 7 dic 2026** | `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/test_ar.py tests/test_processing.py`, **6 pasaron**, una advertencia de depreciación de TestClient. Pruebas de API/backend con fixtures, no pruebas de Play Mode ni validación del detector. |

La prueba nueva arrancó Uvicorn y ejecutó las rutas de subida y sesión con directorios de salida redirigidos en memoria a un temporal. Se confirmó /api/model antes de crear la sesión. Se lanzó el ejecutable con `-batchmode -screen-fullscreen 0 -screen-width 1280 -screen-height 720 -dammTrace -dammServer http://127.0.0.1:8026 -dammSession ID -logFile RUTA`. Se cerraron los procesos de prueba. Los artefactos nuevos quedaron fuera del proyecto en `C:/Users/monde/AppData/Local/Temp/damm-report06-2gh4f41o`. `unity-player.log` acredita las cargas del player. `ar-final.json` conserva la respuesta con metadata en vez de base64 y `backend-final.jpg` es el JPEG real de OpenCV sin símbolos de Unity. El temporal puede expirar; la tabla y el extracto reproducen los datos clave.

[Test backend AR:13](../../tests/test_ar.py#L13) usa detecciones y estado controlados. Comprueba emisión solo de cajas confirmadas, proyección de cupos y coherencia de JPEG/markers, ocultación, retirada/reasignación y respuesta sin novedad. [Test AR:69](../../tests/test_ar.py#L69) comprueba simulación sin marcas. [test_processing.py](../../tests/test_processing.py) cubre controles, cierre con incertidumbre y defectos de vídeo. Los assets del proyecto Unity no contienen ensamblados de pruebas propios. La presencia de paquetes/cache genéricos no demuestra que haya tests NUnit de este visor.

### 5.2. Matriz de casos

| Caso | Entrada y expectativa según código | Resultado, evidencia y alcance |
|---|---|---|
| Correcta | Caja confirmada visible dentro de cupo → tick | API nueva devuelve tres correct y player registra cuatro marcas totales. Tick según código; evidencia visual histórica. |
| Exceso | Confirmadas visibles de mismo SKU por encima de cupo → cruz | Regla ejercitada en fixture AR. En prueba nueva había DAMM de más en inventario, sin exceso visible en el snapshot final. |
| Ajena | SKU de catálogo ausente en pedido → cruz | unexpected UID 8 en respuesta nueva. Misma geometría/color que exceso según código. |
| Pendiente | Detección aún sin alta o visibilidad confiable → sin símbolo | Probado en fixture. Inicio de clip nuevo registró cero marcas, sin atribuir cada ausencia a una causa individual. |
| Oclusión | Conserva stock y cupo, omite marca | Fixture AR y replay DAMM del capítulo 5. No se grabó el aspecto de la ventana en esa transición. |
| Reaparición | Restituye marca cuando UID vuelve a visible_confirmed | Reasociación comprobada en replay de capítulo 5; dibujo derivado del contrato. |
| Retirada | Baja observada libera cupo, elimina marca | Fixture. El caso real sintético de CACAOLAT del capítulo 5 continúa fallando en continuidad y no acredita una retirada exitosa. |
| Reasignación | Siguiente caja pasa de exceso a correcta tras liberar cupo | Fixture de backend. Cambio de color previsto por OnGUI; transición no observada en nueva UI. |
| Movimiento | Reposicionamiento cambia bbox y posición del símbolo si sigue visible/coherente | Actualizaciones múltiples medidas. Sin medida visual de error espacial ni número de saltos percibidos. |
| Tamaño de ventana | FitVideo recalcula escala y márgenes en cada Repaint | Verificación matemática §4.2. Sin prueba de arrastre en ventana. |
| Sin novedades | after igual al último número → frame null, mantiene símbolo anterior | HTTP observado para 240; retención en C# comprobada por lectura. |
| Pausa | Mantiene último paquete, status En pausa, hace polling | Comprobada por tests de Session, no probada en player nuevo. |
| Fin | Último frame vigente, término de polling si status terminal | Clip nuevo finalizó y player decodificó frame 240. Cierre de coroutine por código. No se midió número de GET posteriores. |
| Cambio de sesión | Conectar cancela lectura anterior, vacía displayed y vuelve a after=0 | Lectura C#. Cambio manual no probado. |
| Red o sesión inválida | Error visible, oculta imagen y reintenta | Lectura C#. No se indujo desconexión para esta prueba. |

### 5.3. Reproducción visual y límites

Para capturas nuevas, usar una sesión local con el perfil activo y registrar ID del informe, modelo y frame en cada figura. Con dependencias existentes, desde raíz:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8001
```

Abrir React en ese servidor, cargar el clip y pedido diagnóstico de §5.1, definir ROI e iniciar. Sustituir ID por los 32 caracteres de esa sesión y ejecutar en otra consola:

```powershell
$sessionId = 'ID_DE_LA_SESION'
.\outputs\unity-windows\PalletVision.exe -dammServer http://127.0.0.1:8001 -dammSession $sessionId -dammTrace -screen-fullscreen 0 -screen-width 1280 -screen-height 720 -logFile "$env:TEMP\damm-ra-visual.log"
```

Para comprobar un cuadro intermedio, pausar en React y anotar el frame que indica Unity. Para un cuadro final, conectarse a la sesión completada con after inicial 0. Capturar la escena en editor mediante Hierarchy/Inspector de Pallet.unity y capturar la UI directamente del player, no reinterpretar el JPEG de backend con una capa simulada. Añadir una captura solo del JPEG como comparación si ayuda a identificar qué aporta Unity.

**Límites sostenibles.** Pantalla con vídeo grabado, seguimiento 2D dependiente del detector y contador, sin cámara en directo, sin profundidad ni calibración, y dependiente de buena visibilidad. El protocolo base64/JPEG intercambia ancho de banda y decodificación por simplicidad y coherencia de paquetes. Los saltos son esperables por diseño. Posibles marcas transitoriamente viejas si no hay novedad; permanecen al completar/detener y se ocultan al fallar la solicitud. No hay medida de precisión geométrica fuera de la propia bbox, latency p95, ergonomía en almacén, resistencia de red ni aceptación docente. La prueba Windows es un prototipo local. Mejoras futuras condicionadas a requisitos: capturar cámara en directo con fuente calibrada, medir latencia y movimiento, diferenciar visualmente exceso y ajeno, y, si se exige RA espacial, usar coordenadas del mundo obtenidas con calibración de cámara externa y registro con el dispositivo de visualización. Android requiere build y pruebas reales antes de citarlo como plataforma.

## 6. Síntesis para el report

| Apartado | Qué debe quedar en el cuerpo |
|---|---|
| **6.1. Objetivos y diseño de la solución** | Estado de caja sobre vídeo, significado de tick/cruz/ausencia, flujo de uso y alcance de superposición 2D. |
| **6.2. Arquitectura e integración con el backend** | Una figura de componentes y extracto del contrato JPEG+marcas. Delegar en capítulo 5 la máquina de conteo, la revisión y las alertas. |
| **6.3. Desarrollo de la aplicación en Unity** | Escena de dos objetos, ciclo de vida principal y dibujo IMGUI. Una captura real de la app con tick y cruz, si se obtiene. |
| **6.4. Posicionamiento y sincronización** | Fórmula, ejemplo numérico y cronología corta real. Diferencia entre FPS del clip y actualizaciones. |
| **6.5. Validación y limitaciones** | Prueba con campaña, contraste histórico, límites de cámara y plataforma y qué queda pendiente. |

La secuencia de cinco apartados explica primero el problema, luego distingue cálculo de estado y representación, y termina con evidencia. Para 4–6 páginas, priorizar tres figuras: diagrama de componentes, captura real y diagrama de proyección con bbox observada. Llevar a anexos detalle de DTO, matriz de pruebas completa, parámetros, logs, pasos de reproducción y jerarquía YAML si no aporta al cuerpo. Reservar instalación/build general, routing, política HTTP y roles de React/Streamlit para capítulo 7. Reservar validación industrial y criterios por pedido para capítulo 8.

| Archivo / función | Dato que respalda |
|---|---|
| [detection.py:84](../../backend/app/detection.py#L84), [counting.py:454](../../backend/app/counting.py#L454), [ar.py:6](../../backend/app/ar.py#L6) | Normalización de caja, visibilidad y proyección de cupos. |
| [processing.py:111](../../backend/app/processing.py#L111), [processing.py:165](../../backend/app/processing.py#L165), [main.py:303](../../backend/app/main.py#L303) | JPEG anotado, paquete, lock, endpoint y cursor. |
| [PalletViewer.cs](../../unity/Assets/Damm/PalletViewer.cs), [Pallet.unity](../../unity/Assets/Damm/Pallet.unity), [ConfigurePallet.cs](../../unity/Assets/Damm/Editor/ConfigurePallet.cs) | Cliente, jerarquía y build. |
| [test_ar.py](../../tests/test_ar.py), [most-markers.json](../../outputs/ar-qa/most-markers.json), [docs/realidad-aumentada.md](../realidad-aumentada.md) | Fixtures, paquete histórico y relato de primera integración. |
| `%TEMP%/damm-report06-2gh4f41o` y §2/§5.1 | Player probado con campaña y extracto real. |

| Parámetro | Valor |
|---|---|
| Servidor de escena | http://127.0.0.1:8001, editable o por argumento |
| Consulta | GET /api/sessions/{sid}/ar?after=N |
| Timeout y espera | 3 s por petición, 0,15 s **tras** la respuesta |
| Imagen | JPEG 75, ancho máximo 1100, base64, último frame |
| Área del vídeo | (14,164,Sw−28,Sh−178), sin dibujar si Sh<200 |
| Marca | 64×64 RGBA32 de origen, tamaño dibujado clamp(0,075×H,20,52) |
| Colocación | centro horizontal, min(0,6×S,0,35×Hbox) bajo borde superior; clamp a vista |
| Herramientas | Unity 6000.6.11f1 y C# 9.0. Player Windows 64 Development. |

**Decisiones documentadas.** JPEG y marcas juntos para reducir riesgo de desalineación entre canales, procesamiento completo independiente del visor, símbolos dibujados en Unity. **Decisiones observadas en código sin justificación experimental aislada.** Tamaño, paleta, márgenes y valores exactos de cadencia. **Beneficio inferido.** Ubicar físicamente en la imagen cuál unidad cumple cupo. **Pendiente.** Captura visual nueva del player con campaña, escenarios interactivos de pausa/reconexión/tamaño, latencia con reloj, criterios docentes, cámara real e instalación de un eventual target móvil. No sostener sincronización perfecta, AR espacial, uso en directo, 24 actualizaciones visibles por segundo, diferenciación visual entre exceso y ajeno ni fiabilidad industrial.

