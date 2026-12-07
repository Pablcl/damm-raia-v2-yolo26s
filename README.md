# Pallet Vision · Verificación inteligente de picking para DAMM

Esta copia experimental es **DAMM RAIA V2**. Consulta el [registro de datos y experimentos](docs/V2-experimentos.md).

Prototipo local Windows con FastAPI, React/TypeScript, YOLO de Ultralytics,
ByteTrack y OpenCV. No utiliza SAP, cámaras físicas ni servicios cloud.
El modelo predeterminado es **YOLO26s de campaña**. `models/active.json` selecciona `models/profiles/yolo26s-campaign.json`, que carga `models/candidates/yolo26s-campaign.pt` a 416 px, una escala, confianza de detección 0,10, rama *one-to-many*, NMS IoU 0,50, ByteTrack y confianza mínima del contador 0,25. YOLO11n se conserva como modelo histórico de V1.

## Verificación visual en Unity y Streamlit

Streamlit y Unity se conectan al mismo servidor FastAPI que React. El visor Unity
superpone ticks verdes y cruces rojas al vídeo procesado. Consulta la
[guía técnica de realidad aumentada](docs/realidad-aumentada.md) para arrancar los
tres componentes, abrir la escena y conocer el contrato HTTP.

## Inicio

Ejecuta **start.bat** y abre **http://127.0.0.1:8000**.
La primera preparación requiere Internet, Node.js 20.19+ o 22.12+ y uv
(o un entorno `.venv` creado con Python 3.12). Se ha instalado Python 3.12
en un entorno aislado para evitar incompatibilidades con Python 3.14.
El servidor escucha únicamente en la interfaz local. Ctrl+C lo detiene.
`backend/requirements-lock.txt` y `frontend/package-lock.json` fijan las versiones
instaladas. `start.bat` usa esas versiones; `requirements.txt` declara los rangos
compatibles para actualizaciones futuras.

Preparación manual desde la raíz:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r backend\requirements.txt
cd frontend
npm ci
npm run build
cd ..
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Para modificar el frontend, ejecuta `npm run dev` en `frontend` y abre la URL
de Vite. Su proxy REST/WebSocket usa el backend en el puerto 8000.
Después de modificar código para uso con start.bat, vuelve a compilar con
`npm run build`. Reinicia el backend si cambia su código, catálogo o pesos.

## Probar sin modelo: simulación explícita

1. En Streamlit, selecciona **Simulación** y **Cargar pedido de ejemplo**.
2. Revisa la secuencia y marca la casilla de revisión del pedido.
3. Inicia el análisis: se comprueban automáticamente las cantidades de cada producto, sin confirmar pasos.
4. Inicia la verificación. Se generan 24 pasos durante unos 15 segundos:
   DAMM, TURIA, retirada de TURIA, resto de DAMM, TURIA y CACAOLAT.
5. Observa las colocaciones y la retirada; al final hay dos cajas de cada producto.
6. Descarga los informes y el vídeo AVI, marcado permanentemente como simulación.

La simulación ignora cualquier vídeo cargado y no dibuja detecciones inventadas.
Utiliza un fondo neutro y eventos controlados; no prueba la capacidad del detector.
No hace falta confirmar productos ni respetar su orden de colocación.
La secuencia simulada no se adapta a pedidos distintos del ejemplo: sirve también
para observar las discrepancias que genera el verificador.

## Análisis real

1. El perfil YOLO26s de campaña está activo por defecto. En Configuración, pulsa **Comprobar detección** para consultar su versión y disponibilidad.
2. Centraliza las clases y SKU reales en `backend/app/config/products.json`.
   Los códigos incluidos son ejemplos. La tarea debe ser `detect` y los nombres e
   índices de las clases deben coincidir exactamente con el catálogo (sin distinguir
   mayúsculas). El backend rechaza pesos ausentes o incompatibles.
3. Carga un vídeo y un pedido. Formatos de pedido: JSON, CSV, XLSX y TXT delimitado
   por coma, punto y coma o tabulador, con cabecera. JSON conserva `order_id`;
   los formatos tabulares usan el nombre del archivo como identificador.
4. Comprueba el pedido extraído. Usa **Definir región** y pulsa los vértices, en
   orden, sobre el primer fotograma para abarcar la superficie y la altura de carga.
   Guarda un polígono convexo de al menos tres puntos. Incluye las cajas apiladas.
5. Inicia el análisis. Puedes pausarlo o detenerlo; no debes confirmar cantidades.
   La ubicación mostrada procede del pedido, no se observa mediante la cámara.
6. El fin natural del vídeo finaliza la verificación. **Detener** conserva un
   resultado parcial; después puedes declarar **Finalizar pedido** explícitamente.
   **Reiniciar** abre una nueva sesión con los archivos y parámetros seleccionados.

Los campos del pedido son `sequence`, `picking_location`, `sku`, `product`,
`quantity`. Las secuencias deben ser únicas y crecientes; nunca se reordenan.
Las cantidades deben ser enteros positivos. Se rechazan SKU desconocidos y nombres
de producto incompatibles. Ver `examples/order.json` y `examples/order.csv`.
No se admite PDF arbitrario ni `.xls` antiguo: exporta a JSON, CSV o XLSX.

## Cómo funciona

- `orders.py`: normaliza y valida todos los pedidos mediante Pydantic.
- `detection.py`: carga el modelo propio y llama `model.track(...,
  tracker='bytetrack.yaml', persist=True)` sobre fotogramas consecutivos. Cada sesión
  crea su propio detector y no arrastra identidades de otros vídeos.
- `counting.py`: máquina de estados con coordenadas normalizadas, contacto inferior
  o solapamiento del bounding box con el polígono, voto temporal de clase,
  estabilidad espacial y tiempo/fotogramas mínimos. Los estados son `outside`,
  `approaching`, `pending`, `deposited`, `moving`, `occluded`, `removed`.
- Una colocación requiere estabilidad dentro de la región. Una retirada requiere
  observaciones consecutivas fuera de ella durante el intervalo configurado.
  Una desaparición conserva inventario y, si se prolonga, genera revisión.
- La reconciliación espacial intenta unir cambios de ID de la misma clase, próximos
  en tiempo y posición. Las alternativas ambiguas suspenden el nuevo conteo y
  solicitan revisión. No es una identificación visual/ReID de cada caja.
- `verification.py`: la aplicación valida automáticamente los totales por producto, en cualquier orden de colocación. Una retirada descuenta esa identidad. Las líneas repetidas del mismo SKU reparten el total sin duplicarlo; esto no verifica de qué ubicación física procede cada caja. El modo secuencial anterior queda únicamente en la lógica interna y sus pruebas.
- No hay faltantes hasta finalizar. Los excesos y referencias
  incorrectas se avisan al confirmarse la colocación. Las alertas se deduplican,
  actualizan y mantienen en el historial después de su resolución.
- **Marcar revisión manual** resuelve una alerta de incertidumbre/retirada y deja
  rastro de la decisión humana; no modifica ni certifica el inventario.
- `processing.py`: worker de procesamiento separado del servidor, comandos
  serializados y último fotograma por WebSocket. Se envían hasta unas 6,7
  actualizaciones por segundo; el vídeo exportado contiene todos los fotogramas.
  Los controles se aplican entre inferencias, por lo que su latencia depende del modelo.
- `main.py`: REST, cargas, configuración, control, WebSocket y exportaciones.
- `frontend/src`: interfaz en español y dos progresos independientes.

Los parámetros de conteo se configuran en `backend/app/config/counting.json` o,
para la siguiente sesión, en el panel **Configuración**. La región se configura
por vídeo. Los informes JSON incluyen estado, inventario, eventos, alertas,
tiempos y el modo real/simulado. CSV resume cantidades acumuladas por SKU.
Los resultados se guardan en `outputs/<id>/`; los originales cargados se copian a
`outputs/uploads`. El vídeo anotado se exporta a AVI/MJPEG, reproducible en VLC.
No se requiere FFmpeg. Los informes guardados sobreviven al reinicio, pero las
sesiones y enlaces API activos son temporales y viven en memoria.

## Límites de esta primera versión

No se puede asegurar un conteo industrial con una sola vista: oclusiones completas,
cajas idénticas, movimientos fuera de cámara e identidades que reaparecen en otra
posición pueden causar errores. La reconciliación conserva candidatos ambiguos y
emite revisión, pero no resuelve todos los cambios de ID. La ROI debe cubrir toda
la zona de carga; una recolocación prolongada fuera de una ROI mal definida puede
parecer una retirada. Las cajas ya presentes al inicio se cuentan cuando se
estabilizan y se atribuyen a la recogida activa: inicia con palé vacío para verificar
la secuencia completa. No hay corrección manual de identidades/inventario todavía.

El resultado final puede ser **Correcto**, **Incorrecto** o **Pendiente de revisión**.
Describe la estimación del sistema y sus eventos, no una certificación del palé real.
La aplicación compara las cantidades automáticamente al terminar. No verifica el orden de carga. Los avisos por seguimiento incierto no se suman al contador de errores de cantidad/producto.

El prototipo procesa una sesión simultánea y admite vídeos hasta 4K y 2 GB.
Guarda el registro en memoria durante cada sesión; para vídeos muy largos habría
que paginar eventos e introducir almacenamiento persistente. No tiene autenticación
ni está preparado para exponerse en red. Los pedidos tienen un máximo de 2 MB.
La instalación actual de PyTorch usa CPU; se seleccionará CUDA automáticamente
cuando `torch.cuda.is_available()` sea verdadero. Para GPU, instala el wheel de
PyTorch apropiado a los controladores según su selector oficial.

## Entrenamiento v1 ejecutado y ampliación

Se entrenó YOLO11n localmente en CPU: 24 épocas (~9 minutos), mejor checkpoint
en la época 12. De 339 imágenes originales, se aprobaron 162 (445 cajas y cuatro
negativos) y se excluyeron 177 dudosas. Las anotaciones fueron revisadas por un
agente visual; no constituyen una auditoría humana independiente. División agrupada:
112 entrenamiento, 25 validación y 25 test. Se conservan originales y hashes.

Test sintético, confianza 0,5 e IoU de emparejamiento 0,5: precisión micro **90,6 %**,
recall **98,3 %**, F1 **94,3 %** (58 aciertos, 6 falsos positivos, 1 omisión).
mAP50 **99,3 %** y mAP50-95 **75,7 %** son métricas del barrido de confianza.
El test no contiene negativos y no demuestra generalización ni conteo industrial.

- [Ficha y resultados](models/MODEL_CARD_V1.md).
- [Procedimiento para añadir imágenes y entrenar/activar v2](training/README.md).
- [Anotaciones dudosas excluidas](annotations/v1/review_queue.html).
- [Métricas completas](outputs/evaluation_v1_test/metrics.json).

La aplicación utiliza `models/active.json`, comprueba las clases y registra versión,
resolución y SHA-256 en cada informe. La prueba de integración ejecutó YOLO y
ByteTrack sobre 60 repeticiones de una imagen de test: contó una caja una sola vez
y exportó el vídeo anotado. Es una prueba técnica, no una evaluación con vídeo real.
Consulta las licencias de Ultralytics y los pesos antes de una distribución futura.

## Evaluar el conteo con verdad de referencia

Prepara eventos anotados manualmente por vídeo, con `kind` (`placed`/`removed`),
`sku`, `time` (segundos) y alertas esperadas (`kind`, `sku`, `time`). Un archivo
de ejemplo del formato está en `examples/counting_truth.json`; sus valores son
un ejercicio controlado, no resultados de un vídeo real.

```powershell
.venv\Scripts\python.exe training\evaluate_counting.py --truth mi_video_truth.json --report outputs\ID\report.json --tolerance 1
```

El evaluador empareja eventos por SKU/tipo/tiempo sin reutilizar coincidencias y
reporta error final por SKU, error absoluto, colocaciones/retiradas perdidas,
eventos extra, posibles dobles conteos y falsas alertas. Revisa también la cronología:
un error final cero puede ocultar errores opuestos durante el proceso.

## Pruebas

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Las pruebas cubren pedidos correctos, referencia incorrecta, exceso, faltantes al
confirmar, cantidades pendientes, retiradas, correcciones, recolocación, oclusiones,
dobles conteos, cambios de ID, SKU en varias líneas, finalización con discrepancias
y estados inciertos. También validan archivos, ROI y el protocolo de procesamiento.
Los fixtures son controlados: no demuestran detección de los productos reales.

Referencias oficiales de la integración:
- [Ultralytics Tracking / ByteTrack](https://docs.ultralytics.com/modes/track/)
- [Entrenamiento](https://docs.ultralytics.com/modes/train/)
- [Validación](https://docs.ultralytics.com/modes/val/)
- [Instalación de PyTorch](https://pytorch.org/get-started/locally/)

## Diagnóstico del vídeo de carga (24/11/2026)

Se reprodujo el vídeo original de 240 fotogramas con la región del informe
2d10e1bc97454abfb21e1fcd9af30fa5. El contador reiniciaba la confirmación ante
cualquier detección inferior a 0,5: la primera CACAOLAT nunca completaba los
0,6 segundos seguidos. Ahora admite interrupciones de hasta 0,15 s sin perder
el progreso, conserva el mínimo de observaciones válidas y reinicia ante una
interrupción mayor. Nunca genera colocaciones a partir de fotogramas ausentes.
La validación ya no depende de confirmar manualmente ni del orden de colocación.
Los avisos de cajas tapadas conservan el inventario y siguen requiriendo revisión;
no se ocultan ni se presentan como errores confirmados de cantidad/producto.
Las trazas y comparaciones están en outputs/diagnosis_loading.

Resultado comprobado de la corrección: vídeo original completo, misma ROI, modelo
v1 y resolución 512, 2 DAMM + 2 TURIA + 2 CACAOLAT, seis colocaciones y ninguna
retirada, cero errores de producto/cantidad y tres avisos por cajas tapadas.
Las tres filas muestran 2/2. El resultado global conserva «Pendiente de revisión»
por esos avisos; «Cantidades correctas» se informa por separado, sin certificar
visualmente las cajas ocultas. 49 pruebas automatizadas superadas. Ver
outputs/diagnosis_loading/fixed_report.json y DIAGNOSTICO.md.


El caso recortado posterior requirió contrastar detecciones débiles a otra escala;
los pesos siguen siendo v1. No se redujo el umbral ni se completaron cantidades a
partir del pedido. La política y su coste observado (un falso positivo adicional
en el control sintético ya consultado y más CPU) se documentan en
outputs/diagnosis_cropped/DIAGNOSTICO.md. No garantiza robustez ante cualquier recorte.


## Refinamiento histórico del contador con YOLO11n

El comportamiento de aquella etapa está descrito en [outputs/refinement_v2/README.md](outputs/refinement_v2/README.md),
que sustituye los resultados de las etapas anteriores. El sistema registra
colocaciones persistentes y explica oclusiones por cajas posteriores visibles;
solo una desaparición sin explicación solicita revisión. Original y recortado
se probaron desde la web: seis colocaciones, cero dobles conteos, cantidades 2/2/2,
resultado Correcto y cero avisos. Hay 67 pruebas automatizadas superadas.
Se entrenó y evaluó un candidato adicional pero no se activó: mejoraba las imágenes
sintéticas y empeoraba los eventos de vídeo. En esa etapa seguía activo `best_v1.pt`. No hay más
escenas independientes disponibles y no se afirma fiabilidad industrial general.


## Métricas del modelo en la web

La web muestra la evaluación publicada en `models/metrics/latest.json` y permite
consultar informes históricos identificados por su modelo. La evaluación activa de
YOLO26s del 7 de diciembre de 2026 procesó 25 imágenes sintéticas y 59 cajas.
A confianza 0,25 e IoU de emparejamiento 0,50 obtuvo **59 TP, 1 FP, 0 FN**,
F1 **0,9916**. mAP50 **0,9950** y mAP50–95 **0,7012** se calcularon desde
el umbral del detector, 0,10. Estas cifras miden detección antes de ByteTrack.
La validación de seguimiento, conteo y pedido utiliza eventos de vídeo y se consulta por separado.

La API comprueba pesos, parámetros y huella del pipeline antes de marcar una
evaluación como vigente. Para repetir el test de detección con el perfil
configurado, usa un destino nuevo.

```powershell
.venv\Scripts\python.exe training\evaluate_runtime.py --data outputs/v2/datasets/comparison_original/data.yaml --output outputs/v2/evaluations/NUEVO_TEST --publish
```

El conjunto sintético ya se consultó durante el desarrollo. La prueba independiente
con cámara real queda pendiente. Los resultados históricos de YOLO11n siguen en
`models/metrics/history/`. Las investigaciones para el capítulo 4 están en [docs/report](docs/report/).

## Historial de entrenamientos y evaluaciones

La web ofrece únicamente carga y análisis de vídeo: se retiró el selector de
análisis/simulación y la ayuda correspondiente. Los eventos simulados internos
siguen siendo fixtures de pruebas; no son un modo seleccionable en la web.

La web consulta el registro de entrenamientos y evaluaciones de
`models/metrics/index.json`. `history/` conserva los informes anteriores y
`latest.json` indica el último test publicado.
El selector y el botón de descarga consultan el registro elegido, sin cambiar pesos.

Los registros antiguos sin hora de evaluación usan la fecha del archivo y lo indican.
La fecha del entrenamiento recuperado es la del checkpoint de la mejor época;
no se inventan inicios no registrados. Las métricas no calculadas aparecen como «—».
Se muestran tamaños train/val/test, épocas realizadas/máximas, mejor época, ajustes
y motivo de no activación del candidato. Los protocolos AP de los ensayos difieren.

training/train.py registra nuevas ejecuciones completas. evaluate_runtime.py
--publish añade la nueva evaluación al historial y actualiza latest.json sin borrar
las anteriores. Las fechas de las nuevas ejecuciones se registran explícitamente.
