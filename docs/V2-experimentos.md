# DAMM RAIA V2 · Registro experimental

## Preservación y entorno

- V1 estable: `C:\Users\monde\VSCodeProjects\Proyecto DAMM RA+IA`. Conserva su ruta porque existen referencias absolutas históricas en configuraciones y resultados. La V2 es una copia independiente en `Proyecto DAMM RAIA V2 YOLO26m`.
- Robocopy copió 40.138 archivos (4.945.528.329 bytes). La pasada de comparación posterior devolvió 0 diferencias antes de editar la V2. La copia no contiene puntos de reanálisis.
- Windows, Ryzen 7 5800H (8 núcleos, 16 hilos), 15,36 GiB de RAM física visible y Radeon integrada (Windows informa 512 MiB dedicados). El entorno usa Python 3.12.13, Ultralytics 8.4.218 y PyTorch 2.15.0+cpu. El entrenamiento es por CPU. Las ejecuciones experimentales limitan PyTorch a tres hilos y usan batch 2.
- Pesos preentrenados de detección procedentes del [release oficial de Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.4.0). SHA-256 de `yolo26m.pt`: `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`.
- ImageGen: cero generaciones. Los límites de Codex disponibles no exponen un contador de imágenes. La ayuda de OpenAI no confirma 200 imágenes por 24 horas ni que las cuotas estén compartidas entre superficies.

## Auditoría y partición

339 PNG originales legibles. La V1 aprobó 162 imágenes y dejó 177 pendientes sin TXT. Entre las aprobadas hay cuatro negativos con TXT vacío y 445 instancias: DAMM 166, TURIA 144, CACAOLAT 135. Los 162 pares de hashes imagen–etiqueta coinciden con el manifiesto original. En la V2 se revisaron y aceptaron manualmente 25 nuevas imágenes. Cuatro casos revisados quedaron en cuarentena y otras 148 imágenes conservan su condición de pendientes. Hay seis pares de duplicados exactos en el conjunto bruto. Ningún par exacto ni grupo registrado cruza las particiones originales. La revisión de similitud perceptual heredada usa dHash ≤6 o pHash ≤8. La trazabilidad por imagen se guarda en `outputs/v2/audit/inventory.csv`.

| Conjunto | Train | Validación | Test | Uso |
|---|---:|---:|---:|---|
| Original | 112 | 25 | 25 | Referencia histórica, con YAML aislado y originales congelados |
| Piloto | 12 | 6 | 0 | Medición de recursos e integración del entrenamiento |
| Ampliado base | 224 | 25 | 0 | 112 originales de train más 112 derivados |
| Ampliado con recuperaciones | 241 | 25 | 0 | Añade 17 PNG revisados manualmente |
| Prueba difícil | 0 | 0 | 8 | Imágenes sintéticas recuperadas, grupos reservados, 1 negativo |

Los aumentos respetan las geometrías originales. Se aplicó una sola variante por imagen de train, con iluminación y temperatura de color, reducción y compresión de vídeo o desenfoque suave. Las 112 variantes comparten grupo y etiqueta con su imagen madre. Sus archivos PNG, semillas, hashes y la transformación están documentados en el manifiesto. En la recuperación manual se marcó la parte visible identificable de cada caja de forma consistente. Las muestras dudosas siguen en cuarentena. Consulta `outputs/v2/audit/manual_review.json`, `manual_labels`, `manual_previews` y `augmentation_samples.jpg`.

El test difícil es exploratorio por tamaño y procede del corpus sintético de origen. Es distinto en imágenes y grupos de los utilizados para entrenar. Los vídeos que ya se usaron en V1 para diagnóstico son material de regresión histórica. No se usaron fotogramas de esos vídeos para entrenar. Ninguna variante de validación o test se destina a entrenamiento. La meta 800–1.200 exige más escenas originales y revisión de etiquetas. Los derivados no equivalen a escenas adicionales.

## Reproducción

Los YAML de `outputs/v2/datasets` apuntan a la V2. Si se mueve el proyecto, se deben regenerar con `training/prepare_v2.py` en una salida nueva o ajustar únicamente sus rutas. El YAML histórico de `outputs/dataset_v1` contiene una ruta de una instalación anterior y queda conservado como parte de la copia.

```powershell
$env:YOLO_CONFIG_DIR = Join-Path $PWD 'outputs/v2/ultralytics'
.venv\Scripts\python.exe training/train.py --data outputs/v2/datasets/pilot/data.yaml --base yolo26m.pt --device cpu --epochs 1 --batch 2 --imgsz 320 --threads 3 --project outputs/v2/experiments --name yolo26m-pilot
.venv\Scripts\python.exe training/train.py --data outputs/v2/datasets/original_trainval/data.yaml --base yolo26m.pt --device cpu --epochs 6 --batch 2 --imgsz 320 --threads 3 --project outputs/v2/experiments --name yolo26m-original
.\training\run_v2_experiments.ps1
```

El script ejecuta YOLO11n y YOLO26m con el ampliado, añade un control YOLO11n entrenado con el set original y evalúa los cinco checkpoints sobre la misma validación y los dos tests a 320. Las configuraciones, checkpoints, métricas y curvas quedan en carpetas separadas. El checkpoint original histórico de YOLO11n se mantiene como referencia de producción. Compararlo con entrenamientos cortos a 320 no aísla completamente el efecto de arquitectura o dataset, porque difieren el presupuesto histórico y la resolución de entrenamiento.

## Ejecutar la aplicación

Desde la raíz V2, en tres consolas distintas:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8001
```

```powershell
$env:DAMM_API = 'http://127.0.0.1:8001'
.venv\Scripts\python.exe -m streamlit run streamlit_app/app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true --browser.gatherUsageStats false
```

```powershell
.\outputs\unity-windows\PalletVision.exe -dammServer http://127.0.0.1:8001
```

React está en el puerto 8001 y Streamlit en el 8502. Para probar un perfil experimental en el backend, define `DAMM_MODEL_PROFILE` antes de arrancarlo. Se resuelve en `models/profiles/<perfil>.json` con pesos dentro de `models`. Cada perfil puede declarar `imgsz`, `multiscale` y `min_confidence`. Sin perfil se usa `models/active.json`. Unity recibe el mismo contrato HTTP a través de la URL indicada.
## Primer candidato YOLO26m

El piloto CPU completó una época sobre 12+6 imágenes. El entrenamiento con el
dataset original completó seis épocas, con 310,8 segundos de entrenamiento
registrados en CSV. El mejor checkpoint obtuvo mAP50–95 aproximado de 0,654
en validación del entrenador. Estas cifras son de validación, no del test
reservado.

El barrido en validación del mismo checkpoint alcanzó F1 0,874 a 320 px y
confianza 0,25 frente a 0,863 a 320 px y confianza 0,50. A 416 y 512 el mejor
F1 medido fue 0,814 y 0,720. Resolución y confianza se examinan solo en
validación mediante training/tune_v2_inference.py. El umbral operativo del
conteo necesita además una prueba de vídeo y alertas.

La prueba HTTP de 190 fotogramas usó 320 px, confianza 0,50 y dos escalas.
Procesó el archivo y entregó JPEG y marcas sincronizadas. Streamlit leyó
la sesión y Unity recibió el último fotograma con una marca. La caja DAMM
del pedido no quedó contada, aunque sí aparece en el inventario de la
referencia V1 de ese clip. El modo de la API fue real (inferencia sobre
archivo, no fixture); esto no acredita procedencia industrial del vídeo.
El candidato sigue bajo un perfil experimental y models/active.json se
conserva con YOLO11n.

Salidas: outputs/v2/system/yolo26m-original.json y unity.log.

Las 148 pendientes tienen propuestas y hojas de contacto en `outputs/v2/audit/pending_prelabels`. Son preetiquetas de YOLO11n a confianza 0,25 para revisión; permanecen fuera de train, validación y test.

## Auditoría visual de propuestas pendientes

Se revisaron las 13 hojas de contacto como cribado, manteniendo las
propuestas fuera de los splits. Es necesario mirar la resolución original
antes de aprobar una etiqueta. En stacks densos aparecen cajas fusionadas y
filas omitidas (pendientes 01, 02, 06, 08, 09). Hay falsos TURIA sobre
horquillas, estanterías, film y suelo (01, 04, 05, 06, 13). También hay
predicciones TURIA sobre cajas rojas DAMM (01, 03, 06, 10, 12, 13).
El par agent05_occlusion_0033 / realistic_039 es uno de los duplicados
exactos del corpus y no sirve como evidencia de dos escenas independientes.
Esta revisión es el motivo para no incluir todas las preetiquetas
automáticamente.

La siguiente iteración tiene 12 PNG adicionales anotados manualmente
(91 cajas) en outputs/v2/audit/next_iteration. Los TXT y las
previsualizaciones quedan separados del corpus congelado de la comparación.

## Iteración de refinamiento

El conjunto refinado añade 12 imágenes revisadas (91 cajas) al train del ampliado
para quedar en 253 imágenes de entrenamiento y 25 de validación.
No cambia ninguno de los dos conjuntos de test. Los grupos de las 12 imágenes
se contrastaron con el manifiesto original, los dos holdouts y el ampliado
antes de crear la copia refinada.

La iteración se inicia desde el mejor checkpoint del ampliado. Se ensayan dos
épocas con tasa de aprendizaje 0,00025, congelación de los primeros 10 bloques,
sin mosaico y sin caché RAM. La motivación es incorporar más apilamientos y
oclusiones corregidos a mano sin volver a entrenar todos los pesos a una tasa
alta. Primero se mide validación. Los tests se usan para la comparación final.
Comandos: training/extend_v2.py y training/run_v2_refinement.ps1.

## Resultados comparables y decisión de activación

El informe calculado a partir de los JSON de cada ejecución está en
[outputs/v2/comparativa.md](../outputs/v2/comparativa.md). En el test
original sintético de 25 imágenes, con un protocolo común de 320 px,
confianza 0,50 e IoU de emparejamiento 0,50, YOLO11n histórico obtuvo
F1 0,959 y YOLO26m ampliado 0,941. En el conjunto difícil de ocho imágenes
reservadas, los F1 fueron 0,478 y 0,734. YOLO11n ampliado obtuvo 0,723
en el mismo conjunto difícil, por lo que la ampliación de datos explica
parte de la mejora. La comparación corta controlada comienza en los pesos
preentrenados de cada arquitectura y mantiene presupuesto de seis épocas.

En el vídeo de regresión simulado, YOLO11n clasificó los seis eventos
y verificó el pedido. YOLO26m ampliado omitió dos eventos tanto con
multiescala como con escala única. Desactivar la segunda escala elevó
el rendimiento medido de 5,17 a 12,90 FPS y redujo la memoria de 895 a
647 MiB, con el mismo recuento en este clip. La referencia obtuvo 13,02 FPS
y 522 MiB. Por tanto, el nuevo modelo no se activa por defecto en estos
perfiles. No se dispone todavía de un test industrial independiente.

El perfil YOLO26s ensaya una alternativa más ligera en un presupuesto
exploratorio de tres épocas. La comparación de vídeo se ejecuta en serie
para que el entrenamiento no altere las latencias medidas.

La opción experimental ampliada se carga con
`$env:DAMM_MODEL_PROFILE = 'yolo26m-expanded'` antes de iniciar FastAPI.
Usa 320 px, confianza mínima de conteo 0,35 y una sola escala. El perfil
`yolo26m-original` reproduce la primera prueba HTTP de referencia de la V2,
con 320 px, dos escalas y confianza 0,50. Cada perfil usa sus propios pesos.
`start.bat` de la V2 se sirve en el puerto 8001.

La variante refinada elevó el F1 del conjunto difícil a 0,771 y alcanzó
0,933 en el test original. En el vídeo de regresión, a escala única y
umbral 0,35, obtuvo 10,31 FPS y cinco de seis colocaciones, con un
CACAOLAT de menos. El piloto YOLO26s alcanzó 18,55 FPS y los seis eventos
de referencia, más una colocación adicional. Su F1 en test difícil fue
0,551. Por el momento el perfil predeterminado sigue siendo YOLO11n.
Los perfiles yolo26m-refined y yolo26s-speed permiten reproducir los
candidatos sin alterar la referencia.

Entre ambas iteraciones se revisaron y etiquetaron manualmente 37 PNG
originales. La partición refinada reúne 311 archivos de imagen:
253 train, 25 val, 25 test original y 8 test difícil. Son 199 imágenes
fuente y 112 derivados de train. El objetivo de 800–1.200 imágenes
pendiente requiere más escenas variadas y correctamente etiquetadas.

## Verificación de aplicación

- 83 pruebas Python superadas en V2. Uno de los tests comprueba la selección
  aislada de perfiles y la desactivación de la segunda escala.
- React compiló en V2. FastAPI sirvió el frontend y el perfil refinado en 8001.
- Streamlit leyó el estado final, las líneas, incidencias y eventos de la sesión
  refinada contra el servidor aislado.
- El smoke HTTP refinado procesó 240 fotogramas, recibió 147 actualizaciones
  ordenadas y observó los tres estados de marcas (correct, excess, unexpected).
  También comprobó las cuatro descargas. El inventario final fue 2 DAMM,
  2 TURIA y 1 CACAOLAT. En el otro clip de 190 fotogramas el refinado volvió a
  omitir DAMM. La comparación protege la referencia frente a esas regresiones.

- Unity 6000.6.11f1: la compilación inicial desde la caché copiada
  produjo un componente ausente en ejecución. Se apartó la caché
  heredada, se regeneró la escena desde el script de configuración y
  se recompiló. El reproductor arrancó con su URL V2 por defecto y
  recibió correctamente el fotograma 240 y su marca. Pruebas registradas
  en outputs/v2/system/unity-clean-build.log y unity-refined.log.

## Siguiente lote de imágenes

Objetivo aproximado: 150 PNG aceptados en V2. Todas las escenas deben partir
del encuadre del toro: cámara elevada mirando hacia delante y abajo, con el
palé delante y proporciones coherentes. Usar como referencias las cajas DAMM,
TURIA y CACAOLAT del corpus y de los vídeos existentes. La ilegibilidad del
logo debe venir del ángulo, las sombras, la oclusión o la calidad del vídeo.

| Caso principal | Objetivo |
|---|---:|
| Apilamiento, oclusión parcial, manos y brazos | 40 |
| Iluminación desigual, sombras, reflejos y dominantes | 30 |
| Desenfoque de movimiento y calidad de vídeo baja | 25 |
| Orientaciones, recortes y caras con logotipo poco visible | 25 |
| Palés vacíos, horquillas, estanterías y embalajes ajenos | 20 |
| Escenas de control con visibilidad clara y diferentes combinaciones | 10 |

Cada escena se asigna a un grupo antes de dividir el lote. Las variantes
heredan el grupo y la partición de su imagen madre. Por cada PNG se revisan
las instancias visibles, se valida el TXT YOLO, se genera una previsualización
y se conserva la procedencia. Un negativo confirmado lleva TXT vacío.
Los dos tests ya reservados quedan congelados. La siguiente comparación
debe incluir conteo y retirada en vídeo, además de las métricas de imagen.

El objetivo describe imágenes aceptadas para el dataset, no un número de
llamadas. El presupuesto de ImageGen sigue condicionado a poder respetar
la reserva de 20 generaciones disponibles. La revisión de material original
y los aumentos locales pueden avanzar sin usar esa cuota.

### Lote +150 generado

Disponible en outputs/v2/datasets/trainval_plus150 con data.yaml, manifest
del lote, 10 hojas de control y 150 pares PNG/TXT. Los 150 derivados
proceden de 101 imágenes revisadas por perspectiva. Incluyen 20 negativos
y 623 cajas (219 DAMM, 192 TURIA y 212 CACAOLAT). El conjunto resultante
tiene 403 imágenes de entrenamiento y 25 de validacion. Se comprobaron
los hashes de ambos tests reservados y se mantuvo su separación por grupo.
Se revisaron las fuentes visuales y se inspeccionó una muestra del resultado.
No se ha medido aún el efecto del lote mediante otro entrenamiento.

Generador: training/generate_plus150.py.
Paquete del lote: outputs/v2/datasets/lote-150-png-yolo.zip.

## Entrenamiento con el lote +150

Se continuó desde YOLO26m refinado con el train de 403 imágenes y 25 de
validación. Se ejecutaron 3 épocas en CPU a 320 px, batch 2, tres hilos,
LR inicial 0,00015, primeros 10 bloques congelados y mosaico desactivado.
El mejor checkpoint por validación fue la época 1. mAP50–95 del entrenador
por época: 0,660, 0,596 y 0,594. Se conserva best.pt y last.pt.

Los resultados comparables están en outputs/v2/comparativa.md.
En el protocolo común el F1 subió de 0,944 a 0,956 en validación y de
0,771 a 0,800 en el test difícil. En el test original bajó de 0,933
a 0,918, aunque el mAP50–95 pasó de 0,647 a 0,693. Los falsos positivos
del test original pasaron de 5 a 7 y los falsos negativos quedaron en 3.

En validación se preseleccionaron los umbrales 0,35 y 0,50 a 320 px.
En la regresión histórica a 0,35 se contó un DAMM de más. Activar la
segunda escala redujo el rendimiento de 10,68 a 4,44 FPS y no corrigió
el conteo. A 0,50 y una sola escala terminó con 2 DAMM, 2 TURIA y
2 CACAOLAT a 11,26 FPS. El segundo TURIA se confirmó en 9,62 s,
2,62 s después de su referencia temporal aproximada. Quedó fuera de los
1,5 s de tolerancia y se contabilizó como una omisión y un evento extra
en el emparejamiento, pese a que el inventario final coincide. El pedido
quedó «Pendiente de revisión». Los resultados de vídeo no prueban
fiabilidad industrial.

Perfil experimental: yolo26m-plus150 (320 px, confianza 0,50,
una escala). El perfil predeterminado permanece en YOLO11n.

La segunda continuación, yolo26m-plus150-conservative, ejecutó una época
sobre el mismo dataset desde best.pt del +150. Redujo LR a 0,00006 y redujo
las variaciones HSV y geométricas. No superó la validación del +150:
hubo 7 falsos negativos frente a 5 y bajó el mAP50–95. El checkpoint y
su configuración se archivaron. No se volvió a consultar el test para
esta variante. El análisis del vídeo señala el reconocimiento temprano
de TURIA durante la colocación como caso prioritario para nuevas escenas.

## Diagnóstico de la segunda TURIA y ablation de resolución

La traza por fotograma (outputs/v2/diagnosis-turia) muestra que el
YOLO26m +150 a 320 px conserva el ID de seguimiento de la segunda TURIA.
Tras apoyarse, cambia el borde inferior de su recuadro y a menudo abarca
parte de la caja inferior. Las variaciones reinician la estabilidad.
El YOLO11n de referencia mantiene el borde inferior cerca de 0,56 de
la altura. No se modificaron ByteTrack, la ROI, el contador ni las
tolerancias del evaluador.

Con el mismo checkpoint +150, una sola escala y umbral 0,50, a 416 px
la segunda TURIA se confirma a 7,58 s, frente a 9,62 s a 320 px y una
referencia aproximada de 7,00 s. A 416 px hubo 6 de 6 colocaciones
emparejadas, sin extras ni falsas alertas. La velocidad cayó de
11,26 a 7,23 FPS en el vídeo de diagnóstico. El F1 original subió de
0,918 a 0,951 y el difícil de 0,800 a 0,864; en el original mAP50–95
bajó de 0,693 a 0,685. Las cifras de imagen se calcularon con el
mismo protocolo y los mismos archivos reservados. El vídeo de
diagnóstico ya ha sido usado en el desarrollo.

El ajuste focalizado se entrenó una época a 416 px desde +150 con 79
imágenes revisadas (28 escenas con TURIA y al menos tres cajas
priorizadas), 25 de validacion, tasa 0,00005 y los primeros 10 bloques
congelados. Su mejor punto de validación fue 320 px y confianza 0,35
(F1 0,969, frente a 0,963 de +150 al mismo punto). La diferencia es
pequeña y la prueba de vídeo comprueba si se traslada al conteo.

La mejora a 416 px no se generalizó al segundo vídeo de diagnóstico.
A 320 y 416 px, el candidato asignó dos pistas a la primera TURIA:
una al frente y otra a su parte superior. Contó la misma caja a
2,62 s y 3,33 s, cuando todavía no había entrado la segunda. Al final
el total de TURIA puede parecer razonable, pero la cronología
identifica el doble conteo. Las trazas están en
outputs/v2/diagnosis-turia/second-trace-416.json y second-clip-*.json.
YOLO11n no generó el duplicado temprano. El ajuste focalizado, aunque
subió ligeramente el F1 de validación, siguió dando cinco de seis
emparejamientos y dos eventos extra en la primera regresión. Sus
pesos se archivaron sin usar los tests reservados para elegirlos.

El perfil experimental yolo26m-plus150-416 conserva los mismos pesos
que +150, usa 416 px y una escala con confianza 0,50. YOLO11n sigue
como predeterminado. Para continuar, hacen falta muestras etiquetadas
con el contorno completo de una caja cuando se ven por separado la
cara superior y el frente, junto con ejemplos de dos cajas realmente
apiladas. La siguiente prueba temporal debe incluir secuencias
independientes con colocaciones verificables y tiempos anotados.

## Campaña de entrenamiento YOLO26s

Entrenamiento inicial desde yolo26s.pt oficial con el conjunto +150 de
403 imágenes de entrenamiento y las mismas 25 de validacion. Presupuesto
máximo de 24 épocas y paciencia 7. Resolución 416, batch 3, CPU con
tres hilos, AdamW, tasa inicial 0,0007, calentamiento de una época,
mosaico 0,35 que se cierra al final y sin caché RAM. Cronología en
outputs/v2/yolo26s-plus150-main.log.

Se preparó, por separado, un train de 409 imágenes para el refinamiento.
Introduce seis escenas recuperadas con 30 cajas anotadas visualmente.
Los recortes excluyen estanterías de fondo con objetos ambiguos.
Los grupos nuevos se comprobaron contra el manifiesto activo y los
conjuntos reservados. Las previsualizaciones están en
outputs/v2/audit/yolo26s-targeted/revision.jpg. Se verificaron los hashes
de los tests. La evaluación incluye una tercera secuencia simulada con
cinco colocaciones anotadas de antemano y su archivo identificado por SHA.
El tercer clip se usa para comprobar la selección y no participa en ella.
No se usó ImageGen.

Reproducción del refinamiento y la evaluación desde el checkpoint
principal: training/run_yolo26s_long_followup.py. El script selecciona
resolución y umbral con validación y dos clips de desarrollo. Después
ejecuta los tests reservados y el tercer clip con la configuración
seleccionada. Se mantienen los errores y los resultados de todos los
candidatos en sus carpetas originales.

### Resultado de la campaña YOLO26s

La primera fase se detuvo por paciencia tras 12 épocas (0,504 h),
con el mejor mAP50–95 interno en época 5 (0,712). El refinamiento
completó 5 épocas adicionales. Se eligió su checkpoint a 416 px,
confianza 0,25 y una escala por el menor error combinado de los
dos vídeos de desarrollo. Contó seis de seis en el primer clip
y evitó el duplicado temprano de TURIA del principal en el segundo.

En el test reservado original y difícil a 416 px, el F1 del candidato
fue 0,983 y 0,894, frente a 0,959 y 0,641 del control YOLO11n a la misma
resolución. En el tercer clip simulado registró las cinco colocaciones
de referencia y una TURIA extra a 7,83 s. A 13,73 FPS fue más rápido
en ese clip que YOLO11n (9,48, con un CACAOLAT omitido) y YOLO26m
(6,38, conteo exacto). Son velocidades del pipeline en el MateBook con
las configuraciones indicadas, no costes directos de arquitectura.

FastAPI verificó el perfil yolo26s-campaign y el umbral 0,25.
Se mantiene YOLO11n por defecto. Ambos conjuntos reservados de imagen
y los clips usados en evaluación quedan excluidos del entrenamiento
de esta campaña. Tabla de métricas y curvas: outputs/v2/yolo26s-campana.md
y outputs/v2/yolo26s-curvas-validacion.png.

## TURIA extra en el tercer clip de la campaña YOLO26s

Rastreo medido con yolo26s-campaign, 416 px, una escala y confianza 0,25.
La TURIA original (identidad de inventario 3) se añadió a 5,29 s. A
7,21 s aparece un recuadro pequeño sobre la parte superior de esa misma
TURIA; ByteTrack le da pista 16 y el contador crea la identidad 7. A
7,33 s se confirma CACAOLAT y el contador marca la TURIA original como
tapada. El fragmento ya tiene identidad propia y se confirma a 7,83 s
tras 16 fotogramas aceptados. La caja real original seguía contada.

Se ensayó una protección únicamente offline en
training/probe_occlusion_fragment.py. Con una caja de otra referencia
tapando a la original, la protección deja en suspenso los recuadros
pequeños contenidos casi por completo en la posición depositada,
cuando no hay evidencia de entrada o movimiento. En el replay del
tercer clip eliminó el evento extra y conservó las cinco colocaciones
de referencia. Los otros dos replays reprodujeron exactamente todos
los eventos con y sin protección (6 y 3 colocaciones). La serie de
pruebas son clips conocidos y la regla se diseñó después de revisar
el tercero. No se ha incorporado al contador de la aplicación.
Las trazas, los replays y la imagen del fotograma 189 están en
outputs/v2/diagnosis-turia. No se cambió el umbral ni se reentrenó
el modelo en esta ronda.
