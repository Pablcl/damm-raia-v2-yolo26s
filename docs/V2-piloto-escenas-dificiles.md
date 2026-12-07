# Piloto YOLO26s con escenas difíciles

El experimento compara el checkpoint `yolo26s-campaign` con dos reentrenamientos a partir de ese mismo checkpoint. El control usa 409 imágenes. La ampliación usa 469. Ambos comparten validación, semilla 42, resolución 416, batch 3, AdamW, tasa inicial 0,00008, las diez primeras capas congeladas, hasta doce épocas y paciencia cuatro.

## Datos

- `outputs/v2/experiments/hard-scenes-pilot/scenes/review.json` registra las doce escenas preparadas con ImageGen y los recuadros revisados. Las hojas `labels-1.jpg` a `labels-3.jpg` muestran sus sesenta variantes con las anotaciones superpuestas.
- `training/prepare_hard_scenes.py` conserva la validación original y registra cada nueva imagen por escena de origen y SHA-256. Las variantes aplican cambios de exposición, movimiento y compresión sin alterar la geometría de los recuadros.
- Las tomas de palé vacío se recortaron por arriba para excluir cajas lejanas de identidad ambigua. Dejarlas sin etiquetar habría enseñado al detector a ignorar formas que pueden pertenecer a las clases objetivo.
- Las cuatro secuencias de desarrollo se componen con otro fondo y capas generadas por separado. Su continuidad geométrica permite probar trayectorias e inventario. La anatomía se mantiene en una pose fija, por lo que la secuencia tiene un acabado de simulación. Todas quedan fuera del entrenamiento.

## Instrucciones de generación

Las escenas fueron generadas con ImageGen integrado. La escena inicial se pidió con el siguiente texto.

> photorealistic-natural. One 16:9 security camera still from the upper mast of a stationary forklift pointed down 45 degrees at a euro pallet on industrial concrete. One red DAMM rigid rectangular crate centered on the pallet, with front and top clearly visible, believable warehouse photo. No other boxes or graphics. Whole pallet in frame. This is training data for recognizing a single object.

Las once restantes compartieron esta plantilla, incluyendo el número y la descripción de la escena.

> Photorealistic natural forklift security camera frame, 16:9 horizontal, high fixed forklift mast camera pointed down 45 degrees at a whole wooden euro pallet on industrial concrete. Scene [number], distinct warehouse flooring and lighting. Show exactly [scenario]. The pallet occupies the middle third of the frame. Realistic rigid returnable beverage crates with vented side walls. No overlaid text or bounding boxes. No other crates in the foreground.

| Escena | Descripción usada |
|---|---|
| 2 | single matte black TURIA plastic crate, front and top clearly visible |
| 3 | single bright yellow CACAOLAT plastic crate, front and top clearly visible |
| 4 | two identical red DAMM crates visibly stacked with an offset of 12 cm, both individually visible |
| 5 | two identical matte black TURIA crates visibly stacked with an offset of 12 cm, both individually visible |
| 6 | two identical yellow CACAOLAT crates visibly stacked with an offset of 12 cm, both individually visible |
| 7 | one red DAMM crate partially obscured at its left by the worker's plain gray sleeve |
| 8 | one matte black TURIA crate partially obscured by a forklift upright, worn logo |
| 9 | one yellow CACAOLAT crate partially obscured at its right by the worker's plain gray sleeve |
| 10 | empty pallet with distant red crates on upper warehouse racks |
| 11 | empty pallet with blurred amber totes far behind and worker at edge |
| 12 | empty pallet with dark rectangular floor markings and black containers far behind |

El fondo adicional de los clips pide una vista fija de horquillas, palé vacío y suelo industrial. El operario es una figura completa en ropa gris vista desde arriba. Las tres capas de cajas piden una caja rígida de cada marca, vista desde arriba y de tres cuartos. Se generaron las cuatro capas con transparencia.

## Seguimiento del piloto

Se preparó una rama que incorpora solo las doce escenas originales. Otra rama incorpora esas doce y seis palés densos de entre cuatro y ocho cajas. Los palés densos incluyen cajas abiertas, vacías y con botellas, marcas mezcladas, distintas alturas y bordes parcialmente ocultos. La revisión de sus 34 recuadros está en `outputs/v2/experiments/hard-scenes-pilot/dense-scenes/labels.jpg`. Ambas ramas usan el mismo entrenamiento y son independientes de la prueba original con 60 imágenes. La selección de la rama adicional se basa en los datos de desarrollo y en las secuencias compuestas.

El diagnóstico de robustez aplica subexposición, desenfoque diagonal y pérdida de resolución sobre las 25 imágenes de validación. Estas variantes son diagnósticas y quedan fuera del entrenamiento. El ensayo de NMS compara la otra rama del mismo checkpoint en desarrollo. Sus valores de IoU son 0,45, 0,55 y 0,70. El resultado del piloto principal usa una escala y la rama habitual.

## Evaluación

`training/run_hard_scenes_pilot.py` reúne métricas del detector, eventos de inventario y medidas de tiempo. En los clips compuestos, los recuadros de referencia proceden de las máscaras visibles de las cajas y se comparan con los recuadros antes y después de ByteTrack. Los pesos candidatos quedan en la carpeta del experimento. La decisión sobre el modelo activo requiere una prueba con vídeo de cámara real.

## Resultados con semilla 42

| Rama | mAP50–95 validación | mAP50–95 original reservado | mAP50–95 difícil reservado |
|---|---:|---:|---:|
| Campaña, congelado | 0,661 | 0,706 | 0,400 |
| Reentrenamiento de control | 0,697 | 0,732 | 0,401 |
| Doce escenas, 60 imágenes | 0,691 | 0,740 | 0,439 |
| Doce escenas originales | 0,705 | 0,743 | 0,403 |
| Dieciocho escenas originales con palés densos | 0,699 | — | — |

La rama de 60 imágenes produjo una tercera detección de TURIA en varios fotogramas de un apilado de dos cajas. La traza de inferencia directa registra tres recuadros a partir del fotograma 125 en las muestras comparadas. La aplicación confirmó un tercer depósito a los 5,75 s. El ensayo con IoU de NMS 0,55 conservó el error. El fallo de esta rama difiere del cambio aislado de ID observado en la oclusión de DAMM, porque hay tres recuadros que llegan al seguimiento en fotogramas con dos cajas físicas.

La rama de doce originales superó el control en validación, mantuvo el recall por referencia en los conjuntos reservados y acertó el inventario final en nueve de diez clips. La excepción sigue siendo la retirada de CACAOLAT del vídeo de Flow, con una unidad que permanece en el inventario en todos los ensayos del piloto. Los cuatro clips compuestos terminaron con el inventario esperado.

El remuestreo pareado de los 24 grupos de validación sitúa la diferencia de mAP50–95 frente al YOLO26s inicial entre +0,020 y +0,067, y frente al reentrenamiento de control entre −0,009 y +0,024, con intervalos percentiles del 95 %. Los intervalos estiman la sensibilidad a las escenas de validación. La repetición con semilla 1337 mide por separado la sensibilidad al entrenamiento.

Con semilla 1337, el control obtuvo 0,696 y la ampliación con doce originales 0,682. Ambos acertaron las cuatro secuencias compuestas. La ampliación obtuvo una diferencia de +0,008 con la primera semilla y −0,014 con la segunda. Por tanto, la contribución de esas imágenes al mAP general aún es incierta.

El perfil experimental `yolo26s-hard-pilot` apunta al checkpoint de la rama de doce originales con semilla 42. FastAPI lo cargó en CPU, procesó los 192 fotogramas del vídeo de la DAMM ocluida y devolvió una DAMM, una colocación y un marcador correcto. `models/active.json` sigue apuntando a YOLO11n.

Como comprobación adicional, `training/compare_temporal_degradation.py` reprodujo los cuatro clips compuestos con dos tipos de degradación. En las ocho variantes con subexposición o baja resolución y compresión, el YOLO26s inicial y el candidato terminaron con inventario correcto, sin omisiones ni eventos de inventario extra. Estos clips comparten las acciones y la geometría de los originales compuestos.
