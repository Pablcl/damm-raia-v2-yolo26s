# 4.5. Mejoras e iteraciones

**Estado actual.** El perfil predeterminado es `yolo26s-campaign` mediante `models/active.json`. Usa su checkpoint de campaña a 416 px, una escala, confianza del detector 0,10, confianza del contador 0,25, rama one-to-many, NMS IoU 0,50 y ByteTrack. YOLO11n corresponde a V1 y se conserva como referencia histórica.

## 3. Mejoras e iteraciones

### 3.1–3.5. Cronología, primera versión, datos, modelos y entrenamiento

| Etapa | Problema o pregunta | Cambio implementado | Evidencia y decisión |
|---|---|---|---|
| **V1 YOLO11n** | Conseguir detección y verificación operativas en CPU | Tres clases. 112 imágenes de entrenamiento, 25 de validación y 25 de test original. Entrada principal 512 y corroboración secundaria a 640 en el perfil activo | Archivo de pesos V1 y evaluación histórica. Fue el predeterminado hasta la activación del perfil de campaña |
| **V2, controles y ampliación** | Explorar si más capacidad y datos difíciles recuperaban cajas omitidas | Comparaciones de YOLO11n y YOLO26m con conjuntos original y ampliado, recuperación de anotaciones y pruebas de localización de apilados | Registros `original`, `expanded`, `refined`, `plus150` y `stack416`. Los cambios de datos y ajustes requieren leer cada pareja de experimentos antes de atribuir un efecto |
| **YOLO26m a 416 y YOLO26s a 320** | Medir el equilibrio entre detección y coste | Candidatos con distinta resolución y capacidad, contrastados en los mismos tests de campaña | YOLO26m a 416 alcanzó 0,432 mAP50–95 en el difícil. El YOLO26s de velocidad quedó en 0,304 y recuperó 19 de 48 objetos a punto fijo |
| **YOLO26s principal** | Ajustar un candidato *small* con el dataset `trainval_plus150` | Transferencia COCO, 403 imágenes, 416 px, red entrenable y Mosaic 0,35 | Mejor mAP50–95 de entrenador 0,71232 en época 5. Final en época 12 por paciencia |
| **YOLO26s refinado** | Mejorar el comportamiento de desarrollo, incluido el doble TURIA transitorio | 409 imágenes, pesos de `main`, congelación de módulos 0–9, LR bajo, Mosaic desactivado | mAP50–95 de entrenador 0,65914. Mejor comportamiento en el tramo TURIA. Se publicó como candidato de campaña |
| **Corrección de reapariciones** | Doble conteo de una DAMM tras oclusión y cambio de ID | Reasociación lógica del contador sobre las detecciones del mismo modelo | El duplicado de DAMM se corrige en el replay. La retirada de CACAOLAT sigue siendo la excepción en esos ensayos |
| **Piloto de escenas difíciles** | Separar efectos de entrenamiento adicional y datos difíciles | Campaña congelada, control reentrenado y ramas de datos. Comparación con dos semillas y secuencias compuestas | Mejora frente al congelado en validación. Efecto incremental frente al control cambia de signo entre semillas |
| **Flow y filtro de fondo** | Detecciones en posiciones de picking próximas al borde | Diagnóstico con vídeos generados y filtrado por zona | Los resultados posteriores con `hard-pilot` y la revisión de ROI se conservan como pruebas del sistema, con pesos y reglas identificados por separado |

[Historial técnico de V2](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/docs/V2-experimentos.md>) · [Comparativa experimental](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/comparativa.md>) · [Replay de reaparición](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/flow-new/comparacion-reaparicion.json>) · [Pruebas Flow posteriores](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/flow-dec07/informe.md>) · [Pruebas del filtro de fondo](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/roi-background-filter>)

### 3.6. Evolución de la inferencia

La configuración multiescala de V1 ejecuta una segunda inferencia cuando la primera escala deja una detección débil que merece comprobación. El tamaño secundario se obtiene con un factor **1,25**, ajustado al stride. Se busca una pareja de la misma clase con IoU mínimo **0,50**, descartando duplicaciones con una fuerte ya presente. Si se corrobora, se combinan las confianzas con media geométrica y se utilizan las coordenadas de la caja corroborante. Una predicción exclusiva de la segunda escala no entra por sí sola mediante este mecanismo.

El perfil `yolo26s-campaign` desactiva la segunda escala. Su flujo usa la rama *one-to-many*, con NMS por clase, y entrega las observaciones al seguimiento. La configuración de ByteTrack usa `track_high_thresh=0,25`, `track_low_thresh=0,10`, `new_track_thresh=0,25`, `track_buffer=30` y `match_thresh=0,8`. Estas constantes pertenecen a asociación temporal. La identidad lógica de una caja que cuenta para el pedido se gestiona después, de modo que un cambio de ID no tenga necesariamente que provocar un alta nueva. [Detector](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/backend/app/detection.py>) · [Corroboración multiescala](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/backend/app/multiscale.py:4>) · [Trazas del benchmark](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/benchmark_v2.py:34>)

### 3.7–3.8. Experimentos fallidos y comparaciones antes/después

| Caso | Comparación observada | Conclusión respaldada |
|---|---|---|
| Variante de velocidad | YOLO26s 320, recall difícil 0,396 frente a 0,875 de campaña a 416 | El perfil de 320 deja escapar demasiadas cajas para este conjunto. Cambiaron la resolución y los pesos |
| Principal frente a refinamiento | mAP de entrenamiento 0,71232 → 0,65914. TURIA transitoria en desarrollo 2 → 1 | La selección responde al uso temporal. Cambiaron datos, congelación, LR y augmentation a la vez |
| Oclusión DAMM | El contador pasa de registrar una caja duplicada a mantener una sola en el replay | Mejora de la asociación lógica con los mismos pesos. Es una mejora del sistema |
| Retirada CACAOLAT | Una unidad permanece en inventario en todos los ensayos del piloto de esa retirada | El problema de retirada sigue abierto en ese caso. Una métrica de imagen mayor no acredita que se haya resuelto |
| Piloto con 60 imágenes | mAP difícil 0,439 frente a 0,400 congelado y 0,401 control. Aparece una tercera TURIA con dos cajas físicas | El fallo se observa **antes** de ByteTrack. El ensayo con IoU de NMS 0,55 conserva el error |
| Piloto con 12 originales | Semilla 42, 0,705 frente a 0,697 del control. Semilla 1337, 0,682 frente a 0,696 | Efecto incremental incierto. El intervalo pareado frente al control para semilla 42 va de −0,009 a +0,024 |
| Secuencias compuestas degradadas | Las ocho variantes de subexposición o baja resolución con compresión terminan con inventario exacto tanto en campaña como en el piloto | Regresión superada bajo las degradaciones definidas. Las variantes comparten acciones y geometría con las escenas base |
| Filtro de zona | La regresión de Flow documenta el paso de 3/4 a 4/4 en inventario final tras el cambio | Evidencia del filtro y de la lógica del sistema en esos clips. No cambia el checkpoint ni constituye un resultado de AP |

[Resultados del piloto y segunda semilla](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/docs/V2-piloto-escenas-dificiles.md>) · [Comparación de reaparición](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/flow-new/comparacion-reaparicion.json>) · [Resultados del filtro de fondo](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/roi-background-filter>)

### 3.9. Funcionalidades activas, históricas y experimentales

| Funcionalidad | Estado y ámbito | Implementación o evidencia |
|---|---|---|
| Pesos YOLO26s de campaña | Modelo documentado y perfil predeterminado actual | `models/profiles/yolo26s-campaign.json` |
| YOLO11n y doble escala | Configuración histórica de V1, disponible en código | `detection.py`, `multiscale.py` |
| *One-to-many* y NMS | En uso en la inferencia de campaña | `detection.py` y Ultralytics |
| *One-to-one* | Entrenada y almacenada en el checkpoint. La inferencia del perfil usa la otra rama | Head y `E2ELoss` de Ultralytics |
| ByteTrack, reasociación, indicios de color y ROI | Lógica operativa del sistema según versión y configuración. Los benchmarks históricos pueden preceder a correcciones posteriores | Backend y trazas de `benchmark_v2.py` |
| YOLO26m y YOLO26s de velocidad | Alternativas evaluadas durante V2 | Artefactos de campaña y evaluaciones |
| `yolo26s-hard-pilot`, secuencias compuestas y pruebas de degradación | Experimentales, con informes y pesos propios | `V2-piloto-escenas-dificiles.md` |
| Aceptación del candidato con vídeo independiente de cámara real | Pendiente | Criterio de aceptación del piloto |

### 3.10. Limitaciones y mejoras futuras

**Comprobadas.** El test difícil tiene ocho imágenes y 48 cajas, con errores concentrados en DAMM y una brecha considerable entre mAP50 y mAP50–95. El tercer clip sintetizado acaba con un extra para el candidato. El piloto sigue reproduciendo una retirada omitida de CACAOLAT y una rama de entrenamiento introduce un duplicado de TURIA antes del tracker. Los resultados del piloto dependen de la semilla. Los tiempos se midieron en CPU y en un número limitado de clips.

**Pendientes de cuantificar.** El error en vídeo real, la sensibilidad a cámaras y almacenes distintos, la representatividad de distancias, oclusiones, iluminación, desenfoque y embalajes físicos, y el rendimiento sostenido con carga real. La correlación entre fotogramas y entre variantes de la misma escena reduce la diversidad efectiva. En el report conviene describir los tests como reservados dentro del dominio evaluado. El histórico de iteración limita el valor de volver a usarlos para escoger hiperparámetros.

**Próximos cambios sujetos al diagnóstico.** Si una caja desaparece antes de ByteTrack, estratificar el error por clase, tamaño, oclusión y posición, revisar la etiqueta y comparar umbral, resolución y datos difíciles de forma controlada. Si la caja está bien localizada y clasificada y el sistema pierde su identidad o altera el inventario, corregir la asociación o la transición de estado y repetir el mismo replay con pesos fijos. Si el fondo de picking entra en la detección pero queda fuera del palé, medir la exclusión por ROI y comprobar en paralelo que las cajas válidas junto al borde siguen contando.

## 5. Inventario de visuales para el report

| Visual propuesto | Datos y material existente | Qué acredita y límite |
|---|---|---|
| **De los datos a los pesos** | Diagrama de §1.3, `training/train.py`, YAML y `results.csv` de ambas etapas | Separa código propio, Ultralytics y artefactos |
| **Ciclo de aprendizaje de YOLO26s** | Secuencia de §1.6: batch → dos ramas → TAL → CIoU/BCE/L1 → gradientes → AdamW y EMA → validación | La forma de entrada y los 3.549 puntos corresponden al entrenamiento cuadrado a 416 |
| **Transferencia COCO → DAMM** | Tabla `80→3`, `696/708` y `708/708`, pesos inicial, principal y final | Muestra qué clasificadores cambian y qué parámetros se ajustan |
| **Hiperparámetros efectivos** | Tabla de §1.4 y ambos `args.yaml` | Permite distinguir valores configurados y valores resueltos internamente |
| **Augmentation observada** | `train_batch0.jpg`, `train_batch1.jpg`, `train_batch2.jpg`, en `main` y `targeted` | Ejemplos del batch transformado. Un fotograma aislado no identifica la contribución causal de una transformación |
| **Curvas de aprendizaje** | `results.png`, `results.csv` de las dos etapas y `yolo26s-curvas-validacion.png` | Graficar pérdidas train/val, P/R, mAP y LR. Marcar la época 5 en ambas y el fin anticipado de la principal |
| **Selección de pesos** | `yolo26s-selection.json`, cuatro ejecuciones a 0,25/0,35 y detalle de TURIA antes de 6 s | Explica la selección por uso temporal pese al menor pico de mAP |
| **Curvas de evaluación** | `BoxPR_curve.png`, `BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png` por split | Cobertura y sensibilidad a confianza. Indicar explícitamente el split y la configuración |
| **Matriz de confusión** | `confusion_matrix.png` y normalizada, más la tabla de §2.6 | Refleja confusiones y fondo con barrido a `0,001`. Añadir la tabla a punto fijo para dar contexto |
| **Aciertos y errores localizados** | Comparar `val_batch*_labels.jpg`, `val_batch*_pred.jpg` y `test_prediction_*.jpg`, sobre todo en `difficult` | Seleccionar y rotular pares concretos tras comprobar clase, referencia, confianza e IoU. Los agregados solos no identifican la caja |
| **Velocidad y calidad** | §2.8 y §2.9, JSON de los tres benchmarks del tercer clip | Una figura de FPS y otra de mAP o F1 por test, con perfiles identificados. Mantener el inventario final como resultado separado |
| **Línea temporal de iteraciones** | §3.1–3.5, `V2-experimentos.md`, informe de campaña y piloto | Relaciona datos, pesos y decisiones. Identificar dónde cambian varios factores |
| **Problema → cambio → resultado** | Replay DAMM, tercera TURIA en el piloto, retirada CACAOLAT y carpeta de ROI | Contrasta un fallo de ID, un error del detector y un evento omitido. Las secuencias sintéticas documentan la regresión concreta |

[Curvas de la campaña](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-curvas-validacion.png>) · [Artefactos de la etapa principal](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-main>) · [Artefactos del refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-targeted>) · [Evaluaciones y muestras](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/evaluations/yolo26s-plus150-targeted>) · [Vídeos y benchmarks de campaña](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/system>)

## 6. Resumen consolidado A–K

| Apartado | Información preparada para redactar |
|---|---|
| **A. Configuración final** | §0 y §1.4. YOLO26s, 3 clases, 416 px, 409/25, batch 3, CPU, AdamW, LR inicial `0,00008`, cinco épocas, `freeze=10`. El perfil de aplicación usa una escala, *one-to-many*, NMS IoU 0,50, confianza del detector 0,10 y del contador 0,25. |
| **B. Resultados finales** | §2.5. mAP50–95 **0,6614 / 0,7062 / 0,3997** en validación, original y difícil. F1 fijo **0,9359 / 0,9833 / 0,8936**. |
| **C. Comparación de modelos** | §2.9. Ganadores diferentes según F1 fijo, mAP estricto, velocidad e inventario. Indicar en cada tabla si se compara con el control YOLO11n de campaña o con el YOLO11n activo histórico. |
| **D. Cronología** | §3.1–3.5 y §3.7–3.8. V1, V2, alternativas de capacidad y resolución, etapas `main`/`targeted`, corrección de reapariciones, piloto y filtrado de fondo. |
| **E. Archivos** | `train.py` entrena, `run_yolo26s_long_followup.py` orquesta el refinamiento, `evaluate.py` mide el detector, `benchmark_v2.py` mide el pipeline y `evaluate_runtime.py` reconstruye el histórico de runtime. `args.yaml`, CSV, JSON, perfiles y pesos aportan la trazabilidad. |
| **F. Recursos** | §5. Gráficos de aprendizaje, curvas de AP y confianza, matrices, ejemplos de batches, muestras de predicción y trazas de vídeo. |
| **G. Decisiones y motivos** | Transferencia COCO verificada, ajuste en dos etapas, selección por vídeo de desarrollo, una escala en campaña y rechazo a dar por probada una mejora del piloto que cambia de signo entre semillas. |
| **H. Limitaciones** | Test difícil pequeño y sintético, errores concentrados en DAMM, dependencia de escena y semilla, retirada de CACAOLAT pendiente, masiva diferencia de criterios entre métricas de imagen y resultado por pedido. Ausencia de historial Git consultable en la raíz V2. |
| **I. Pendientes** | §4. Primero cámara real, después reproducibilidad y ejemplos con IoU, y finalmente comparación de trazas para atribuir fallos a detector, tracker o contador. |
| **J. Reparto entre capítulos** | **Cap. 5**: recepción de vídeo y pedido, ROI, ByteTrack, estados, conteo y alertas. **Cap. 7**: configuración activa, API, integración y despliegue. **Cap. 8**, si se dedica a la validación del sistema: exactitud por pedido, cobertura en cámara real, latencia y criterios de aceptación. Reservar la implementación visual de Unity para el cap. 6. En el cap. 4 basta con explicar cómo el resultado de vídeo intervino en la selección del candidato. |
| **K. Referencias verificables** | `nn/modules/head.py` y `nn/tasks.py` para las ramas y la carga. `utils/tal.py` y `utils/loss.py` para asignación y objetivo. `data/dataset.py`, `data/augment.py` y `engine/trainer.py` para datos y optimización. `engine/validator.py` y `utils/metrics.py` para evaluación y AP. Las referencias enlazadas en cada apartado corresponden a la instalación local inspeccionada. |
