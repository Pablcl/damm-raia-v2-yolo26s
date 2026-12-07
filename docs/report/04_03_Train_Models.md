# 4.3. Train Models

**Estado actual.** El perfil predeterminado es `yolo26s-campaign` mediante `models/active.json`. Usa su checkpoint de campaña a 416 px, una escala, confianza del detector 0,10, confianza del contador 0,25, rama one-to-many, NMS IoU 0,50 y ByteTrack. YOLO11n corresponde a V1 y se conserva como referencia histórica.

## 0. Identificación y trazabilidad del modelo final

| Elemento | Evidencia comprobada |
|---|---|
| Modelo documentado | YOLO26s de detección, variante *small*, tres clases en orden `DAMM`, `TURIA`, `CACAOLAT`. |
| Cadena de pesos | `yolo26s.pt` → `yolo26s-plus150-main/weights/best.pt` → `yolo26s-plus150-targeted/weights/best.pt` → `models/candidates/yolo26s-campaign.pt`. |
| Checkpoint inicial | Pesos preentrenados en COCO, 80 clases, 10.009.784 parámetros y 20.422.725 bytes. El checkpoint original registra Ultralytics 8.3.222. [Documentación de Ultralytics sobre YOLO26](https://docs.ultralytics.com/guides/yolo26-training-recipe) |
| Checkpoint final | 9.950.186 parámetros, 20.273.029 bytes, aproximadamente 19,33 MiB. SHA-256 `bf1e8bf19047a5f93ababee797b97a1acdc0385b785804e709d62844d2bfa212`. Coincide byte por byte con `best.pt` de `targeted`. |
| Arquitectura guardada | El `Head` conserva las ramas *one-to-many* y *one-to-one*. Tres clases, `reg_max=1`, strides 8, 16 y 32. El registro del modelo sin fusionar indica 260 capas y 22,7 GFLOPs. El resumen fusionado indica 120 capas, 9.466.341 parámetros y 20,8 GFLOPs. |
| Datos en las dos etapas | Principal, `trainval_plus150/data.yaml`, 403 imágenes de entrenamiento y 25 de validación. Refinamiento, `trainval_yolo26s_targeted/data.yaml`, 409 de entrenamiento y 25 de validación. |
| Entorno de campaña | Ultralytics **8.4.218**, PyTorch **2.15.0+cpu**, Python **3.12.13**. AMD Ryzen 7 5800H, 8 núcleos y 16 hilos, 15,36 GiB de RAM reportados. Entrenamiento en CPU, tres hilos de PyTorch. |
| Fecha | 6 de diciembre de 2026. Metadatos de `main/best.pt` a las 12:55:09 y de `targeted/best.pt` a las 13:22:39, hora de Madrid. Son marcas de guardado de los pesos. |
| Perfil de campaña | `v2-yolo26s-campaign`, 416 px, una escala, confianza mínima de **0,25 para el contador**. Detector con confianza **0,10**, rama *one-to-many*, NMS IoU **0,50**, máximo 300. |
| Predeterminado de la aplicación | `models/active.json` en la auditoría previa apuntaba a YOLO11n V1, `best_v1.pt`, con tamaño principal 512, multiescala con tamaño secundario 640 y confianza mínima del contador 0,50. |
| Candidato experimental posterior | `yolo26s-hard-pilot` apunta a un checkpoint distinto, derivado del piloto de escenas difíciles. Sus resultados y los de la campaña tienen trazabilidades separadas. |

Fuentes directas. [Checkpoint de campaña](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/candidates/yolo26s-campaign.pt>) · [Perfil de campaña](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/profiles/yolo26s-campaign.json>) · [Configuración activa](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/models/active.json>) · [YAML principal](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_plus150/data.yaml>) · [YAML de refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/datasets/trainval_yolo26s_targeted/data.yaml>) · [Registro del refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-long-followup.log>)

## 1. Train Models

### 1.1. Tipo de aprendizaje

Es **detección de objetos supervisada**. Cada observación contiene una imagen y sus anotaciones YOLO. Cada línea del TXT contiene `clase x_centro y_centro ancho alto`, con las coordenadas normalizadas respecto al tamaño de la imagen. El modelo aprende a localizar y clasificar cajas físicas visibles. Las imágenes sin objetos aportan ejemplos de fondo.

Las características visuales las aprenden las capas de la red mediante retropropagación. El entrenamiento no recibe descriptores manuales de logotipo, color o textura. El indicio de color del backend es una regla programada que puede influir en la lógica del contador. ByteTrack, la zona del palé y la comparación con el pedido también pertenecen al sistema posterior al detector. Ninguna de esas reglas entra en la función de pérdida de YOLO. [Script de entrenamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/train.py>) · [Detector de la aplicación](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/backend/app/detection.py>)

### 1.2. Modelo inicial y transfer learning

- **Etapa principal.** Se cargó `yolo26s.pt` y se construyó un modelo con tres clases. El registro indica **696 de 708 entradas** del `state_dict` transferidas. Las doce incompatibles pertenecen a los clasificadores finales de las dos ramas, en los tres niveles: `model.23.{cv3,one2one_cv3}.{0,1,2}.2.{weight,bias}`. Esas doce entradas cambian de 80 a 3 salidas. Se reutilizaron los pesos compatibles del extractor, el cuello y las subredes del Head, incluida la regresión. Con `freeze=0` se ajustó el conjunto de capas entrenables.
- **Refinamiento.** Se cargó el `best.pt` de la etapa principal, ya adaptado a los tres productos. Se transfirieron **708 de 708 entradas**. `freeze=10` congeló los módulos de nivel superior 0 a 9. Ultralytics también mantuvo en evaluación las capas BatchNorm congeladas. Se ajustó el resto del modelo con un nuevo optimizador, un LR inferior y cinco épocas.
- Ambas etapas usan `resume=false`. La segunda reutiliza **pesos**, sin recuperar el estado del optimizador ni continuar la numeración de épocas de la primera. El `epoch=-1` del checkpoint publicado corresponde al archivo aligerado para inferencia. El CSV sitúa el mejor resultado de `targeted` en la época 5.

[Transferencia y carga de pesos en `tasks.py`](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/nn/tasks.py:327>) · [Construcción del detector para entrenamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/models/yolo/detect/train.py:144>) · [Registro de la etapa principal](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-plus150-main.log>)

### 1.3. Scripts y flujo de ejecución

`training/train.py` recibe las rutas y los hiperparámetros, valida el manifiesto de partición y los nombres de clase, fija los hilos de PyTorch, carga `YOLO(base)`, ejecuta `model.train(...)` y registra el entrenamiento con `record_training`. Ultralytics resuelve el YAML y los splits, carga los pares de imagen y etiqueta, aplica las transformaciones y ejecuta el entrenador y el validador. PyTorch realiza el cálculo tensorial, autograd y los pasos de AdamW.

La invocación del refinamiento se conserva en `training/run_yolo26s_long_followup.py`. Reconstruida en una sola línea, con el intérprete local:

```powershell
.\.venv\Scripts\python.exe training/train.py --data outputs/v2/datasets/trainval_yolo26s_targeted/data.yaml --base outputs/v2/experiments/yolo26s-plus150-main/weights/best.pt --device cpu --epochs 5 --batch 3 --imgsz 416 --threads 3 --patience 3 --lr0 0.00008 --freeze 10 --warmup-epochs 0 --mosaic 0 --close-mosaic 0 --hsv-s 0.35 --hsv-v 0.25 --translate 0.05 --scale 0.2 --no-cache --project outputs/v2/experiments --name yolo26s-plus150-targeted
```

Para la etapa principal, `args.yaml` y el registro permiten reconstruir la configuración efectiva. La evidencia disponible para esa etapa es la configuración persistida, no una copia literal de la línea original de terminal. Cada ejecución deja `args.yaml`, `results.csv`, pesos `best.pt` y `last.pt`, gráficos y muestras de batches en su directorio. [Entrenador del proyecto](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/train.py>) · [Orquestador del refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/training/run_yolo26s_long_followup.py:44>) · [Configuración principal](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-main/args.yaml>) · [Configuración del refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-targeted/args.yaml>)

```mermaid
flowchart LR
    A["Comando de campaña"] --> B["training/train.py"]
    B --> C["Comprobar YAML, manifiesto y clases"]
    B --> D["Cargar YOLO(base)"]
    C --> E["Ultralytics carga imágenes y TXT"]
    D --> F["model.train"]
    E --> F
    F --> G["Batches, pérdidas y AdamW"]
    G --> H["Validar el modelo EMA tras cada época"]
    H --> I["results.csv, best.pt y last.pt"]
    H -->|Siguiente época| G
    I --> J["Evaluar finalistas en vídeos de desarrollo"]
    J --> K["Copiar el best.pt de targeted al candidato"]
```

### 1.4. Configuración de entrenamiento

| Parámetro | Principal → refinamiento | Función | Motivo recuperable | Fuente |
|---|---|---|---|---|
| Pesos iniciales | `yolo26s.pt` → `main/best.pt` | Inicialización | Transferencia COCO y ajuste desde el mejor peso principal | Comandos y checkpoints |
| Train/val y clases | 403/25 → 409/25, 3 clases | Ejemplos y objetivos | La fase final concentra el ajuste con ejemplos dirigidos | YAML y registro |
| Resolución y batch | 416, batch 3 en ambas | Entrada y agrupación | Configuración explícita, sin justificación cuantitativa del batch | `args.yaml` |
| Dispositivo y carga | CPU, 3 hilos PyTorch, `workers=0`, `cache=false` | Cómputo y carga | CPU registrada, motivo específico de `workers` sin documentar | Registro y configuración |
| Épocas y paciencia | 24 previstas, 12 completadas, paciencia 7 → 5 previstas y completadas, paciencia 3 | Duración y parada temprana | Campaña principal y refinamiento corto | CSV y registro |
| Semilla, determinismo | 42, `deterministic=true` en ambas | Reproducibilidad | Valores efectivos registrados | `args.yaml` |
| Precisión y tamaño | `amp=false`, `rect=false`, `multi_scale=0`, `fraction=1` | FP32, batches cuadrados y conjunto completo | Valores efectivos registrados | `args.yaml` |
| Congelación y reanudación | `freeze=0` → `10`, `resume=false` en ambas | Decide qué pesos se actualizan | Refinamiento restringido a capas posteriores al bloque congelado | Configuración y código |
| Optimizador | AdamW explícito y ejecutado en ambas | Actualización de pesos | Sin evidencia de una búsqueda de optimizadores | Configuración y registro |
| LR inicial y final nominal | `0,0007` → `0,00008`, `lrf=0,01` en ambas | Magnitud y reducción del paso | Ajuste final con LR menor | Configuración y CSV |
| Scheduler | Lineal, `cos_lr=false` | Reduce LR por época | Valor efectivo, sin comparación controlada | Configuración y `trainer.py` |
| Momentum y decay | AdamW β₁ `0,937`, β₂ `0,999`, decay configurado `0,0005`, escalado `0,0004921875` | Momentos y regularización | β₁ sale de `momentum`, el decay se escala con batch y acumulación | Registro y entrenador |
| Warmup | 1 época → 0 | Incremento inicial de LR y ajuste de acumulación | El refinamiento arranca directamente en su LR configurado | Configuración |
| Acumulación | `nbs=64`, nominal `round(64/3)=21` batches | Agrupa gradientes antes de AdamW | Cálculo interno de Ultralytics | Entrenador |
| Pérdidas | `box=7,5`, `cls=0,5`, `dfl=1,5` | Pondera CIoU, clasificación y regresión L1 | Ganancias efectivas. `dfl` es el nombre del argumento de ponderación | Configuración y `loss.py` |
| Augmentation | Mosaic `0,35` → `0`, HSV y afines reducidos en `targeted` | Modifica la distribución de ejemplos en entrenamiento | Menos transformaciones en la etapa final. Sus efectos individuales no quedaron aislados | Configuración y registro |

La configuración de AdamW separa **114 tensores de normalización sin decay, 126 pesos con decay y 126 sesgos sin decay**. El LR registrado en la quinta época del refinamiento fue `0,00001664`. `lrf=0,01` define el extremo de la función del scheduler y el CSV registra los valores alcanzados en las épocas ejecutadas. [Entrenador de Ultralytics](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/engine/trainer.py>) · [CSV del refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-targeted/results.csv>)

### 1.5. Batches y epochs

El dataset lee cada imagen y sus etiquetas YOLO, comprueba los pares y prepara las coordenadas para las transformaciones geométricas. Las imágenes de tamaños distintos se redimensionan conservando la relación de aspecto y reciben padding o pasan por las transformaciones geométricas configuradas. En entrenamiento, `rect=false` y `multi_scale=0` producen imágenes de **416 × 416**. El batch de imagen tiene forma `B × 3 × 416 × 416` y se normaliza al rango `[0,1]`. Las etiquetas se concatenan como `cls` y `bboxes`. `batch_idx` indica a qué imagen pertenece cada objeto. El cargador de entrenamiento mezcla el orden de los ejemplos.

| Etapa | Batches por época | Épocas completadas | Batches procesados |
|---|---:|---:|---:|
| Principal | `ceil(403/3) = 135` | 12 | 1.620 |
| Refinamiento | `ceil(409/3) = 137` | 5 | 685 |

El último batch de cada época tiene una imagen. Cada iteración hace un *forward* y un *backward*. AdamW actúa cuando se alcanza el intervalo de acumulación, que en la principal cambia durante el warmup. El número exacto de pasos de optimizador no se conserva como serie en los CSV. [Dataset y `collate_fn`](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/data/dataset.py>) · [Construcción del dataloader](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/data/build.py>)

### 1.6. Funcionamiento interno del entrenamiento

1. **Forward y ramas.** Con entrada cuadrada de 416 px, los mapas de strides 8, 16 y 32 miden **52 × 52, 26 × 26 y 13 × 13**, con **3.549 puntos** en total. Cada rama devuelve un diccionario con regresión `B × 4 × 3549`, clasificación `B × 3 × 3549` y mapas de características. Las tres clases son logits. La rama *one-to-one* recibe características mediante `detach()`, por lo que su pérdida actualiza sus propios parámetros sin propagar gradiente desde esa rama hacia los mapas compartidos.
2. **Puntos y decodificación para la asignación.** Los puntos se sitúan en los centros de las celdas, con desplazamiento `0,5`. Las cuatro salidas de regresión representan distancias izquierda, arriba, derecha y abajo desde el punto de referencia. Se decodifican a cajas y el stride convierte las unidades del mapa a píxeles. La asignación usa puntuaciones sigmoides y cajas decodificadas desacopladas del grafo de gradientes.
3. **Asignación Task-Aligned.** Se consideran centros dentro de la anotación. Para formar el conjunto de candidatos, los lados de referencia menores de 16 px se amplían alrededor de su centro. Se combinan puntuación de la clase y solapamiento mediante \(s^{0,5}\max(\mathrm{CIoU},0)^6\). La rama *one-to-many* usa `topk=10`. La rama *one-to-one* empieza con `topk=7` y aplica `topk2=1` tras la resolución de conflictos. Se generan objetivos de clasificación blandos y una máscara de positivos.
4. **Pérdidas.** La clasificación usa `BCEWithLogitsLoss` sobre las tres salidas. La localización combina `1−CIoU` y **L1 sobre las cuatro distancias normalizadas**. En este checkpoint, `reg_max=1`, por lo que el componente identificado como `dfl_loss` se calcula con L1. Los términos de caja se aplican a positivos y se ponderan por la calidad de asignación. Los negativos aportan pérdida de clasificación. El Head carece de una salida adicional de *objectness*. El cálculo de pérdidas se realiza sin NMS.
5. **Ponderación de ambas ramas.** `E2ELoss` suma las pérdidas de *one-to-many* y *one-to-one*. Empieza con pesos **0,8 y 0,2**. En el refinamiento, el peso *one-to-many* usado por época fue **0,8, 0,625, 0,45, 0,275 y 0,1**, con el complemento en la otra rama. La etapa principal programa el descenso para 24 épocas y se detiene en la 12. Los tres componentes de pérdida publicados por el criterio proceden de la rama *one-to-one*. La pérdida que retropropaga el entrenador combina ambas.
6. **Backward y actualización.** PyTorch calcula los gradientes de la pérdida combinada. El entrenador los acumula y, al llegar al paso de optimizador, aplica el recorte de norma, actualiza los pesos entrenables con AdamW y actualiza la media móvil exponencial, EMA. Tras cada época se evalúa el EMA sobre validación.

**El entrenamiento usa ambas ramas aunque el perfil de campaña use *one-to-many* para inferencia.** El criterio se selecciona por la existencia de las subredes *one-to-one*. En validación, el código controla la rama usada para las predicciones mediante `args.nms`. Esa decisión de postprocesamiento es independiente del criterio de aprendizaje. [Forward del Head](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/nn/modules/head.py:169>) · [Selección del criterio](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/nn/tasks.py:651>) · [E2ELoss y pérdidas](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/loss.py:1324>) · [Asignación TAL](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/tal.py:341>) · [Preparación del modelo para validación](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/engine/validator.py:230>)

### 1.7. Data augmentation

| Transformación en tiempo de entrenamiento | Principal | Refinamiento |
|---|---:|---:|
| Mosaic | Probabilidad 0,35. `close_mosaic=5` sobre 24 épocas previstas. La ejecución terminó en la 12, antes del cierre programado. | 0 desde el inicio |
| HSV, ganancias de tono / saturación / valor | `0,015 / 0,45 / 0,30` | `0,015 / 0,35 / 0,25` |
| Rotación | Hasta ±10° | Hasta ±10° |
| Traslación | Hasta ±7 % | Hasta ±5 % |
| Escala aleatoria | Factor entre 0,67 y 1,33 | Factor entre 0,80 y 1,20 |
| Volteo horizontal | Probabilidad 0,5 | Probabilidad 0,5 |
| MixUp, CutMix, Copy-Paste, shear, perspectiva, volteo vertical y permutación BGR | 0 | 0 |

Las variantes que ya están guardadas como archivos en el dataset son **ampliación previa**. Las transformaciones de esta tabla ocurren cuando se carga el batch. Los `train_batch*.jpg` permiten mostrar qué vio la red. Los campos `auto_augment` y `erasing` del YAML son opciones del flujo de clasificación y no demuestran que se aplicaran a este entrenamiento de detección. Las fuentes permiten identificar estas transformaciones y sus parámetros. No encontré una justificación individual para cada ganancia. [Implementación de augmentations](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/data/augment.py>) · [Artefactos de entrenamiento principal](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-main>) · [Artefactos del refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-targeted>)

### 1.8. Validación

El entrenador valida el **EMA** sobre las **25 imágenes de validación** y calcula métricas de detección y pérdidas. La validación no realiza pasos de optimizador. Con `nms: null`, el validador instalado usa *one-to-many* y NMS. La configuración de validación usa un corte inicial de confianza `0,001` y NMS IoU `0,70`. El *fitness* de detección de esta versión coincide con el **mAP50–95**. Ese valor controla la elección de `best.pt` dentro de cada ejecución y la parada por paciencia. La selección de campaña compara esos checkpoints usando vídeos de desarrollo. [Validador](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/engine/validator.py>) · [Cálculo de métricas](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/.venv/Lib/site-packages/ultralytics/utils/metrics.py>) · [Resultados de selección](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-selection.json>)

### 1.9. Evolución del entrenamiento

| Etapa | mAP50–95 por época | Mejor época · P / R / mAP50 | Tiempo registrado |
|---|---|---|---:|
| Principal | 0,51165 · 0,62006 · 0,66691 · 0,68077 · **0,71232** · 0,63152 · 0,63761 · 0,66164 · 0,65160 · 0,66987 · 0,69569 · 0,67659 | 5 · 0,95403 / 0,94738 / 0,97581 | 1.814,61 s |
| Refinamiento | 0,63720 · 0,65777 · 0,63108 · 0,64978 · **0,65914** | 5 · 0,96202 / 0,95182 / 0,96043 | 576,41 s |

| Etapa | Pérdidas train inicial → final, caja / clase / L1 | Pérdidas val inicial → final, caja / clase / L1 |
|---|---|---|
| Principal | `1,34661 / 2,54034 / 0,01775` → `1,07597 / 0,51670 / 0,01376` | `1,23822 / 1,42318 / 0,02437` → `0,88327 / 0,36149 / 0,01758` |
| Refinamiento | `1,05277 / 0,59257 / 0,01463` → `0,99526 / 0,51943 / 0,01342` | `0,98516 / 0,54421 / 0,01778` → `0,86174 / 0,47850 / 0,01573` |

El entrenamiento acumulado suma unos **39 min 51 s** según los CSV. En la principal, las pérdidas bajaron entre los extremos y el mAP osciló tras la época 5. Con 25 imágenes de validación y varios cambios entre etapas, esa trayectoria no basta para atribuir la caída a sobreajuste. En el refinamiento el LR por época fue `0,00008000 → 0,00006416 → 0,00004832 → 0,00003248 → 0,00001664`. [CSV principal](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-main/results.csv>) · [CSV del refinamiento](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/experiments/yolo26s-plus150-targeted/results.csv>)

### 1.10. Selección de los pesos finales

`best.pt` de `main` guardó la época 5. `best.pt` de `targeted` guardó la época 5 de su propio entrenamiento. El `last.pt` de `targeted` es un archivo distinto por hash, aunque la última época también fuera la mejor.

En la selección, ambos modelos a 416 y umbral del contador 0,25 registraron **0 omisiones y 0 extras en el resumen de eventos de desarrollo**. Al inspeccionar el tramo inicial, `main` llegó a contar **dos TURIA antes de 6 s**, frente a **una TURIA esperada** y registrada por `targeted`. A 0,25, el F1 de validación usado en esa comparación fue 0,957 frente a 0,956 y el rendimiento fue 13,91 frente a 13,55 FPS. La elección priorizó el comportamiento temporal. La campaña registra que consultó los conjuntos reservados después de esa selección. [Informe de campaña](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-campana.md>) · [Resultados de selección](<C:/Users/monde/VSCodeProjects/Proyecto DAMM RAIA V2 YOLO26m/outputs/v2/yolo26s-selection.json>)
