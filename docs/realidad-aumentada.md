# Verificación visual del palé con Unity

## Ejecutar en Windows

Desde PowerShell, en la raíz del proyecto y con el entorno del README preparado:

```powershell
uv pip install --python .venv\Scripts\python.exe -r streamlit_app\requirements.txt
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Puedes usar `start.bat` para arrancar FastAPI y React en su lugar. Usa una única
instancia de FastAPI. En otra consola, desde la raíz:

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app\app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
```

1. Abre Streamlit en <http://127.0.0.1:8501> o React en <http://127.0.0.1:8000>.
2. Carga y revisa el pedido, carga el vídeo y define la región del palé. En
   Streamlit introduce un vértice `x,y` por línea en el orden del contorno, en
   coordenadas de 0 a 1 desde la esquina superior izquierda. Guarda la región
   y comprueba la previsualización. En React dibujas la región sobre el vídeo.
3. Pulsa **Iniciar verificación**. Copia el ID desde **Verificación** en
   Streamlit o desde **ID de sesión para Unity y Streamlit** en React.
4. Abre el visor, pega el ID y pulsa **Conectar**. Ambos frontends y el visor
   pueden seguir la misma sesión.

El visor precompilado se inicia desde la raíz:

```powershell
.\outputs\unity-windows\PalletVision.exe
```

Para abrir Unity 6000.6.11f1, abre el directorio `unity` como proyecto y la
escena `Assets/Damm/Pallet.unity`. Pulsa **Play**. Para regenerar el ejecutable,
cierra el editor y cualquier instancia del visor y ejecuta desde la raíz:

```powershell
$editor = 'C:\Program Files\Unity\Hub\Editor\6000.6.11f1\Editor\Unity.exe'
$project = Join-Path $PWD 'unity'
$run = Start-Process -FilePath $editor -ArgumentList @(
    '-batchmode', '-nographics', '-quit', '-projectPath', ('"' + $project + '"'),
    '-executeMethod', 'ConfigurePallet.BuildWindows', '-logFile', 'damm-unity-build.log'
) -Wait -PassThru
$run.ExitCode
```

El ejecutable admite `-dammSession ID` para conectarse al arrancar,
`-dammServer URL` para cambiar de servidor y `-dammTrace` para registrar los
números de fotograma recibidos y el número de marcas.


## Flujo y significado de las marcas

1. OpenCV lee el vídeo. El YOLO11n activo detecta DAMM, TURIA y CACAOLAT.
   ByteTrack mantiene identidades de seguimiento dentro de la sesión.
2. El contador consolida identidades físicas, aplica sus filtros de confianza y
   clase y confirma las entradas y salidas con evidencia temporal. El
   verificador mantiene el inventario a partir de esos eventos.
3. Para cada SKU, las cajas presentes en el inventario consumen cupo por orden
   de confirmación. Dentro del cupo se clasifican como `correct` y fuera como
   `excess`. Los SKU ausentes del pedido se clasifican como `unexpected`.
   Las cajas ocultas conservan su cupo. Una retirada libera el suyo y puede
   cambiar a verde una caja que antes era sobrante.
4. El backend emite una marca solo para una caja confirmada, depositada y
   aceptada por el contador en ese fotograma, con clase coherente. Retiene en
   memoria el último JPEG y su conjunto de marcas como una sola unidad.
5. Unity consulta FastAPI mediante `UnityWebRequest` y dibuja un tick verde o
   una cruz roja cerca del borde superior de la caja. Calcula la posición sobre
   el área real del vídeo cuando quedan márgenes por la relación de aspecto.

`GET /api/sessions/{id}/ar?after=N` devuelve `status`, `mode`, `error` y
`frame`. Cuando hay un fotograma posterior a `N`, `frame` incluye `number`,
`time`, `jpeg` (base64) y `markers`. Cada marca incluye el ID físico
`box_id`, `sku`, `status` y `box=[x1,y1,x2,y2]` en coordenadas normalizadas.
Cuando no hay uno nuevo, `frame` es nulo y Unity conserva imagen y marcas.
La simulación conserva su etiqueta y nunca produce marcas sobre cajas ficticias.

## Decisiones y límites

- Una pista de vídeo y un canal de detecciones independientes requerirían un
  reloj común y tratamiento de saltos, pausas y desfase. El JPEG y sus marcas
  viajan juntos. El contador procesa toda la secuencia y el visor muestra la
  última actualización disponible, por lo que puede saltar fotogramas.
- Renderizar los símbolos en OpenCV concentraría el dibujo en Python. En el
  flujo implementado, el backend decide el estado y Unity dibuja los símbolos
  sobre el JPEG que usa el frontend actual, con recuadros y región de interés.
- Las marcas dependen de la visibilidad, el detector, la ROI y la reconciliación
  de identidades. Una desaparición sin evidencia de salida conserva stock y
  puede activar una revisión. El vídeo de salida del backend sigue siendo el
  diagnóstico de OpenCV. Las marcas Unity se ven en el visor.
- El prototipo implementa una superposición 2D sobre vídeo de una cámara externa.
  El profesorado debe confirmar si satisface el criterio de RA. Para probar
  el visor en Android, puede reutilizarse la escena, instalar Android Build
  Support con SDK/NDK/OpenJDK y conectar el móvil al servidor desde la red de
  pruebas. Para RA espacial, AR Foundation necesita el proveedor ARCore en
  Android y una sesión y un origen XR. Vincular las cajas vistas desde la
  cámara del toro con el espacio del móvil requiere calibrar esa cámara y
  relacionar sus coordenadas con las del dispositivo. La instalación actual
  dispone de los módulos Windows y WebGL. Android y AR Foundation quedan pendientes.

[AR Foundation y proveedores](https://docs.unity3d.com/ru/current/Manual/AROverview.html) · [HTTP en builds de desarrollo](https://docs.unity3d.com/cn/6000.0/ScriptReference/InsecureHttpOption.html)

## Verificación realizada

- `.venv\Scripts\python.exe -m pytest -q`: 82 pruebas superadas. Incluye
  confirmación, duplicados, discrepancia de clase, caja oculta, retirada,
  reasignación del cupo, decodificación del JPEG y ausencia de marcas simuladas.
- `npm run build` en `frontend`: compilación correcta de React y TypeScript.
- Streamlit con el FastAPI local: carga de pedido de ejemplo, inicio,
  seguimiento, pausa, reanudación, detención, finalización e informe.
- Unity 6000.6.11f1: compilación de la escena y del ejecutable Windows.
  En un clip de 190 fotogramas, con YOLO11n y ByteTrack en CPU, el visor recibió
  71 actualizaciones ordenadas. En el fotograma final se comprobaron
  visualmente un tick y dos cruces. La prueba de vídeo comprueba la integración.
