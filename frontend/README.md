# Pallet Vision · Frontend

Interfaz local de verificación de picking con React y TypeScript. La identidad usa
Manrope variable, IBM Plex Mono, marfil, verde profundo y lima. Las fuentes se
sirven con la aplicación; no se consultan proveedores de fuentes durante el uso.

## Estructura

- `src/App.tsx`: navegación entre Verificación, Incidencias, Informe y Configuración.
- `src/useVerification.ts`: estado de sesión, carga de archivos, comandos REST,
  WebSocket, recuperación de conexión y validación de la región de carga.
- `src/palette.css`: sistema visual, estados y adaptaciones a escritorio/tableta/móvil.
- `src/components/SetupPanel.tsx`: preparación por pasos; al iniciar se convierte
  en monitor de sesión con recogida actual y acceso al informe.
- `src/components/VisionStage.tsx`: vídeo, controles, pantalla completa y editor ROI.
- `src/components/OrderBoard.tsx`: indicadores, secuencia del pedido y recogida actual.
- `src/components/Incidents.tsx`: filtros, revisión manual e historial de movimientos.
- `src/components/ReportView.tsx`: conciliación por SKU y descargas.
- `src/components/SettingsView.tsx`: avance manual/automático y parámetros del motor.
- `src/components/ui.tsx`: elementos compartidos y carga mediante selector o arrastre.

## Flujos

En Verificación, carga los archivos, revisa el pedido y dibuja la región. El botón
de análisis real exige modelo compatible. Simulación utiliza exclusivamente eventos
controlados e ignora el vídeo. El escenario de ejemplo puede recorrer la secuencia
completa con el avance automático activado en Configuración antes de iniciar.

La configuración y los archivos se bloquean durante una sesión. Al terminar,
Nueva sesión conserva las entradas para repetir la comprobación. Cambiar entre
vistas mantiene el estado y el WebSocket activos. Las sesiones no se recuperan
después de recargar toda la página, según el contrato actual del backend.

La ilustración del palé vacío es SVG y se muestra solo antes de cargar una fuente.
No representa una detección. Las imágenes procesadas vienen del backend. La
simulación mantiene su etiqueta visible durante el procesamiento y en el informe.

## Comprobación

```powershell
npm ci
npm run build
npx tsc --noEmit --noUnusedLocals --noUnusedParameters
```

Para desarrollo, ejecuta `npm run dev` con FastAPI en el puerto 8000. Para uso normal,
`start.bat` sirve `frontend/dist`; vuelve a compilar tras modificar el frontend.

Hay foco visible, enlace para saltar al contenido, controles con nombre accesible,
diálogo de ayuda nativo, estados expresados con texto además de color y respeto de
`prefers-reduced-motion`. La tabla conserva todas las columnas con desplazamiento
horizontal cuando la pantalla es estrecha. El editor de ROI requiere interacción
de puntero sobre el fotograma.
