# Vectorizador

Convierte imágenes (PNG, JPG, WebP, GIF, BMP) en vectores limpios: **SVG, PDF, EPS, DXF y PNG**.
Rectas exactas, esquinas nítidas, curvas suaves, degradados y mejora opcional con IA (Real-ESRGAN).
Todo se procesa en tu equipo o en tu servidor: ninguna imagen se envía a servicios de terceros.

- **Web**: un contenedor Docker listo para Hugging Face Spaces (gratis) o cualquier servicio con Docker.
- **Escritorio**: app para Mac (Apple Silicon e Intel, macOS 13+) y Windows 10/11.

Versión actual: **1.0.0** · Licencia **GPL-3.0** · Ver [CHANGELOG.md](CHANGELOG.md)

## Instalar la app de escritorio
Descarga el instalador de la última versión en la página *Releases* del repositorio.

- **Mac**: abre el `.dmg` y arrastra *Vectorizador* a Aplicaciones. Como la app no está firmada con un
  certificado de Apple, la primera vez haz clic derecho → *Abrir* → *Abrir*.
- **Windows**: ejecuta `Vectorizador-windows-setup.exe`. Si SmartScreen avisa, pulsa *Más información* →
  *Ejecutar de todas formas* (pasa con todo instalador sin certificado de firma).

Los modelos de IA se descargan desde la propia app (panel «Mejorar con IA») y se guardan en
`~/Library/Application Support/Vectorizador` (Mac) o `%APPDATA%\Vectorizador` (Windows).

## Desarrollo
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python server.py           # http://localhost:8765
.venv/bin/python -m pytest -q        # pruebas (motor, HTTP, muestras reales)
.venv/bin/ruff check .               # análisis estático
```
App de escritorio en local: `pip install -r requirements-desktop.txt`, luego `python desktop.py`
(o `pyinstaller packaging/vectorizador.spec` para generar la app). Requiere Python 3.12.

Variables de entorno del servidor: `HOST` (127.0.0.1), `PORT` (8765), `MAX_JOBS` (trabajos a la vez),
`LOG_LEVEL`, `VECTORIZADOR_WEB=1` (los modelos de IA no se pueden instalar ni quitar),
`VECTORIZADOR_AI_MODELS` (p. ej. `light`), `VECTORIZADOR_DATA` (carpeta de los modelos).

## Publicar una versión
1. Sube el código a GitHub. Cada cambio pasa por CI: análisis estático + pruebas en Linux, Mac y Windows,
   y prueba de humo del contenedor.
2. Actualiza `__version__` en `server.py` y `CHANGELOG.md`, y publica una etiqueta:
   `git tag v1.0.1 && git push origin v1.0.1`.
3. GitHub Actions compila las apps (Mac Apple Silicon, Mac Intel, Windows) y las adjunta a la *Release*.
   Si defines los secretos `HF_TOKEN` y `HF_SPACE` (`usuario/vectorizador`), también actualiza la web.

### Web en Hugging Face Spaces (gratis)
1. Crea una cuenta en huggingface.co → *New Space* → SDK **Docker** → plantilla en blanco.
2. Crea un token con permiso de escritura (*Settings → Access Tokens*) y guárdalo en GitHub como secreto
   `HF_TOKEN`; guarda el nombre del Space en `HF_SPACE`. La siguiente etiqueta lo publica sola.
3. O a mano: copia al repositorio del Space `Dockerfile`, `requirements.txt`, `server.py`, `fitting.py`,
   `ai.py`, `index.html`, `LICENSE` y `packaging/huggingface-README.md` como `README.md`.

El plan gratuito (2 CPU, 16 GB) basta; el Space se duerme tras 48 h sin uso y tarda ~30 s en despertar.
En la web la IA sólo ofrece el modelo Ligero, por CPU (10–60 s); la app de escritorio usa la gráfica.

## Qué hace el motor (`server.py`)
1. Limpia ruido y artefactos JPEG conservando bordes.
2. Aprende la paleta solo de zonas planas (los bordes con antialiasing no meten colores fantasma).
3. Amplía hasta ~2000 px y suaviza fronteras entre colores → curvas limpias aunque la imagen sea pequeña.
4. **Degradados suaves**: filtro que conserva bordes + niveles uniformes en Lab → bandas limpias (hasta 256 colores).
5. Los píxeles de borde solo eligen entre los colores que los rodean (sin tiras de antialiasing).
6. Traza con potrace a 2× y ajusta geometría (`fitting.py`): rectas exactas (alineadas a 0°/90° si casi lo están), esquinas vivas en la intersección de las rectas, curvas Bézier suaves y tangentes, círculos perfectos. Colores vecinos comparten exactamente el mismo borde (sin rendijas). Con más de 48 colores usa vtracer.

## Colores
- `max_colors` es un **máximo**: tonos que el ojo no distingue (ΔE < 3,5) se funden, y la muestra pesa cada color
  por ~√área, así las zonas grandes y lisas (el fondo) no gastan colores en tonos casi iguales.
- **Quitar fondo** detecta el fondo antes de la paleta (color del borde + tolerancia según su ruido): los N colores
  son todos del logo y se quitan todos los tonos del fondo, no sólo uno (antes quedaban manchas oscuras).
- Degradados: sólo cuentan niveles con área visible y el paso mínimo es ΔE 1,5; pedir más colores de los que
  la imagen tiene no fragmenta, se estabiliza.
- **Alta fidelidad** (`high_fidelity`, panel Calidad): menos limpieza de ruido y de alisado, paleta adaptativa
  (k-means) en degradados, tonos casi iguales se funden sólo bajo ΔE 1,5, manchas de hasta 0,5 px² y ajuste fino.
  Para degradados complejos e ilustraciones; el SVG pesa bastante más (cientos de KB).
- Los halos se miden en píxeles de la imagen original, también tras ampliar con IA; los aros de sobreafilado
  (un tono un poco más oscuro/claro pegado al borde) se quitan.

## Mejorar con IA (opcional)
Panel «Mejorar con IA»: descarga Real-ESRGAN (ncnn + Vulkan, usa la gráfica del Mac) sólo si el usuario lo pide.
Dos modelos: **Ligero** (`realesr-animevideov3-x4`, ~0,2 s, ideal para logos) y **Completo** (`realesrgan-x4plus`, ~2 s).
Se descarga la versión oficial `xinntao/Real-ESRGAN` v0.2.5.0 (51,8 MB, SHA-256 verificado) y se extrae sólo el
motor y el modelo elegido en `modelos_ia/`. «Quitar» borra el modelo (y el motor si no queda ninguno). Sólo se
aplica a imágenes ≤ ~890×890 px; el vector conserva el tamaño original. API: `GET /ai`, `POST /ai/install?model=`,
`POST /ai/remove?model=` (cabecera `X-Vectorizador: 1`), y `ai=off|light|full` en `/vectorize`.

## API
```bash
# un paso: imagen -> archivo
curl --data-binary @logo.jpg "http://localhost:8765/vectorize?format=svg&max_colors=0" -o logo.svg
# imagen -> JSON (formas + paleta), luego /render con ediciones
curl --data-binary @logo.jpg "http://localhost:8765/vectorize" -o doc.json
```
Rutas: `GET /` (interfaz), `GET /health`, `GET /ai`, `POST /vectorize`, `POST /render`.
Procesado: `max_colors` (0 = auto, 2–256), `gradients`, `palette` (`#rrggbb[aa] [-> #rrggbb[aa]];…`),
`denoise` (0–3), `min_area`, `tolerance` (coarse/medium/fine/superfine), `corners` (auto/sharp/rounded),
`stacking` (cutouts/stacked), `curves`, `geometry` (ajuste geométrico, por defecto sí), `remove_background`, `background_holes` (por defecto sí), `high_fidelity` (por defecto no), `engine` (auto/potrace/vtracer).

Salida: `format` (svg/pdf/eps/dxf), `draw_style` (fill_shapes/stroke_shapes/stroke_edges), `group_by` (none/color),
`gap_filler`, `gap_width`, `gap_non_scaling`, `stroke_width`, `stroke_override`, `stroke_color`, `stroke_non_scaling`,
`unit` (none/px/pt/in/cm/mm), `scale`, `width`, `height`, `aspect` (preserve_inset/preserve_overflow/stretch),
`align_x`, `align_y`, `input_dpi`, `svg_version` (svg_1_0/svg_1_1/svg_tiny_1_2), `fixed_size`, `adobe`,
`dxf_level` (lines_only/lines_and_arcs/lines_arcs_and_splines), `aliased`. PNG se rasteriza en el navegador.

## Límites y seguridad
- Archivos de hasta 25 MB; imágenes de más de 40 megapíxeles se rechazan sin decodificarlas.
- Imágenes con miles de contornos (ruido, fotos) pasan solas al motor rápido (vtracer).
- Trabajos simultáneos limitados (`MAX_JOBS`); si el servidor está lleno responde 503.
- Los documentos que envía el cliente a `/render` se validan: sólo colores y trazados válidos llegan al archivo.
- Las rutas de instalación de IA exigen la cabecera `X-Vectorizador` (no se pueden lanzar desde otra web).

## Licencia
GPL-3.0 (ver [LICENSE](LICENSE)); el motor de trazado preciso usa potrace (GPLv2+).
Componentes de terceros en [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
