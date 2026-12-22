# Cambios

## 1.2.0 — 2026-12-22
- «Todas (N) en ZIP»: exporta todas las pestañas a la vez, cada una con sus ediciones, en el formato y
  opciones elegidos.
- App de escritorio: descargar los modelos de IA fallaba con CERTIFICATE_VERIFY_FAILED; ahora usa los
  certificados de certifi.
- SVG con sólo el alto indicado ignoraba el tamaño pedido.
- Pruebas de exportación: cada formato con cada unidad, tamaño, ajuste, estilo, alineación, versión SVG,
  nivel DXF y opciones de trazo, validado con lectores independientes; y el ZIP del navegador.

## 1.1.1 — 2026-12-22
- Cada pestaña guarda sus propios ajustes (colores, calidad, fondo, IA…); al cambiar de pestaña se restauran
  sin volver a vectorizar, y no quedan selecciones ni paleta de la pestaña anterior.
- El botón de cerrar pestaña ya no se ve cortado.

## 1.1.0 — 2026-12-22
- Pestañas: abre varias imágenes a la vez (botón «Abrir imagen», ⌘O, arrastrar o pegar, también varias juntas);
  cada pestaña conserva su resultado y sus ediciones y se vectoriza en segundo plano.
- Tras guardar o descargar se vuelve automáticamente al editor.

## 1.0.1 — 2026-12-22
- App de escritorio: «Descargar» abría el vector a pantalla completa en vez del diálogo «Guardar como».
  La política de seguridad de la página impedía a pywebview crear su puente; ahora se permite sólo en la app,
  y la interfaz nunca usa en la app el enlace de descarga del navegador.

## 1.0.0 — 2026-12-22
Primera versión oficial.

- Vectorizado a SVG, PDF, EPS, DXF y PNG con ajuste geométrico: rectas exactas, esquinas vivas,
  círculos perfectos y curvas Bézier suaves; colores vecinos comparten el mismo borde (sin rendijas).
- Paleta automática o de N colores, paleta fija, degradados suaves y modo **Alta fidelidad**.
- **Quitar fondo** detectando el fondo antes de la paleta, con halos de JPEG/IA y huecos interiores.
- Mejora opcional con IA (Real-ESRGAN, modelos Ligero y Completo) descargable desde la app.
- App de escritorio para Mac y Windows; versión web en Docker (Hugging Face Spaces).
- Robustez: imágenes enormes, corruptas o con ruido extremo responden con un error claro o pasan al
  motor rápido; errores siempre en JSON; trabajos simultáneos limitados; cabeceras de seguridad.
