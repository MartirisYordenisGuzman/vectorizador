# Cambios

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
