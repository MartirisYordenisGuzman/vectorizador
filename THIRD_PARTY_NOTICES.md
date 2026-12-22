# Componentes de terceros

| Componente | Uso | Licencia |
|---|---|---|
| [potrace / potracer](https://github.com/tatarize/potrace) | trazado preciso | GPLv2+ |
| [vtracer](https://github.com/visioncortex/vtracer) | trazado rápido | MIT o Apache-2.0 |
| [OpenCV](https://opencv.org) | procesado de imagen | Apache-2.0 |
| [NumPy](https://numpy.org) | cálculo | BSD-3-Clause |
| [Pillow](https://python-pillow.org) | lectura de imágenes | MIT-CMU (HPND) |
| [ezdxf](https://github.com/mozman/ezdxf) | exportación DXF | MIT |
| [pywebview](https://pywebview.flowrl.com) | ventana de la app de escritorio | BSD-3-Clause |
| [PyInstaller](https://pyinstaller.org) | empaquetado de la app | GPLv2 con excepción para apps empaquetadas |
| [certifi](https://github.com/certifi/python-certifi) | certificados para descargar los modelos de IA | MPL-2.0 |
| [Real-ESRGAN ncnn Vulkan](https://github.com/xinntao/Real-ESRGAN) y sus modelos | mejora con IA (opcional) | BSD-3-Clause |
| [ncnn](https://github.com/Tencent/ncnn) | motor de inferencia de Real-ESRGAN | BSD-3-Clause |

La versión web incluye el ejecutable y el modelo Ligero de Real-ESRGAN tal como se publican en
`xinntao/Real-ESRGAN` v0.2.5.0 (verificados con SHA-256). La app de escritorio sólo los descarga
si el usuario lo pide.

## Real-ESRGAN — BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted
provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions
   and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of
   conditions and the following disclaimer in the documentation and/or other materials provided
   with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to
   endorse or promote products derived from this software without specific prior written
   permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
