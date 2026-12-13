# Licenças de terceiros

Este projeto é distribuído sob a AGPL-3.0 (veja [LICENSE](LICENSE)). Ele usa os componentes abaixo, cada um com a sua própria licença.

## Bibliotecas Python (requirements.txt)

| Componente | Licença | Projeto |
|---|---|---|
| Ultralytics YOLO (`ultralytics`) | AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| FastAPI | MIT | https://github.com/fastapi/fastapi |
| Uvicorn | BSD-3-Clause | https://github.com/encode/uvicorn |
| python-dotenv | BSD-3-Clause | https://github.com/theskumar/python-dotenv |
| Pydantic | MIT | https://github.com/pydantic/pydantic |
| OpenCV (`opencv-python`) | Apache-2.0 (biblioteca) / MIT (pacote Python) | https://github.com/opencv/opencv-python |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy |
| PyTorch (`torch`) | BSD-3-Clause | https://github.com/pytorch/pytorch |
| torchvision | BSD-3-Clause | https://github.com/pytorch/vision |
| Roboflow SDK (`roboflow`, só nos scripts de `tools/`) | Apache-2.0 | https://github.com/roboflow/roboflow-python |

Todas essas licenças são compatíveis com a AGPL-3.0.

## Modelos

| Arquivo | Origem | Licença |
|---|---|---|
| `yolov8n.pt`, `yolov8s.pt` | Pesos pré-treinados da Ultralytics (COCO) | AGPL-3.0 |
| `models/epi_v1.pt`, `models/epi/principal.pt`, `models/epi/botas.pt` | Treinados por este projeto com Ultralytics YOLO | AGPL-3.0 |

## Datasets de treino

Os datasets não são distribuídos neste repositório. Os modelos de EPI foram treinados com:

| Dataset | Fonte | Licença |
|---|---|---|
| bac_hien_construction_safety_2024 | Roboflow Universe | **A CONFERIR** na página do dataset |
| <!-- adicionar os demais datasets usados no treino --> | | |

## Mídias do dashboard

Os vídeos de demonstração do dashboard (`frontend/dashboard.html`) são carregados do Pixabay e seguem a [Licença de Conteúdo do Pixabay](https://pixabay.com/service/license-summary/):

- https://cdn.pixabay.com/video/2023/11/22/190159-887495581_large.mp4
- https://cdn.pixabay.com/video/2020/06/01/40818-426939516_large.mp4
- https://cdn.pixabay.com/video/2024/06/06/215610_large.mp4
- https://cdn.pixabay.com/video/2019/01/19/20837-312432073_large.mp4
- https://cdn.pixabay.com/video/2021/08/17/85427-588675539_large.mp4
