# GuardAI EPI — Detecção de Equipamentos de Proteção Individual

Sistema de visão computacional que identifica, pelas câmeras, pessoas **sem os EPIs exigidos** (capacete, colete, botas, luvas, óculos etc.) e registra as ocorrências num painel web para revisão.

> **Licença:** GNU Affero General Public License v3.0 (AGPL-3.0). Veja [LICENSE](LICENSE).

## Como funciona

1. A câmera é lida pelo backend (OpenCV).
2. Um modelo YOLO detecta as **pessoas** na cena (`yolov8n.pt`, pré-treinado em COCO).
3. Um segundo modelo YOLO, treinado para EPI (`models/epi_v1.pt`), verifica os equipamentos de cada pessoa.
4. Quando falta um EPI exigido por vários quadros seguidos, o sistema registra uma ocorrência.
5. O dashboard mostra o vídeo ao vivo, o status de conformidade e as ocorrências.

## Estrutura

```
backend/      API FastAPI, detector, regras de detecção e banco (SQLite)
frontend/     Dashboard web (HTML, CSS, JS)
models/       Pesos treinados do detector de EPI
tools/        Scripts de treino, inferência e integração com o Roboflow
guardai.py    Versão de linha de comando (sem dashboard)
```

## Requisitos

- Python 3.9 ou superior
- Uma câmera (webcam USB ou câmera embutida)
- GPU NVIDIA é opcional (acelera a inferência e o treino)

## Instalação

```bash
git clone https://github.com/GabrielTheKing/EPIs-identifica-o-VS.-01-.git
cd EPIs-identifica-o-VS.-01-
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Configuração

Copie o arquivo de exemplo e ajuste se precisar:

```bash
cp .env.example .env
```

Principais variáveis:

| Variável | Padrão | Para quê |
|---|---|---|
| `CAMERA_INDEX` | `0` | Qual câmera usar |
| `PERSON_MODEL` | `yolov8n.pt` | Modelo de detecção de pessoas |
| `EPI_MODEL` | `models/epi_v1.pt` | Modelo de detecção de EPI |
| `REQUIRED_PPE` | `Capacete` | EPIs cobrados de cada pessoa, separados por vírgula |
| `ROBOFLOW_API_KEY` | (vazio) | Só para os scripts de dataset em `tools/` |

**Nunca publique o seu `.env`.** Ele está no `.gitignore` porque pode conter a chave privada do Roboflow.

## Executar

```bash
uvicorn backend.main:app --reload
```

Depois abra `http://127.0.0.1:8000` no navegador.

Versão de linha de comando, sem dashboard:

```bash
python guardai.py
```

## Treinar o detector de EPI

O dataset é gerenciado no Roboflow. Com `ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE` e `ROBOFLOW_PROJECT` definidos no `.env`:

```bash
# 1. Baixar a versão do dataset (em um venv separado, com o pacote roboflow)
python tools/roboflow_conn.py download 1

# 2. Treinar
python tools/train_epi.py --model yolov8s.pt --name epi_v1
```

O modelo treinado deve ser copiado para `models/epi_v1.pt` (ou aponte `EPI_MODEL` para ele).

## Modelos incluídos

| Arquivo | O que é |
|---|---|
| `yolov8n.pt` | Detecção de pessoas (pesos COCO da Ultralytics) |
| `yolov8s.pt` | Ponto de partida para o treino do detector de EPI |
| `models/epi_v1.pt` | Detector de EPI (10 classes: Bota, Calça, Capacete, Cinto, Jaqueta, Luvas, Macacão, Máscara, Óculos, Protetor Auricular) |
| `models/epi/principal.pt` e `models/epi/botas.pt` | Modelos usados em `tools/predict_epi_dual.py` |

Todos os pesos derivados da Ultralytics YOLO também são distribuídos sob a AGPL-3.0.

## Privacidade (LGPD)

O sistema não faz reconhecimento facial. As imagens de evidência e o banco de ocorrências (`guardai.db`) ficam apenas na máquina onde o sistema roda e não fazem parte deste repositório.

## Licença

Copyright (C) 2026 Gabriel Telles e colaboradores.

Este programa é software livre: você pode redistribuí-lo e/ou modificá-lo sob os termos da **GNU Affero General Public License**, versão 3 ou (a seu critério) qualquer versão posterior, publicada pela Free Software Foundation. Ele é distribuído **sem nenhuma garantia**. Veja o arquivo [LICENSE](LICENSE).

Se você executar uma versão modificada deste sistema e disponibilizá-la para usuários pela rede, a AGPL-3.0 exige que você ofereça a eles o código-fonte da sua versão. O dashboard já traz um link "Código-fonte" para isso.

## Créditos

This project utilizes code from [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), licensed under AGPL-3.0.

Componentes, datasets e mídias de terceiros estão listados em [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
