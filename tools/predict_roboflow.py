#!/usr/bin/env python
# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Roda o modelo JÁ TREINADO no Roboflow e imprime classe → confiança → box.

Nada de peso local, nada de ultralytics: a imagem sai daqui, vai para a API
hospedada do Roboflow e volta como JSON. O modelo é o
BAC_HIEN_CONSTRUCTION_SAFETY_2024 versão 1 (RF-DETR Small, classes Helmet,
No-Helmet, Person).

    ./venv-roboflow/bin/python tools/predict_roboflow.py foto.jpg
    ./venv-roboflow/bin/python tools/predict_roboflow.py foto.jpg --save
    ./venv-roboflow/bin/python tools/predict_roboflow.py foto.jpg --raw --conf 0.5

A chave sai de ROBOFLOW_API_KEY no .env da raiz — nunca do código.
Este arquivo é o par hospedado de tools/predict_epi.py (que é local/YOLO) e
não toca em nada dele.
"""

import argparse
import base64
import json
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL")

import requests  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# id do modelo treinado, não o slug do dataset em ROBOFLOW_PROJECT (que aponta
# para outro projeto em algumas cópias do .env). Sobrescreva por --model/--version
# ou pelas variáveis ROBOFLOW_MODEL_ID / ROBOFLOW_MODEL_VERSION.
DEFAULT_MODEL_ID = "bac_hien_construction_safety_2024-m4llg"
DEFAULT_VERSION = "1"
DEFAULT_WORKSPACE = "gabriels-workspace-kgcef"

API_BASE = "https://api.roboflow.com"
SERVERLESS_BASE = "https://serverless.roboflow.com"

# cores do painel do Roboflow, para as boxes de --save baterem com o que o
# usuário vê no site
CLASS_COLORS = {
    "Person": (134, 34, 255),
    "Helmet": (254, 0, 86),
    "No-Helmet": (0, 255, 206),
}
FALLBACK_COLOR = (255, 190, 0)

RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


# --------------------------------------------------------------------------- erros


class RoboflowError(RuntimeError):
    """Qualquer falha ao falar com o Roboflow."""


class RoboflowAuthError(RoboflowError):
    """401/403 — chave ausente, errada ou sem acesso ao workspace."""


class RoboflowCreditError(RoboflowError):
    """402 — o workspace não pode gastar créditos de inferência agora."""


class RoboflowNotFoundError(RoboflowError):
    """404 — modelo/versão inexistente ou ainda não treinada."""


class RoboflowTimeoutError(RoboflowError):
    """Estourou o timeout em todas as tentativas."""


class RoboflowServerError(RoboflowError):
    """5xx/429 persistente depois de todos os retries."""


class RoboflowResponseError(RoboflowError):
    """Respondeu 200 mas em um formato que este parser não reconhece."""


def _scrub(text: str, api_key: str) -> str:
    """Nunca deixar a chave vazar para stdout/stderr."""
    return text.replace(api_key, "***API_KEY***") if api_key else text


def _raise_for_status(response, api_key: str) -> None:
    body = _scrub(response.text, api_key)[:600]
    status = response.status_code
    if status in (401, 403):
        raise RoboflowAuthError(f"HTTP {status} — chave rejeitada.\n{body}")
    if status == 402:
        raise RoboflowCreditError(
            f"HTTP 402 — o workspace está sem créditos de inferência hospedada.\n{body}\n"
            "Ajuste o limite/billing em https://app.roboflow.com/settings/plan e rode de novo."
        )
    if status == 404:
        raise RoboflowNotFoundError(f"HTTP 404 — modelo ou versão não encontrada.\n{body}")
    raise RoboflowError(f"HTTP {status}\n{body}")


# --------------------------------------------------------------------------- http


def request_with_retry(
    method: str,
    url: str,
    *,
    api_key: str,
    timeout: float,
    retries: int,
    backoff: float,
    **kwargs,
):
    """Uma chamada HTTP com timeout, retries e backoff exponencial.

    Só repete o que faz sentido repetir: timeout, queda de conexão, 429 e 5xx.
    Erro de chave, de crédito ou de modelo inexistente falha na hora — repetir
    não muda a resposta.
    """
    last_error = None

    for attempt in range(1, retries + 1):
        try:
            response = requests.request(method, url, timeout=timeout, **kwargs)
        except requests.Timeout:
            last_error = RoboflowTimeoutError(f"timeout de {timeout}s em {_scrub(url, api_key)}")
        except requests.RequestException as exc:
            last_error = RoboflowError(f"falha de conexão: {exc}")
        else:
            if response.status_code == 200:
                return response
            if response.status_code not in RETRY_STATUS:
                _raise_for_status(response, api_key)
            last_error = RoboflowServerError(
                f"HTTP {response.status_code}\n{_scrub(response.text, api_key)[:400]}"
            )

        if attempt < retries:
            delay = backoff * (2 ** (attempt - 1))
            print(
                f"  tentativa {attempt}/{retries} falhou ({last_error}); "
                f"nova tentativa em {delay:.1f}s",
                file=sys.stderr,
            )
            time.sleep(delay)

    raise last_error  # type: ignore[misc]


def resolve_endpoint(model_id: str, version: str, workspace: str, api_key: str, **http) -> str:
    """Pergunta ao Roboflow qual é o endpoint real desta versão.

    A resposta de GET /{workspace}/{project}/{version} traz version.model.endpoint,
    que é a URL oficial do modelo treinado. Consultar metadados não gasta crédito
    de inferência, e evita chutar a URL.
    """
    url = f"{API_BASE}/{workspace}/{model_id}/{version}"
    response = request_with_retry(
        "GET", url, api_key=api_key, params={"api_key": api_key}, **http
    )
    data = response.json()
    model = (data.get("version") or {}).get("model") or {}
    endpoint = model.get("endpoint")
    if not endpoint:
        raise RoboflowNotFoundError(
            f"A versão {version} de {model_id} não tem modelo treinado/publicado "
            f"(sem version.model.endpoint). Treine ou publique a versão no painel."
        )
    kind = (data.get("version") or {}).get("modelType", "?")
    print(f"modelo   : {model.get('id', model_id)}   ({kind})")
    print(f"endpoint : {endpoint}")
    return endpoint


def infer(endpoint: str, image: Path, api_key: str, conf: float, overlap: float, **http) -> dict:
    """Manda a imagem em base64 e devolve o JSON cru da API."""
    payload = base64.b64encode(image.read_bytes())
    response = request_with_retry(
        "POST",
        endpoint,
        api_key=api_key,
        params={
            "api_key": api_key,
            "confidence": round(conf * 100),   # a API hospedada usa 0-100
            "overlap": round(overlap * 100),
            "format": "json",
        },
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        **http,
    )
    try:
        return response.json()
    except ValueError as exc:
        raise RoboflowResponseError(
            f"resposta não é JSON: {_scrub(response.text, api_key)[:400]}"
        ) from exc


# --------------------------------------------------------------------------- parser


def parse_detections(data: dict) -> tuple[list[dict], tuple[int, int]]:
    """Converte a resposta de object detection do Roboflow em x1,y1,x2,y2.

    O formato hospedado devolve o centro da box (x, y) mais width/height, em
    pixels da imagem já auto-orientada; image.width/height dizem em que escala
    esses números estão. Qualquer campo faltando vira erro em vez de palpite.
    """
    if not isinstance(data, dict) or "predictions" not in data:
        raise RoboflowResponseError(
            "resposta sem a chave 'predictions'; use --raw para ver o JSON completo:\n"
            + json.dumps(data, indent=2)[:800]
        )

    image_info = data.get("image") or {}
    try:
        source_size = (int(image_info["width"]), int(image_info["height"]))
    except (KeyError, TypeError, ValueError):
        source_size = (0, 0)

    detections = []
    for raw in data["predictions"]:
        try:
            cx, cy = float(raw["x"]), float(raw["y"])
            w, h = float(raw["width"]), float(raw["height"])
            detections.append(
                {
                    "class": str(raw.get("class", "?")),
                    "confidence": float(raw["confidence"]),
                    "box": (
                        round(cx - w / 2),
                        round(cy - h / 2),
                        round(cx + w / 2),
                        round(cy + h / 2),
                    ),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RoboflowResponseError(
                f"predição em formato inesperado ({exc}): {json.dumps(raw)[:300]}"
            ) from exc

    return detections, source_size


def render(detections: list[dict]) -> None:
    if not detections:
        print("\n(nenhuma detecção acima do limiar)")
        return

    # Person primeiro, depois os EPIs por confiança — mesma leitura de predict_epi.py
    rows = sorted(detections, key=lambda d: (d["class"] != "Person", -d["confidence"]))
    width = max(len(d["class"]) for d in rows)

    print()
    for d in rows:
        x1, y1, x2, y2 = d["box"]
        print(
            f"  {d['class']:<{width}} → {d['confidence'] * 100:5.1f}%"
            f"   box [{x1:>5} {y1:>5} {x2:>5} {y2:>5}]"
        )

    counts = Counter(d["class"] for d in rows)
    print(f"\n  total: {dict(counts)}   ({len(rows)} detecções)")


def draw(image_path: Path, detections: list[dict], source_size: tuple[int, int]) -> Path:
    """Grava uma cópia com as boxes que o Roboflow devolveu."""
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError as exc:
        raise RoboflowError(
            "--save precisa do Pillow:  ./venv-roboflow/bin/pip install pillow"
        ) from exc

    # a API aplica auto-orient antes de inferir; fazer o mesmo aqui mantém as
    # boxes no lugar em fotos de celular com EXIF de rotação
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")

    scale_x = image.width / source_size[0] if source_size[0] else 1.0
    scale_y = image.height / source_size[1] if source_size[1] else 1.0

    canvas = ImageDraw.Draw(image)
    line = max(2, round(min(image.size) / 300))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", max(14, round(min(image.size) / 45)))
    except OSError:
        font = ImageFont.load_default()

    for d in detections:
        x1, y1, x2, y2 = d["box"]
        box = (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)
        color = CLASS_COLORS.get(d["class"], FALLBACK_COLOR)
        canvas.rectangle(box, outline=color, width=line)

        label = f"{d['class']} {d['confidence'] * 100:.1f}%"
        text_box = canvas.textbbox((0, 0), label, font=font)
        tw, th = text_box[2] - text_box[0], text_box[3] - text_box[1]
        top = max(0, box[1] - th - 2 * line)
        canvas.rectangle((box[0], top, box[0] + tw + 2 * line, top + th + 2 * line), fill=color)
        canvas.text((box[0] + line, top + line), label, fill=(0, 0, 0), font=font)

    out_dir = BASE_DIR / "runs" / "roboflow_predict"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_path.stem}_roboflow.jpg"
    image.save(out_path, quality=92)
    return out_path


# --------------------------------------------------------------------------- cli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("image", help="caminho de uma imagem local")
    parser.add_argument("--model", default=os.getenv("ROBOFLOW_MODEL_ID") or DEFAULT_MODEL_ID)
    parser.add_argument("--version", default=os.getenv("ROBOFLOW_MODEL_VERSION") or DEFAULT_VERSION)
    parser.add_argument("--conf", type=float, default=0.80, help="confiança mínima 0-1 (padrão 80%%)")
    parser.add_argument("--overlap", type=float, default=0.30, help="NMS 0-1")
    parser.add_argument("--save", action="store_true", help="grava cópia com as boxes")
    parser.add_argument("--raw", action="store_true", help="imprime o JSON cru da API")
    parser.add_argument("--timeout", type=float, default=30.0, help="segundos por tentativa")
    parser.add_argument("--retries", type=int, default=3, help="tentativas por chamada")
    parser.add_argument("--backoff", type=float, default=1.5, help="base do backoff, em segundos")
    parser.add_argument(
        "--endpoint",
        help="pula a consulta de metadados e usa esta URL de inferência direto",
    )
    args = parser.parse_args()

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        sys.exit(f"Imagem não encontrada: {image_path}")

    api_key = (os.getenv("ROBOFLOW_API_KEY") or "").strip()
    if not api_key:
        sys.exit(
            f"ROBOFLOW_API_KEY não está definida em {BASE_DIR / '.env'}.\n"
            "Pegue a chave privada em https://app.roboflow.com/settings/api"
        )

    workspace = (os.getenv("ROBOFLOW_WORKSPACE") or DEFAULT_WORKSPACE).strip()
    http = {"timeout": args.timeout, "retries": args.retries, "backoff": args.backoff}

    print(f"imagem   : {image_path.name}")
    try:
        endpoint = args.endpoint or resolve_endpoint(
            args.model, args.version, workspace, api_key, **http
        )
        print(f"conf     : {args.conf}   overlap: {args.overlap}   timeout: {args.timeout}s")

        started = time.perf_counter()
        data = infer(endpoint, image_path, api_key, args.conf, args.overlap, **http)
        elapsed = time.perf_counter() - started

        if args.raw:
            print("\n--- resposta crua ---")
            print(_scrub(json.dumps(data, indent=2, ensure_ascii=False), api_key))
            print("--- fim ---")

        detections, source_size = parse_detections(data)
        print(f"resposta : {elapsed:.2f}s   imagem na API: {source_size[0]}x{source_size[1]}")
        render(detections)

        if args.save:
            print(f"\nanotada em: {draw(image_path, detections, source_size)}")

    except RoboflowError as exc:
        sys.exit(f"\n{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
