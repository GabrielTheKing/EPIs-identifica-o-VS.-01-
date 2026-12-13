#!/usr/bin/env python
# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Roda o detector de EPI e imprime classe → confiança por detecção.

Meta desta etapa do projeto, e nada além dela:

    IMAGEM → PERSON DETECTADA → EPIs DETECTADOS → BOUNDING BOXES → CONFIDENCE

Deliberadamente NÃO faz associação pessoa/EPI, tracking, validação temporal
nem julgamento de conformidade. Isso vem depois, e só depois que os números
abaixo forem confiáveis.

    ./venv/bin/python tools/predict_epi.py foto.jpg
    ./venv/bin/python tools/predict_epi.py ./fotos --conf 0.5   # baixa o corte padrão de 0.80
    ./venv/bin/python tools/predict_epi.py 0 --show          # webcam
"""

import argparse
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = BASE_DIR / "models" / "epi_v1.pt"


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def render(result, names: dict, frame_label: str) -> None:
    boxes = result.boxes
    print(f"\n{frame_label}")

    if boxes is None or len(boxes) == 0:
        print("  (nenhuma detecção)")
        return

    rows = []
    for box in boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        x1, y1, x2, y2 = (round(v) for v in box.xyxy[0].tolist())
        rows.append((names[class_id], confidence, (x1, y1, x2, y2)))

    # person primeiro, depois os EPIs por confiança — espelha a leitura humana
    rows.sort(key=lambda r: (r[0] != "person", -r[1]))

    width = max(len(r[0]) for r in rows)
    for name, confidence, (x1, y1, x2, y2) in rows:
        print(
            f"  {name:<{width}} → {confidence * 100:5.1f}%"
            f"   box [{x1:>5} {y1:>5} {x2:>5} {y2:>5}]"
        )

    counts = Counter(name for name, _, _ in rows)
    print(f"  {'':<{width}}   {dict(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", help="imagem, pasta, vídeo ou índice de webcam (0)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--conf", type=float, default=0.80, help="confiança mínima (padrão 80%%)")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save", action="store_true", help="grava imagens anotadas")
    parser.add_argument("--show", action="store_true", help="abre janela (webcam/vídeo)")
    args = parser.parse_args()

    weights = Path(args.model)
    if not weights.exists():
        sys.exit(
            f"Modelo não encontrado: {weights}\n"
            f"Treine antes:  ./venv/bin/python tools/train_epi.py"
        )

    model = YOLO(str(weights))
    device = pick_device(args.device)

    print(f"modelo : {weights.name}")
    print(f"classes: {list(model.names.values())}")
    print(f"conf   : {args.conf}   imgsz: {args.imgsz}   device: {device}")

    source = int(args.source) if args.source.isdigit() else args.source

    results = model.predict(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=device,
        stream=True,
        save=args.save,
        show=args.show,
        project=str(BASE_DIR / "runs" / "epi_predict"),
        name="latest",
        exist_ok=True,
        verbose=False,
    )

    total = Counter()
    for index, result in enumerate(results):
        label = Path(result.path).name if isinstance(result.path, str) else f"frame {index}"
        render(result, model.names, label)
        if result.boxes is not None:
            total.update(model.names[int(b.cls.item())] for b in result.boxes)

    print("\n" + "-" * 40)
    print("total de detecções:")
    for name, count in sorted(total.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<18} {count}")
    if args.save:
        print(f"\nanotadas em: {BASE_DIR / 'runs' / 'epi_predict' / 'latest'}")


if __name__ == "__main__":
    main()
