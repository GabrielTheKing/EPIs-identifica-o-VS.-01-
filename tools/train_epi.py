#!/usr/bin/env python
# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Treina o detector de EPI localmente a partir do dataset exportado do Roboflow.

Roda no venv PRINCIPAL (ultralytics + torch), não no venv-roboflow.

    # 1. baixar a versão gerada (venv-roboflow)
    ./venv-roboflow/bin/python tools/roboflow_conn.py download 1

    # 2. treinar (venv principal)
    ./venv/bin/python tools/train_epi.py

Ao final, copia o melhor checkpoint para models/epi_<run>.pt e confere o
mAP@50 de cada classe contra os limiares de aceitação da v1.
"""

import argparse
import shutil
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import torch  # noqa: E402
import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent

# Limiares de aceitação da v1 (§ 09 do manual de anotação). Classes pequenas
# têm alvo baixo de propósito — é limite de pixels, não de treino.
ACCEPTANCE = {
    "person": 0.90,
    "safety_vest": 0.85,
    "leg_protection": 0.70,
    "glove": 0.55,
    "eye_protection": 0.45,
}


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_classes(data_yaml: Path) -> list:
    with data_yaml.open() as fh:
        spec = yaml.safe_load(fh)
    names = spec.get("names", [])
    if isinstance(names, dict):  # formato {0: 'person', ...}
        names = [names[k] for k in sorted(names)]
    return names


def report(metrics, names: dict) -> bool:
    """Imprime mAP@50 por classe contra os limiares. Devolve True se tudo passou."""
    box = metrics.box
    print("\n" + "=" * 62)
    print(f"{'classe':<20}{'mAP@50':>9}{'alvo':>8}{'precisão':>11}{'recall':>9}")
    print("-" * 62)

    all_passed = True
    for i, class_index in enumerate(metrics.ap_class_index):
        name = names[int(class_index)]
        precision, recall, ap50, _ = box.class_result(i)
        target = ACCEPTANCE.get(name)

        if target is None:
            verdict = ""
        elif ap50 >= target:
            verdict = ""
        else:
            verdict = "  ABAIXO"
            all_passed = False

        target_text = f"{target:.2f}" if target else "—"
        print(
            f"{name:<20}{ap50:>9.3f}{target_text:>8}"
            f"{precision:>11.3f}{recall:>9.3f}{verdict}"
        )

    print("-" * 62)
    print(f"{'mAP@50 geral':<20}{box.map50:>9.3f}")
    print(f"{'mAP@50-95 geral':<20}{box.map:>9.3f}")
    print("=" * 62)

    if not all_passed:
        print(
            "\nClasses abaixo do alvo. Antes de anotar mais imagens, verifique:\n"
            "  · glove / eye_protection abaixo   → limite de pixels, não de dados.\n"
            "    Teste imgsz 1280 ou tiling 2x2. Se não subir, é o estágio 2\n"
            "    (recortar person e rodar o detector de EPI sobre o recorte).\n"
            "  · person abaixo de 0.90           → problema de anotação, não de modelo.\n"
            "  · leg_protection muito baixo      → a definição da classe está ambígua."
        )
    return all_passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--data",
        default=str(BASE_DIR / "datasets" / "epi" / "data.yaml"),
        help="data.yaml exportado do Roboflow",
    )
    parser.add_argument("--model", default="yolov8s.pt", help="checkpoint inicial")
    parser.add_argument("--imgsz", type=int, default=960, help="resolução de treino")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8, help="-1 para automático (só CUDA)")
    parser.add_argument("--device", default="auto", help="auto | mps | cpu | 0")
    parser.add_argument("--name", default="epi_v1", help="nome da run")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    data_yaml = Path(args.data).expanduser().resolve()
    if not data_yaml.exists():
        sys.exit(
            f"data.yaml não encontrado em {data_yaml}\n"
            f"Baixe a versão antes:\n"
            f"  ./venv-roboflow/bin/python tools/roboflow_conn.py download 1"
        )

    classes = read_classes(data_yaml)
    device = pick_device(args.device)

    print(f"dataset  : {data_yaml}")
    print(f"classes  : {len(classes)} → {classes}")
    print(f"modelo   : {args.model}")
    print(f"imgsz    : {args.imgsz}   epochs: {args.epochs}   batch: {args.batch}")
    print(f"device   : {device}")

    unknown = [c for c in classes if c not in ACCEPTANCE]
    if unknown:
        print(f"\nsem limiar definido para: {unknown} (serão treinadas e reportadas mesmo assim)")

    if device == "mps":
        print(
            "\nMPS: o treino roda, mas é bem mais lento que CUDA. Com ~500 imagens\n"
            "a 960px, espere algumas horas. Para uma primeira leitura rápida use\n"
            "--imgsz 640 --epochs 40."
        )

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=str(BASE_DIR / "runs" / "epi"),
        name=args.name,
        exist_ok=True,
        patience=30,
        # A augmentation geométrica e de cor já foi aplicada no Roboflow
        # (§ 07 do manual). Desligamos aqui o que destruiria a pista de cor
        # do colete de alta visibilidade.
        hsv_h=0.0,
        hsv_s=0.4,
        hsv_v=0.4,
        fliplr=0.5,
        flipud=0.0,
        degrees=0.0,
        mosaic=1.0,
        close_mosaic=10,
    )

    metrics = model.val(
        data=str(data_yaml),
        imgsz=args.imgsz,
        device=device,
        project=str(BASE_DIR / "runs" / "epi"),
        name=f"{args.name}_val",
        exist_ok=True,
    )
    passed = report(metrics, model.names)

    weights = BASE_DIR / "runs" / "epi" / args.name / "weights" / "best.pt"
    if weights.exists():
        models_dir = BASE_DIR / "models"
        models_dir.mkdir(exist_ok=True)
        destination = models_dir / f"{args.name}.pt"
        shutil.copy2(weights, destination)
        print(f"\npesos    : {destination}")
        print(f"testar   : ./venv/bin/python tools/predict_epi.py <imagem> --model {destination}")

    sys.exit(0 if passed else 2)


if __name__ == "__main__":
    main()
