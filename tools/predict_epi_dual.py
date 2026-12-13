# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
from ultralytics import YOLO
import cv2
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()

parser.add_argument("source", nargs="?", default="0")
parser.add_argument("--conf-main", type=float, default=0.35)
parser.add_argument("--conf-boots", type=float, default=0.30)
parser.add_argument("--imgsz-main", type=int, default=640)
parser.add_argument("--imgsz-boots", type=int, default=960)
parser.add_argument("--device", default="cpu")

args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]

MAIN_MODEL = ROOT / "models/epi/principal.pt"
BOOTS_MODEL = ROOT / "models/epi/botas.pt"

print("Carregando modelo principal:")
print(MAIN_MODEL)

print("\nCarregando modelo de botas:")
print(BOOTS_MODEL)

main_model = YOLO(str(MAIN_MODEL))
boots_model = YOLO(str(BOOTS_MODEL))

print("\nClasses principais:", main_model.names)
print("Classes botas:", boots_model.names)

source = int(args.source) if args.source.isdigit() else args.source

cap = cv2.VideoCapture(source)

if not cap.isOpened():
    raise RuntimeError("Não foi possível abrir a câmera.")

def draw_results(frame, result, prefix=""):
    if result.boxes is None:
        return

    for box in result.boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        cls = int(box.cls[0].cpu().item())
        conf = float(box.conf[0].cpu().item())

        x1, y1, x2, y2 = xyxy

        name = result.names[cls]

        label = f"{prefix}{name} {conf:.2f}"

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

print("\nDetector iniciado.")
print("Pressione Q para sair.")

while True:
    ok, frame = cap.read()

    if not ok:
        break

    original = frame.copy()

    main_results = main_model.predict(
        original,
        conf=args.conf_main,
        imgsz=args.imgsz_main,
        device=args.device,
        verbose=False
    )

    boots_results = boots_model.predict(
        original,
        conf=args.conf_boots,
        imgsz=args.imgsz_boots,
        device=args.device,
        verbose=False
    )

    output = original.copy()

    draw_results(
        output,
        main_results[0]
    )

    draw_results(
        output,
        boots_results[0]
    )

    cv2.imshow("EPI DUAL - Principal + Botas", output)

    key = cv2.waitKey(1) & 0xFF

    if key in [ord("q"), ord("Q")]:
        break

cap.release()
cv2.destroyAllWindows()
