from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
import uvicorn
import cv2
from ultralytics import YOLO

app = FastAPI()

print("Carregando modelo...")
model = YOLO("yolov8n.pt")

print("Abrindo webcam...")

# Tenta vários índices e backends
camera = None

for idx in [0, 1, 2, 3]:
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)

    if cap.isOpened():
        camera = cap
        print(f"Webcam encontrada no índice {idx}")
        break

if camera is None:
    for idx in [0, 1, 2, 3]:
        cap = cv2.VideoCapture(idx)

        if cap.isOpened():
            camera = cap
            print(f"Webcam encontrada no índice {idx}")
            break

if camera is None:
    raise Exception(
        "Nenhuma webcam encontrada. Feche Discord, Zoom, OBS e Camera do Windows."
    )


def generate_frames():
    while True:
        success, frame = camera.read()

        if not success:
            continue

        results = model(frame, verbose=False)

        annotated = results[0].plot()

        _, buffer = cv2.imencode(".jpg", annotated)

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>GuardAI</title>
        <style>
            body{
                background:#111;
                color:white;
                text-align:center;
                font-family:Arial;
            }
            img{
                width:90%;
                max-width:1200px;
                border-radius:10px;
                margin-top:20px;
            }
        </style>
    </head>
    <body>
        <h1>GuardAI - Monitoramento Inteligente</h1>
        <img src="/video">
    </body>
    </html>
    """


@app.get("/video")
def video():
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)