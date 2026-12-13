#!/usr/bin/env python
# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conformidade de EPI na câmera, por linha de comando.

O par deste arquivo é tools/predict_epi.py, que só imprime classe → confiança
e deliberadamente não julga nada. Aqui é o passo seguinte, com as mesmas
cinco regras que backend/detector.py executa no app web:

    1. confiança mínima          → CONF_MINIMA_EPI (40%, ver README seção 7)
    2. associação pessoa/EPI     → SOBREPOSICAO_PESSOA
    3. confirmação temporal      → FRAMES_CONFIRMACAO frames seguidos sem o
                                   EPI antes de alertar, por pessoa rastreada
    4. desenho por estado        → verde conforme, amarelo verificando,
                                   vermelho violação confirmada
    5. painel + nível de risco   → mesmas três faixas de calcular_risco()

As regras 2 e 3 vêm de backend/tracker.py, então não podem divergir do que a
câmera web mostra.

ALTERADO: backend/detector.py e o dashboard também cobram EPI agora. Este
arquivo continua existindo pelo que o backend não faz — imagem solta, pasta,
arquivo de vídeo e parâmetros por linha de comando, sem subir o servidor.

    ./venv/bin/python tools/epi_compliance.py 0 --show
    ./venv/bin/python tools/epi_compliance.py video.mp4 --show
    ./venv/bin/python tools/epi_compliance.py foto.jpg
    ./venv/bin/python tools/epi_compliance.py 0 --show --obrigatorios Capacete,Luvas
"""

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import cv2  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Lógica pura, sem OpenCV/YOLO/FastAPI — o mesmo módulo que o backend usa.
# ALTERADO: a confirmação por pessoa e a associação pessoa/EPI moravam aqui
# em cópia. Agora que backend/detector.py também cobra EPI, as duas passaram
# para backend/tracker.py e este arquivo as importa, para que o alerta da
# câmera web e o da linha de comando não possam divergir.
from backend.tracker import (  # noqa: E402
    PersonTimeTracker,
    PpeConfirmationTracker,
    associate_ppe,
)

# ==========================================================
# CONFIGURAÇÕES — ajuste aqui, sem mexer no resto do código
# ==========================================================

CONF_MINIMA_EPI = 0.40      # ver a seção 7 do README: recall, não precisão
FRAMES_CONFIRMACAO = 5      # frames seguidos sem o EPI antes de alertar
SOBREPOSICAO_PESSOA = 0.50  # quanto da caixa do EPI precisa cair na pessoa

# Itens cobrados de toda pessoa em cena. Cada item adicionado aqui aumenta o
# número de alertas falsos na proporção do recall da classe — ver README.
EPIS_OBRIGATORIOS = ("Capacete",)

CLASSE_PESSOA = 0           # classe "person" no modelo COCO (yolov8n)

MODELO_PESSOA = BASE_DIR / "yolov8n.pt"
MODELO_EPI = BASE_DIR / "models" / "epi_v1.pt"

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

VERDE = (0, 255, 0)
AMARELO = (0, 255, 255)
VERMELHO = (0, 0, 255)
AZUL_EPI = (255, 180, 0)
BRANCO = (255, 255, 255)


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def detectar_pessoas(model, frame, tracker: PersonTimeTracker, agora: float):
    """Roda o modelo COCO com tracking e devolve as pessoas em cena.

    Retorna lista de (person_id, caixa, segundos_em_cena). person_id é None
    enquanto o rastreador ainda não atribuiu um ID — nesse caso a pessoa é
    desenhada, mas não acumula confirmação temporal.
    """
    pessoas = []

    results = model.track(frame, persist=True, classes=[CLASSE_PESSOA], verbose=False)
    boxes = results[0].boxes
    if boxes is None:
        return pessoas

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        person_id = int(box.id[0]) if box.id is not None else None
        elapsed = tracker.update(person_id, agora) if person_id is not None else 0
        pessoas.append((person_id, (x1, y1, x2, y2), elapsed))

    return pessoas


def detectar_epis(model, frame, conf_minima: float, imgsz: int, device: str):
    """Roda o modelo de EPI e aplica a regra 1 (confiança mínima).

    Retorna lista de (caixa, nome, confiança).
    """
    epis = []

    results = model.predict(
        frame, conf=conf_minima, imgsz=imgsz, device=device, verbose=False
    )
    boxes = results[0].boxes
    if boxes is None:
        return epis

    for box in boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        epis.append(((x1, y1, x2, y2), model.names[int(box.cls[0])], conf))

    return epis


def associar_epis(pessoas, epis, limiar: float):
    """Adaptador: desempacota as pessoas e delega para backend.tracker.

    A regra em si (cada EPI vai para a pessoa de maior sobreposição, e só
    para uma, para que dois trabalhadores lado a lado não dividam o mesmo
    capacete) agora é a mesma que backend/detector.py executa.
    """
    return associate_ppe([caixa for _pid, caixa, _elapsed in pessoas], epis, limiar)


def desenhar_epis(annotated, epis) -> None:
    for (x1, y1, x2, y2), nome, conf in epis:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), AZUL_EPI, 2)
        cv2.putText(
            annotated,
            f"{nome} {conf:.2f}",
            (x1, y2 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            AZUL_EPI,
            1,
        )


def desenhar_pessoa(annotated, caixa, person_id, elapsed, faltando, confirmado) -> None:
    """Verde conforme, amarelo verificando, vermelho violação confirmada —
    as mesmas três cores que o detector de armas usava."""
    if not faltando:
        cor, rotulo = VERDE, "EPI OK"
    elif confirmado:
        cor, rotulo = VERMELHO, "SEM " + ", ".join(i.upper() for i in faltando)
    else:
        cor, rotulo = AMARELO, "SEM " + ", ".join(i.upper() for i in faltando) + " (verificando)"

    x1, y1, x2, y2 = caixa
    espessura = 3 if confirmado else 2
    cv2.rectangle(annotated, (x1, y1), (x2, y2), cor, espessura)

    minutos, segundos = divmod(elapsed, 60)
    identificacao = f"ID {person_id} {minutos:02}:{segundos:02}" if person_id is not None else "ID -"

    # pessoa colada no topo do frame: joga os rótulos para dentro da caixa,
    # senão saem fora da imagem e somem
    base = y1 - 8 if y1 >= 36 else y1 + 40
    cv2.putText(annotated, identificacao, (x1, base - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor, 2)
    cv2.putText(annotated, rotulo, (x1, base),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)


def calcular_risco(pessoas: int, violacoes: int):
    """Mesmas três faixas de calcular_risco() do guardai.py, com a violação
    de EPI no lugar da arma como gatilho do nível crítico."""
    if violacoes:
        return "CRITICO", VERMELHO
    if pessoas:
        return "BAIXO", VERDE
    return "BAIXO", VERDE


def desenhar_painel(annotated, pessoas, violacoes, risco, cor_risco, obrigatorios) -> None:
    """Faixa de alerta primeiro, painel abaixo dela.

    O guardai.py desenha o painel em cima e a faixa por cima do painel, o que
    esconde "Pessoas" e "Sem EPI" exatamente no frame em que o alerta dispara
    — que é quando esses dois números importam. Aqui a faixa vem antes e o
    painel desce para caber sob ela.
    """
    critico = risco == "CRITICO"

    if critico:
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 70), VERMELHO, -1)
        cv2.putText(annotated, "ALERTA - EPI OBRIGATORIO AUSENTE", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, BRANCO, 3)

    topo = 80 if critico else 10
    cv2.rectangle(annotated, (10, topo), (360, topo + 140), (0, 0, 0), -1)

    cv2.putText(annotated, f"Pessoas: {pessoas}", (20, topo + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, BRANCO, 2)
    cv2.putText(annotated, f"Sem EPI: {violacoes}", (20, topo + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, BRANCO, 2)
    cv2.putText(annotated, f"Risco: {risco}", (20, topo + 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor_risco, 2)
    cv2.putText(annotated, "Exige: " + ", ".join(obrigatorios), (20, topo + 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


def processar_frame(frame, person_model, epi_model, confirm, tempo, args, obrigatorios,
                    device, estatico=False):
    """Um frame ponta a ponta: detecta, associa, confirma, desenha.

    ``estatico`` desliga a confirmação temporal. Em imagem solta o rastreador
    não atribui ID nenhum, então não existe série de frames para confirmar —
    sem isso toda violação ficaria presa em "verificando" e a contagem sairia
    zerada.

    Retorna (frame anotado, nº de pessoas, nº de violações confirmadas).
    """
    import time as _time

    agora = _time.time()
    annotated = frame.copy()

    pessoas = detectar_pessoas(person_model, frame, tempo, agora)
    epis = detectar_epis(epi_model, frame, args.conf, args.imgsz, device)
    presentes = associar_epis(pessoas, epis, args.sobreposicao)

    desenhar_epis(annotated, epis)

    violacoes = 0
    vistos = set()

    for indice, (person_id, caixa, elapsed) in enumerate(pessoas):
        faltando = [item for item in obrigatorios if item not in presentes[indice]]

        if estatico:
            confirmado = bool(faltando)
        elif person_id is None:
            # o rastreador ainda não atribuiu ID: mostra, mas não confirma
            confirmado = False
        else:
            vistos.add(person_id)
            confirmado = confirm.update(person_id, bool(faltando))

        if confirmado:
            violacoes += 1
            print(f"Violacao confirmada: ID {person_id} sem {', '.join(faltando)}")

        desenhar_pessoa(annotated, caixa, person_id, elapsed, faltando, confirmado)

    confirm.prune(vistos)
    tempo.prune(agora)

    risco, cor_risco = calcular_risco(len(pessoas), violacoes)
    desenhar_painel(annotated, len(pessoas), violacoes, risco, cor_risco, obrigatorios)

    return annotated, len(pessoas), violacoes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", help="imagem, pasta, vídeo ou índice de webcam (0)")
    parser.add_argument("--modelo-epi", default=str(MODELO_EPI))
    parser.add_argument("--modelo-pessoa", default=str(MODELO_PESSOA))
    parser.add_argument("--conf", type=float, default=CONF_MINIMA_EPI,
                        help="confiança mínima do EPI (padrão 0.40)")
    parser.add_argument("--frames", type=int, default=FRAMES_CONFIRMACAO,
                        help="frames seguidos sem EPI antes de alertar")
    parser.add_argument("--sobreposicao", type=float, default=SOBREPOSICAO_PESSOA,
                        help="quanto da caixa do EPI precisa cair na pessoa")
    parser.add_argument("--obrigatorios", default=",".join(EPIS_OBRIGATORIOS),
                        help="lista separada por vírgula, ex: Capacete,Luvas")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--show", action="store_true", help="abre janela (webcam/vídeo)")
    parser.add_argument("--save", default=None,
                        help="pasta para gravar os frames anotados")
    args = parser.parse_args()

    pesos_epi = Path(args.modelo_epi)
    if not pesos_epi.exists():
        sys.exit(
            f"Modelo de EPI não encontrado: {pesos_epi}\n"
            f"Treine antes:  ./venv/bin/python tools/train_epi.py"
        )

    epi_model = YOLO(str(pesos_epi))
    person_model = YOLO(str(args.modelo_pessoa))
    device = pick_device(args.device)

    classes_conhecidas = set(epi_model.names.values())
    obrigatorios = [item.strip() for item in args.obrigatorios.split(",") if item.strip()]

    desconhecidos = [item for item in obrigatorios if item not in classes_conhecidas]
    if desconhecidos:
        sys.exit(
            f"Classe(s) fora do modelo: {', '.join(desconhecidos)}\n"
            f"Disponíveis: {', '.join(sorted(classes_conhecidas))}"
        )
    if not obrigatorios:
        sys.exit("Nenhum EPI obrigatório informado — nada a cobrar.")

    print(f"modelo EPI  : {pesos_epi.name}")
    print(f"classes     : {list(epi_model.names.values())}")
    print(f"obrigatorios: {', '.join(obrigatorios)}")
    print(f"conf        : {args.conf}   frames: {args.frames}   "
          f"sobreposicao: {args.sobreposicao}   device: {device}")

    tempo = PersonTimeTracker()
    confirm = PpeConfirmationTracker(args.frames)

    pasta_saida = Path(args.save) if args.save else None
    if pasta_saida:
        pasta_saida.mkdir(parents=True, exist_ok=True)

    fontes_imagem = _listar_imagens(args.source)

    if fontes_imagem is not None:
        print("(fonte estática: sem confirmação temporal)\n")

        for caminho in fontes_imagem:
            frame = cv2.imread(str(caminho))
            if frame is None:
                print(f"  ignorado (não é imagem legível): {caminho.name}")
                continue
            print(f"\n{caminho.name}")
            annotated, pessoas, violacoes = processar_frame(
                frame, person_model, epi_model, confirm, tempo, args, obrigatorios,
                device, estatico=True
            )
            print(f"  pessoas: {pessoas}   violacoes: {violacoes}")
            if pasta_saida:
                cv2.imwrite(str(pasta_saida / caminho.name), annotated)
            if args.show:
                cv2.imshow("EPI - conformidade", annotated)
                cv2.waitKey(0)
        cv2.destroyAllWindows()
        if pasta_saida:
            print(f"\nanotadas em: {pasta_saida}")
        return

    _rodar_stream(args, person_model, epi_model, confirm, tempo, obrigatorios,
                  device, pasta_saida)


def _listar_imagens(source: str):
    """Devolve a lista de imagens se a fonte for estática, ou None se for
    webcam/vídeo — o que decide entre o caminho por frame e o laço contínuo."""
    if source.isdigit():
        return None

    caminho = Path(source)
    if caminho.is_dir():
        return sorted(p for p in caminho.iterdir() if p.is_file() and not p.name.startswith("."))
    if caminho.is_file() and caminho.suffix.lower() in VIDEO_SUFFIXES:
        return None
    if caminho.is_file():
        return [caminho]

    sys.exit(f"Fonte não encontrada: {source}")


def _rodar_stream(args, person_model, epi_model, confirm, tempo, obrigatorios,
                  device, pasta_saida) -> None:
    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        sys.exit(f"Não consegui abrir a fonte de vídeo: {args.source}")

    print("\nESC para sair.\n")
    indice = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            annotated, _pessoas, _violacoes = processar_frame(
                frame, person_model, epi_model, confirm, tempo, args, obrigatorios, device
            )

            if pasta_saida:
                cv2.imwrite(str(pasta_saida / f"frame_{indice:06}.jpg"), annotated)
            if args.show:
                cv2.imshow("EPI - conformidade", annotated)
                if cv2.waitKey(1) == 27:
                    break
            indice += 1
    finally:
        capture.release()
        cv2.destroyAllWindows()

    if pasta_saida:
        print(f"anotadas em: {pasta_saida}")


if __name__ == "__main__":
    main()
