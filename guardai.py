# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
# ALTERADO — de vigilância para conformidade de EPI.
#
# Este script era o detector de armas: carregava best.pt, vetava como
# celular toda caixa de "arma" que coincidisse com um telefone e disparava
# ALERTA CRITICO quando a arma sobrevivia a N frames seguidos.
#
# Agora ele cobra EPI. O que mudou, ponto a ponto:
#
#   - best.pt saiu; entra models/epi_v1.pt (Bota, Calca, Capacete, Cinto,
#     Jaqueta, Luvas, Macacao, Mascara, Oculos, Protetor_Auricular).
#   - A classe "cell phone" do COCO saiu junto com o veto que ela servia.
#     Sem arma para vetar, o celular deixou de importar.
#   - A sobreposição entre duas caixas mudou de sinal: antes VETAVA uma
#     detecção (essa arma é um celular), agora CONFIRMA uma (esse capacete
#     é daquela pessoa).
#   - A confirmação temporal era um contador só, do frame inteiro. Agora é
#     um contador por pessoa rastreada, porque a violação é de um
#     trabalhador e não da cena.
#   - O alerta inverteu: a arma disparava pela PRESENÇA de uma detecção, o
#     EPI dispara pela AUSÊNCIA. Uma falha do modelo agora gera alarme falso
#     em vez de silêncio — por isso CONF_MINIMA_EPI é baixa, não alta.
#
# NOTA: continua sendo referência histórica, não o caminho principal. O app
# web (backend/detector.py + backend/main.py) foi convertido para EPI junto
# com este arquivo e é a interface de verdade. Para o caminho de linha de
# comando com imagem, pasta, vídeo e argumentos, use tools/epi_compliance.py.

from ultralytics import YOLO
import cv2
import time

# ==========================================================
# CONFIGURAÇÕES — ajuste aqui, sem mexer no resto do código
# ==========================================================

# Confiança mínima do EPI. Era 0.80 para arma; aqui 0.40 de propósito.
# O alerta nasce da ausência da detecção, então o que importa é recall:
# medido em datasets/epi/valid, o recall de capacete é 0.178 a 0.80 contra
# 0.760 a 0.40, e a precisão quase não muda (0.920 -> 0.860). A 0.80, cerca
# de quatro em cada cinco alertas de "sem capacete" estariam errados.
CONF_MINIMA_EPI = 0.40

FRAMES_CONFIRMACAO = 5        # frames seguidos sem o EPI antes de alertar
SOBREPOSICAO_PESSOA = 0.50    # quanto da caixa do EPI precisa cair na pessoa

# Itens cobrados de toda pessoa em cena. Cada item somado aqui multiplica a
# taxa de alarme falso pelo próprio recall da classe — Capacete é a única
# com recall usável no modelo atual. Ver a seção 7 do README.
EPIS_OBRIGATORIOS = ("Capacete",)

TEMPO_PERMANENCIA_MEDIO = 600  # segundos de permanência para risco MÉDIO
PESSOAS_RISCO_MEDIO = 10       # nº de pessoas para risco MÉDIO

CLASSE_PESSOA = 0     # classe "person" no modelo COCO (yolov8n)
# CLASSE_CELULAR saiu: existia só para vetar arma, e não há mais arma.

VERDE = (0, 255, 0)
AMARELO = (0, 255, 255)
VERMELHO = (0, 0, 255)
AZUL_EPI = (255, 180, 0)
BRANCO = (255, 255, 255)

# ==========================================================
# MODELOS
# ==========================================================

print("Carregando modelos...")

people_model = YOLO("yolov8n.pt")        # pessoas (COCO)
epi_model = YOLO("models/epi_v1.pt")     # EPI (10 classes)

print("Classes do modelo de EPI:", epi_model.names)
print("Exigido:", ", ".join(EPIS_OBRIGATORIOS))

# Um item exigido que o modelo não conhece faltaria em todo mundo, para
# sempre — alerta crítico permanente. Melhor parar aqui.
classes_conhecidas = set(epi_model.names.values())
desconhecidos = [i for i in EPIS_OBRIGATORIOS if i not in classes_conhecidas]
if desconhecidos:
    raise SystemExit(
        f"Classe(s) fora do modelo: {', '.join(desconhecidos)}\n"
        f"Disponíveis: {', '.join(sorted(classes_conhecidas))}"
    )

print("Abrindo webcam...")
cap = cv2.VideoCapture(0)

# tempo de entrada e última vez visto, por ID de pessoa
people_time = {}
people_last_seen = {}

# ALTERADO: era um int só (frames_com_arma), global ao frame. Agora é um
# contador por pessoa, mais o frame em que cada uma foi vista pela última
# vez, para poder esquecer quem saiu de cena.
frames_sem_epi = {}
ultimo_frame_visto = {}
numero_do_frame = 0


def sobreposicao(caixa_a, caixa_b):
    """Quanto da menor caixa está dentro da interseção (0 a 1).

    A função não mudou uma linha; o que mudou foi o papel dela. Antes o
    valor alto DESCARTAVA uma arma (era um celular). Agora o valor alto
    ATRIBUI um EPI a uma pessoa. Continua melhor que IoU puro aqui: um
    capacete pequeno inteiro dentro da caixa da pessoa dá ~1.0.
    """
    ax1, ay1, ax2, ay2 = caixa_a
    bx1, by1, bx2, by2 = caixa_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    largura = max(0, ix2 - ix1)
    altura = max(0, iy2 - iy1)
    inter = largura * altura

    if inter == 0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    menor_area = min(area_a, area_b)

    return inter / menor_area


def detectar_pessoas(frame):
    """Roda o modelo COCO com tracking.

    ALTERADO: era detectar_pessoas_e_celulares(). Pedia também a classe
    "cell phone" e devolvia as caixas dos telefones para o veto da arma;
    hoje pede só pessoa. O desenho saiu daqui porque a cor da caixa depende
    do estado de conformidade, que só é conhecido depois da associação.

    Retorna (lista de (id, caixa, segundos em cena), maior tempo).
    """
    pessoas = []
    maior_tempo = 0
    agora = time.time()

    results = people_model.track(
        frame,
        persist=True,
        classes=[CLASSE_PESSOA],
        verbose=False,
    )

    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_id = int(box.id[0]) if box.id is not None else None

            elapsed = 0
            if person_id is not None:
                if person_id not in people_time:
                    people_time[person_id] = agora
                people_last_seen[person_id] = agora
                elapsed = int(agora - people_time[person_id])
                if elapsed > maior_tempo:
                    maior_tempo = elapsed

            pessoas.append((person_id, (x1, y1, x2, y2), elapsed))

    # limpa IDs que sumiram há mais de 5s, senão o dicionário só cresce
    for pid in list(people_last_seen):
        if agora - people_last_seen[pid] > 5:
            people_last_seen.pop(pid, None)
            people_time.pop(pid, None)

    return pessoas, maior_tempo


def detectar_epis(frame):
    """Roda o modelo de EPI e aplica a confiança mínima.

    ALTERADO: era detectar_armas(). Sumiram as duas regras anti-falso-
    positivo da arma — o veto por celular (não há celular a comparar) e o
    filtro manual de confiança, que agora o próprio predict() aplica.

    Retorna a lista de (caixa, nome, confiança).
    """
    epis = []

    results = epi_model.predict(frame, conf=CONF_MINIMA_EPI, verbose=False)

    if results[0].boxes is None:
        return epis

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        nome = epi_model.names[int(box.cls[0])]
        epis.append(((x1, y1, x2, y2), nome, float(box.conf[0])))

    return epis


def associar_epis(pessoas, epis):
    """Cada EPI vai para a pessoa em que mais se encaixa.

    Um item é atribuído a uma pessoa só — a de maior sobreposição — para
    que duas pessoas lado a lado não dividam o mesmo capacete.

    Retorna, por pessoa e na mesma ordem, o conjunto de EPIs encontrados.
    """
    presentes = [set() for _ in pessoas]

    for caixa_epi, nome, _conf in epis:
        melhor_indice = None
        melhor_ratio = SOBREPOSICAO_PESSOA

        for indice, (_pid, caixa_pessoa, _elapsed) in enumerate(pessoas):
            ratio = sobreposicao(caixa_epi, caixa_pessoa)
            if ratio >= melhor_ratio:
                melhor_indice = indice
                melhor_ratio = ratio

        if melhor_indice is not None:
            presentes[melhor_indice].add(nome)

    return presentes


def confirmar(person_id, faltando):
    """Confirmação temporal, agora por pessoa.

    ALTERADO: a arma tinha um contador só; aqui cada pessoa tem o seu. Uma
    pessoa sem capacete há FRAMES_CONFIRMACAO frames alerta mesmo que outra
    acabe de entrar em campo.
    """
    if person_id is None:
        # o rastreador ainda não atribuiu ID: mostra, mas não confirma
        return False

    frames_sem_epi[person_id] = (
        frames_sem_epi.get(person_id, 0) + 1 if faltando else 0
    )
    ultimo_frame_visto[person_id] = numero_do_frame

    return frames_sem_epi[person_id] >= FRAMES_CONFIRMACAO


def esquecer_quem_saiu():
    """Descarta contadores de quem sumiu há mais de 30 frames."""
    for pid in list(ultimo_frame_visto):
        if numero_do_frame - ultimo_frame_visto[pid] > 30:
            ultimo_frame_visto.pop(pid, None)
            frames_sem_epi.pop(pid, None)


def desenhar_epis(annotated, epis):
    """Caixa azul em cada EPI encontrado, com a classe e a confiança."""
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


def desenhar_pessoa(annotated, caixa, person_id, elapsed, faltando, confirmado):
    """Verde conforme, amarelo verificando, vermelho violação confirmada.

    ALTERADO: era desenhar_armas(), com as mesmas três cores. A diferença é
    o que elas descrevem: antes o estado de uma caixa de arma, agora o
    estado de conformidade de uma pessoa. Não há objeto separado a contornar.
    """
    if not faltando:
        cor, rotulo = VERDE, "EPI OK"
    elif confirmado:
        cor, rotulo = VERMELHO, "SEM " + ", ".join(i.upper() for i in faltando)
    else:
        cor = AMARELO
        rotulo = "SEM " + ", ".join(i.upper() for i in faltando) + " (verificando)"

    x1, y1, x2, y2 = caixa
    cv2.rectangle(annotated, (x1, y1), (x2, y2), cor, 3 if confirmado else 2)

    minutos, segundos = divmod(elapsed, 60)
    identificacao = (
        f"ID {person_id} {minutos:02}:{segundos:02}" if person_id is not None else "ID -"
    )

    # pessoa colada no topo do frame: joga os rótulos para dentro da caixa,
    # senão saem fora da imagem e somem
    base = y1 - 8 if y1 >= 36 else y1 + 40
    cv2.putText(annotated, identificacao, (x1, base - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor, 2)
    cv2.putText(annotated, rotulo, (x1, base),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)


def calcular_risco(pessoas, maior_tempo, violacoes):
    """As mesmas três faixas de antes.

    ALTERADO: o gatilho do nível crítico era a arma confirmada; agora é a
    violação de EPI confirmada. A faixa MÉDIO sobreviveu da versão de
    vigilância — em obra, permanência e contagem de pessoas leem como
    aglomeração, não como ronda.
    """
    if violacoes:
        return "CRITICO", VERMELHO

    if maior_tempo >= TEMPO_PERMANENCIA_MEDIO or pessoas >= PESSOAS_RISCO_MEDIO:
        return "MEDIO", AMARELO

    return "BAIXO", VERDE


def desenhar_painel(annotated, pessoas, violacoes, risco, cor_risco):
    """ALTERADO: o contador "Armas" virou "Sem EPI", entrou a linha "Exige",
    e a faixa de alerta passou a ser desenhada ANTES do painel. Na ordem
    antiga a faixa vermelha cobria os números exatamente no frame em que o
    alerta dispara, que é quando eles importam."""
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
    cv2.putText(annotated, "Exige: " + ", ".join(EPIS_OBRIGATORIOS), (20, topo + 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


# ==========================================================
# LOOP PRINCIPAL
# ==========================================================

while True:
    ret, frame = cap.read()

    if not ret:
        break

    numero_do_frame += 1
    annotated = frame.copy()

    pessoas, maior_tempo = detectar_pessoas(frame)
    epis = detectar_epis(frame)
    presentes = associar_epis(pessoas, epis)

    violacoes = 0

    estado = []

    for indice, (person_id, caixa, elapsed) in enumerate(pessoas):
        faltando = [i for i in EPIS_OBRIGATORIOS if i not in presentes[indice]]
        confirmado = confirmar(person_id, bool(faltando))

        if confirmado:
            violacoes += 1
            print(f"Violacao confirmada: ID {person_id} sem {', '.join(faltando)}")

        estado.append((faltando, confirmado))

    esquecer_quem_saiu()

    # O painel vai antes das caixas: ele tem fundo preto sólido e, desenhado
    # por último, apagava o rótulo "SEM CAPACETE" de quem estivesse no canto
    # superior esquerdo — a informação que o alerta existe para dar.
    risco, cor_risco = calcular_risco(len(pessoas), maior_tempo, violacoes)
    desenhar_painel(annotated, len(pessoas), violacoes, risco, cor_risco)
    desenhar_epis(annotated, epis)

    for indice, (person_id, caixa, elapsed) in enumerate(pessoas):
        faltando, confirmado = estado[indice]
        desenhar_pessoa(annotated, caixa, person_id, elapsed, faltando, confirmado)

    cv2.imshow("GuardAI EPI", annotated)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
