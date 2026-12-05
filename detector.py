"""
detector.py - acha a bola colorida em um quadro.

Funcao principal (usada pelo main.py):
    detectar(frame) -> (px, py) se achou a bola, ou None se nao achou

Teste (abre barras para ajustar a cor; passe o video como parametro):
    python detector.py videos/oclusao-cima.mp4
    Teclas: q = sair | p = imprime os parametros | s = salva imagens em resultados/etapas
"""
import os
import sys
import cv2
import numpy as np

# ---------------- PARAMETROS ----------------
H_MIN, H_MAX = 160, 179   # matiz (cor)
S_MIN, S_MAX = 70, 255    # saturacao
V_MIN, V_MAX = 80, 255    # brilho
AREA_MIN = 544            # contorno menor que isso e ruido
KERNEL = np.ones((7, 7), np.uint8)


def mascara(frame):
    """Pixels dentro da faixa HSV ficam brancos; depois abertura (tira ruido) e fechamento (tapa buracos)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array([H_MIN, S_MIN, V_MIN]), np.array([H_MAX, S_MAX, V_MAX]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KERNEL)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL)


def detectar(frame):
    contornos, _ = cv2.findContours(mascara(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    maior = max(contornos, key=cv2.contourArea)
    if cv2.contourArea(maior) < AREA_MIN:
        return None
    m = cv2.moments(maior)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"])    # centroide


def testar(video):
    global H_MIN, H_MAX, S_MIN, S_MAX, V_MIN, V_MAX, AREA_MIN
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print("Nao consegui abrir:", video)
        return
    nome = os.path.splitext(os.path.basename(video))[0]

    cv2.namedWindow("barras")
    for n, v, mx in [("H_MIN", H_MIN, 179), ("H_MAX", H_MAX, 179), ("S_MIN", S_MIN, 255),
                     ("S_MAX", S_MAX, 255), ("V_MIN", V_MIN, 255), ("V_MAX", V_MAX, 255),
                     ("AREA_MIN", AREA_MIN, 10000)]:
        cv2.createTrackbar(n, "barras", v, mx, lambda _: None)

    while True:
        ok, frame = cap.read()
        if not ok:                                  # acabou: volta ao inicio
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        frame = cv2.resize(frame, (640, 480))       # mesmo tamanho do main.py

        H_MIN, H_MAX = cv2.getTrackbarPos("H_MIN", "barras"), cv2.getTrackbarPos("H_MAX", "barras")
        S_MIN, S_MAX = cv2.getTrackbarPos("S_MIN", "barras"), cv2.getTrackbarPos("S_MAX", "barras")
        V_MIN, V_MAX = cv2.getTrackbarPos("V_MIN", "barras"), cv2.getTrackbarPos("V_MAX", "barras")
        AREA_MIN = cv2.getTrackbarPos("AREA_MIN", "barras")

        ponto = detectar(frame)
        saida = frame.copy()
        if ponto:
            cv2.circle(saida, (int(ponto[0]), int(ponto[1])), 6, (255, 0, 0), -1)
        else:
            cv2.putText(saida, "SEM DETECCAO", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("mascara", mascara(frame))
        cv2.imshow("resultado", saida)

        tecla = cv2.waitKey(30) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("p"):
            print(f"H_MIN, H_MAX = {H_MIN}, {H_MAX}\nS_MIN, S_MAX = {S_MIN}, {S_MAX}\n"
                  f"V_MIN, V_MAX = {V_MIN}, {V_MAX}\nAREA_MIN = {AREA_MIN}")
        if tecla == ord("s"):
            os.makedirs("resultados/etapas", exist_ok=True)
            cv2.imwrite(f"resultados/etapas/{nome}_original.png", frame)
            cv2.imwrite(f"resultados/etapas/{nome}_hsv.png", cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
            cv2.imwrite(f"resultados/etapas/{nome}_mascara.png", mascara(frame))
            cv2.imwrite(f"resultados/etapas/{nome}_resultado.png", saida)
            print("Imagens salvas em resultados/etapas/")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python detector.py videos/oclusao-cima.mp4")
    else:
        testar(sys.argv[1])