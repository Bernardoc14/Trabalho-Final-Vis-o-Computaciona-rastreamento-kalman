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
AREA_MIN = 700            # contorno menor que isso e ruido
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

    cv2.namedWindow("detector")                     # uma janela so: barras + resultado | mascara
    for n, v, mx in [("H_MIN", H_MIN, 179), ("H_MAX", H_MAX, 179), ("S_MIN", S_MIN, 255),
                     ("S_MAX", S_MAX, 255), ("V_MIN", V_MIN, 255), ("V_MAX", V_MAX, 255),
                     ("AREA_MIN", AREA_MIN, 10000)]:
        cv2.createTrackbar(n, "detector", v, mx, lambda _: None)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:                                  # acabou: volta ao inicio
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            e = min(640 / frame.shape[1], 480 / frame.shape[0])      # cabe em 640x480 SEM esticar (igual ao main.py)
            frame = cv2.resize(frame, None, fx=e, fy=e)

            H_MIN, H_MAX = cv2.getTrackbarPos("H_MIN", "detector"), cv2.getTrackbarPos("H_MAX", "detector")
            S_MIN, S_MAX = cv2.getTrackbarPos("S_MIN", "detector"), cv2.getTrackbarPos("S_MAX", "detector")
            V_MIN, V_MAX = cv2.getTrackbarPos("V_MIN", "detector"), cv2.getTrackbarPos("V_MAX", "detector")
            AREA_MIN = cv2.getTrackbarPos("AREA_MIN", "detector")

            ponto = detectar(frame)
            saida = frame.copy()
            if ponto:
                cv2.circle(saida, (int(ponto[0]), int(ponto[1])), 6, (255, 0, 0), -1)
            else:
                cv2.putText(saida, "SEM DETECCAO", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            m = mascara(frame)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            m = np.zeros_like(m)                        # mostra so o que passa do AREA_MIN
            cv2.drawContours(m, [c for c in cs if cv2.contourArea(c) >= AREA_MIN], -1, 255, -1)
            cv2.imshow("detector", np.hstack([saida, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)]))

            tecla = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty("detector", cv2.WND_PROP_VISIBLE) < 1:   # fechou no X
                break
            if tecla == ord("q"):
                break
            if tecla == ord("p"):
                print(f"H_MIN, H_MAX = {H_MIN}, {H_MAX}\nS_MIN, S_MAX = {S_MIN}, {S_MAX}\n"
                      f"V_MIN, V_MAX = {V_MIN}, {V_MAX}\nAREA_MIN = {AREA_MIN}")
            if tecla == ord("s"):
                os.makedirs("resultados/etapas", exist_ok=True)
                cv2.imwrite(f"resultados/etapas/{nome}_original.png", frame)
                cv2.imwrite(f"resultados/etapas/{nome}_hsv.png", cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
                cv2.imwrite(f"resultados/etapas/{nome}_mascara.png", m)
                cv2.imwrite(f"resultados/etapas/{nome}_resultado.png", saida)
                print("Imagens salvas em resultados/etapas/")
    except cv2.error:                               # janela fechada no X: sai sem erro
        pass
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python detector.py videos/oclusao-cima.mp4")
    else:
        testar(sys.argv[1])