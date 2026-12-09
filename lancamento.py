"""Lançamento: compara CV x CA x 'última medição' na previsão a k quadros.

Uso (na raiz do projeto, depois de: python main.py --video videos/lancamento.mp4 --sem-janela):
    python lancamento.py
Lê resultados/lancamento_deteccoes.csv, grava resultados/lancamento_k.csv e lancamento.png.

Atenção: neste vídeo quase todo quadro ímpar do trecho repete a posição do anterior (gravado a ~15 q/s e
salvo a 30). Esses quadros repetidos são tratados como 'sem medição' (o filtro só prevê neles).
Referência = a própria detecção em t+k (não há gabarito marcado à mão neste vídeo).
"""
import csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experimentos import rodar, ler_deteccoes

PASTA = "resultados"; KS = (3, 5, 8); SD = 3.0
z0 = ler_deteccoes(f"{PASTA}/lancamento_deteccoes.csv")
rep = [i for i in range(1, len(z0)) if z0[i] and z0[i-1] and abs(z0[i][0]-z0[i-1][0]) < 0.2]
z = [None if i in rep else p for i, p in enumerate(z0)]
ok = [i for i, p in enumerate(z0) if p]
print("quadros repetidos removidos:", rep)

def erro(a, b): return float(np.hypot(a[0]-b[0], a[1]-b[1]))
res, prev = {}, {}
for mod in ("cv", "ca"):
    s, prev[mod] = rodar(z, SD, mod, ks=KS)
linhas = []
for k in KS:
    fs = [f for f in range(ok[0]+5, ok[-1]) if f+k in ok and z0[f]]
    row = dict(k=k, n=len(fs),
               sem_filtro=np.mean([erro(z0[f], z0[f+k]) for f in fs]),
               cv=np.mean([erro(prev["cv"][f][k], z0[f+k]) for f in fs]),
               ca=np.mean([erro(prev["ca"][f][k], z0[f+k]) for f in fs]))
    linhas.append(row); print({a: round(b, 1) for a, b in row.items()})
with open(f"{PASTA}/lancamento_k.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
pts = np.array([z0[i] for i in ok]); a.plot(pts[:, 0], pts[:, 1], "o", c="tab:blue", ms=4, label="medição (detector)")
F = ok[0] + 10; k = 8   # exemplo: previsão feita no quadro F, até k quadros à frente
for mod, cor, nome in (("cv", "tab:orange", "CV"), ("ca", "tab:red", "CA")):
    from kalman import Rastreador
    r = Rastreador(sd=SD, sm=8.0, max_sem_medicao=30, modelo=mod)
    for i in range(F+1): r.step(z[i])
    tr = np.array([r.prever(j) for j in range(1, k+1)])
    a.plot(tr[:, 0], tr[:, 1], "-o", c=cor, ms=3, label=f"previsão {nome} (feita no quadro {F})")
a.plot(*z0[F], "k*", ms=11, label=f"quadro {F}")
a.invert_yaxis(); a.set_xlabel("px"); a.set_ylabel("py"); a.legend(fontsize=7); a.set_title("Arco do lançamento")
x = np.arange(len(KS)); w = 0.27
for j, (c, cor, nome) in enumerate((("sem_filtro", "gray", "última medição"), ("cv", "tab:orange", "CV"), ("ca", "tab:red", "CA"))):
    b.bar(x + (j-1)*w, [l[c] for l in linhas], w, color=cor, label=nome)
b.set_xticks(x, [f"k={k}" for k in KS]); b.set_ylabel("erro médio (px)"); b.legend(fontsize=7); b.set_title("Erro da previsão a k quadros (σd = 3)")
plt.tight_layout(); plt.savefig(f"{PASTA}/lancamento.png", dpi=200)
