"""Oclusões de diferentes durações. Não precisa de referência marcada à mão.

Dois experimentos, a partir de resultados/<nome>_deteccoes.csv (gerado pelo main.py):

  Real:      cada buraco ENTRE duas detecções com pelo menos --min-buraco quadros é uma oclusão real.
             Mede o erro de reentrada (distância entre a predição e a 1ª medição depois do buraco),
             se a medição foi aceita na hora e se a trilha foi perdida.
  Simulado:  apaga d quadros seguidos (d = --duracoes) de trechos em que o detector achou a bola em todos
             os quadros. Como o detector mediu a bola nesses quadros, dá para comparar a predição do filtro
             com a medição "escondida", quadro a quadro.

Uso (a partir da raiz do projeto):
    python oclusoes.py --nome oclusao2                       # reais + simuladas
    python oclusoes.py --nome normal2 --so-simuladas
    python oclusoes.py --nome oclusao2 --so-reais --min-buraco 10

Saída em resultados/<nome>/: oclusoes_reais.csv, oclusoes_simuladas.csv, oclusoes.png
"""
import argparse, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kalman import Rastreador

CONFIGS = [("teimoso", 0.5), ("intermediário", 3.0), ("nervoso", 20.0)]
MODELOS = ["cv", "ca"]
SM = 8.0


def ler_deteccoes(caminho):
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        return [None if r["zx"] == "" else (float(r["zx"]), float(r["zy"])) for r in csv.DictReader(f)]


def rodar(z, sd, modelo, max_sem):
    r = Rastreador(sd=sd, sm=SM, max_sem_medicao=max_sem, modelo=modelo)
    return [r.step(p) for p in z]


def buracos_internos(z, minimo):
    idx = [i for i, p in enumerate(z) if p is not None]
    out, ini = [], None
    for i in range(idx[0], idx[-1] + 1):
        if z[i] is None and ini is None:
            ini = i
        if z[i] is not None and ini is not None:
            if i - ini >= minimo:
                out.append((ini, i - ini))
            ini = None
    return out


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def reentrada(saidas, z, i0, i1):
    """Métricas no quadro i1 (1ª medição depois da oclusão [i0, i1))."""
    perdida = any(s is not None and s["estado"] == "perdido" for s in saidas[i0:i1 + 1])
    s = saidas[i1]
    if perdida or s is None:
        return dict(perdida=True, erro_reentrada=float("nan"), aceita=False, quadros_ate_retomar=None)
    retomar = next((k - i1 for k in range(i1, len(saidas))
                    if saidas[k] is not None and saidas[k]["estado"] == "medido"), None)
    return dict(perdida=False, erro_reentrada=dist(s["pred"], z[i1]),
                aceita=s["estado"] == "medido", quadros_ate_retomar=retomar)


def reais(z, minimo, max_sem):
    linhas = []
    for i0, n in buracos_internos(z, minimo):
        for modelo in MODELOS:
            for nome, sd in CONFIGS:
                m = reentrada(rodar(z, sd, modelo, max_sem), z, i0, i0 + n)
                linhas.append(dict(inicio=i0, duracao=n, modelo=modelo, sd=sd,
                                   erro_reentrada_px=round(m["erro_reentrada"], 2),
                                   medicao_aceita=m["aceita"], trilha_perdida=m["perdida"],
                                   quadros_ate_retomar="" if m["quadros_ate_retomar"] is None else m["quadros_ate_retomar"]))
    return linhas


def simuladas(z, duracoes, max_sem, passo=5, margem=5):
    """Apaga d quadros de trechos contínuos e compara a predição com a medição apagada."""
    linhas, cont = [], {}
    ok = [p is not None for p in z]
    for d in duracoes:
        inicios = [t for t in range(margem + 10, len(z) - d - margem - 1, passo)
                   if all(ok[t - margem - 10: t + d + margem + 1])]   # 10 quadros de aquecimento antes, margem depois
        cont[d] = len(inicios)
        for modelo in MODELOS:
            for nome, sd in CONFIGS:
                err_jan, err_ree, aceitas, perdidas = [], [], 0, 0
                for t0 in inicios:
                    zs = list(z)
                    for k in range(t0, t0 + d):
                        zs[k] = None
                    s = rodar(zs, sd, modelo, max_sem)
                    m = reentrada(s, z, t0, t0 + d)
                    if m["perdida"]:
                        perdidas += 1
                        continue
                    e = [dist(s[k]["est"], z[k]) for k in range(t0, t0 + d) if s[k] is not None and s[k]["est"] is not None]
                    err_jan.append(np.mean(e)); err_ree.append(m["erro_reentrada"]); aceitas += m["aceita"]
                n = len(inicios)
                linhas.append(dict(duracao=d, modelo=modelo, sd=sd, casos=n,
                                   erro_medio_na_oclusao_px=round(float(np.mean(err_jan)), 2) if err_jan else "",
                                   erro_reentrada_px=round(float(np.mean(err_ree)), 2) if err_ree else "",
                                   reentradas_aceitas_pct=round(100 * aceitas / n, 1) if n else "",
                                   trilhas_perdidas_pct=round(100 * perdidas / n, 1) if n else ""))
    return linhas, cont


def gravar(caminho, linhas):
    if not linhas:
        return
    with open(caminho, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=linhas[0].keys()); w.writeheader(); w.writerows(linhas)


def main():
    global SM
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nome", required=True, help="lê resultados/<nome>_deteccoes.csv, grava em resultados/<nome>/")
    ap.add_argument("--pasta", default="resultados")
    ap.add_argument("--duracoes", type=int, nargs="+", default=[10, 20, 30, 40])
    ap.add_argument("--min-buraco", type=int, default=8, help="menor buraco real tratado como oclusão")
    ap.add_argument("--max-sem", type=int, default=30)
    ap.add_argument("--sm", type=float, default=SM)
    ap.add_argument("--so-reais", action="store_true"); ap.add_argument("--so-simuladas", action="store_true")
    a = ap.parse_args(); SM = a.sm
    z = ler_deteccoes(f"{a.pasta}/{a.nome}_deteccoes.csv")
    saida = f"{a.pasta}/{a.nome}"; os.makedirs(saida, exist_ok=True)
    print(f"{a.nome}: {len(z)} quadros, {sum(p is not None for p in z)} com detecção")

    lr, ls, cont = [], [], {}
    if not a.so_simuladas:
        lr = reais(z, a.min_buraco, a.max_sem)
        gravar(f"{saida}/oclusoes_reais.csv", lr)
        bs = sorted({(l["inicio"], l["duracao"]) for l in lr})
        print(f"\nOclusões reais (buraco >= {a.min_buraco} quadros entre detecções): {len(bs)}")
        for l in lr:
            if l["modelo"] == "cv" and l["sd"] == 3.0 or l["modelo"] == "ca" and l["sd"] == 3.0:
                print(f"  quadro {l['inicio']:3d} dur {l['duracao']:2d} {l['modelo'].upper()} sd=3: reentrada {l['erro_reentrada_px']} px"
                      f" | aceita={l['medicao_aceita']} | perdida={l['trilha_perdida']} | retomar={l['quadros_ate_retomar']}")
    if not a.so_reais:
        ls, cont = simuladas(z, a.duracoes, a.max_sem)
        if not any(cont.values()):
            print("\nOclusões simuladas: nenhum trecho com detecção contínua longo o bastante neste vídeo "
                  "(a bola some e volta o tempo todo). Use --so-reais aqui, ou rode em outro vídeo.")
            ls = []
        else:
            gravar(f"{saida}/oclusoes_simuladas.csv", ls)
            print(f"\nOclusões simuladas (casos por duração: {cont})")
            for l in ls:
                print(" ", l)
        if ls:
            fig, ax = plt.subplots(1, 3, figsize=(15, 4))
            estilos = {0.5: ":", 3.0: "-", 20.0: "--"}
            cores = {"cv": "tab:orange", "ca": "tab:red"}
            for chave, eixo, rot in (("erro_medio_na_oclusao_px", ax[0], "erro médio na oclusão (px)"),
                                     ("erro_reentrada_px", ax[1], "erro de reentrada (px)"),
                                     ("trilhas_perdidas_pct", ax[2], "trilhas perdidas (%)")):
                for modelo in MODELOS:
                    for _, sd in CONFIGS:
                        pts = [(l["duracao"], l[chave]) for l in ls if l["modelo"] == modelo and l["sd"] == sd and l[chave] != ""]
                        if pts:
                            eixo.plot(*zip(*pts), estilos[sd], marker="o", c=cores[modelo], label=f"{modelo.upper()} sd={sd}")
                eixo.set_xlabel("duração da oclusão (quadros)"); eixo.set_ylabel(rot); eixo.grid(alpha=.3)
                eixo.set_xticks(a.duracoes)
            ax[0].legend(fontsize=7)
            plt.suptitle(f"Oclusões simuladas em {a.nome} (limite de {a.max_sem} quadros no escuro)")
            plt.tight_layout(); plt.savefig(f"{saida}/oclusoes.png", dpi=140); plt.close()
    print(f"\nArquivos em {os.path.abspath(saida)}")


if __name__ == "__main__":
    main()