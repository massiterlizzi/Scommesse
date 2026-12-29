"""Test 2: handicap asiatico. Scelta su 2022/23-2023/24, verifica dal 2024/25."""
import os
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import poisson
import scommesse as s

G = np.arange(11)
DIFF = np.subtract.outer(G, G).ravel()  # gol casa - gol ospite
P = poisson.pmf(G[None, :], np.arange(0.2, 4.01, 0.03)[:, None])
M = (P[:, None, :, None] * P[None, :, None, :]).reshape(-1, 121)
M /= M.sum(1, keepdims=True)
TAB = np.c_[M[:, DIFF > 0].sum(1), M[:, DIFF == 0].sum(1), M[:, DIFF < 0].sum(1),
            M[:, np.add.outer(G, G).ravel() > 2].sum(1)]


def matrice(p):
    """Punteggi compatibili con le probabilità 1, X, 2, Over 2.5."""
    if not np.isfinite(p[:4]).all():
        return None
    return M[np.argmin(((TAB - p[:4]) ** 2).sum(1))]


def paga(diff, linea, lato, q):
    """Ritorno per 1€ (le linee a quarti dividono la puntata)."""
    linee = [linea - 0.25, linea + 0.25] if round(linea * 4) % 2 else [linea]
    segno = 1 if lato == 0 else -1
    return np.mean([np.where(segno * (diff + h) > 0, q, np.where(diff + h == 0, 1.0, 0.0))
                    for h in linee], axis=0)


def num(r, colonne):
    return np.array([pd.to_numeric(r.get(c, np.nan), errors="coerce") for c in colonne], dtype=float)


df = s.carica_storico(offline=bool(os.environ.get("OFFLINE")))
test = df[df.Stagione >= 2022].copy()
test["g"] = test.Date.map(s.chiave_giornata)
righe = []
for g, turno in test.groupby("g", sort=False):
    for lega, partite in turno.groupby("Div"):
        m = s.addestra(df[df.Div == lega], turno.Date.min())
        if m is None:
            continue
        for i, r in partite.iterrows():
            pm = s.probabilita(m, r.HomeTeam, r.AwayTeam)
            linea, *quote = num(r, ["AHh", "B365AHH", "B365AHA"])
            if pm is None or not np.isfinite(linea):
                continue
            matrici = {
                "modello": matrice(pm),
                "Media": matrice(s.senza_margine(s.quote(r, "Avg"))),
                "Pinnacle": matrice(s.senza_margine(num(r, ["PSH", "PSD", "PSA", "P>2.5", "P<2.5"]))),
                "chius": matrice(s.senza_margine(s.quote(r, "Avg", chiusura=True)))}
            if matrici["chius"] is None:
                continue
            for lato, q in enumerate(quote):
                if not (s.QUOTA_MIN <= q <= s.QUOTA_MAX):
                    continue
                tabella = paga(DIFF, linea, lato, q)
                riga = {n: (x @ tabella - 1 if x is not None else np.nan)
                        for n, x in matrici.items()}
                riga.update(g=g, id=i, anno=r.Stagione,
                            resa=float(paga(r.FTHG - r.FTAG, linea, lato, q)) - 1)
                righe.append(riga)
t = pd.DataFrame(righe)


def valuta(d, peso, soglia, rif):
    x = d.assign(ev=peso * d.modello + (1 - peso) * d[rif])
    x = x[x.ev > soglia].sort_values("ev", ascending=False).drop_duplicates("id")
    x = x.groupby("g").head(int(s.BUDGET // s.PUNTATA))
    return len(x), x.resa.mean(), x.chius.mean()


periodi = [("scelta", t[t.anno < 2024]), ("verifica", t[t.anno >= 2024])]
varianti = list(product([0, 0.25, 0.5], [0, 0.02, 0.05], ["Media", "Pinnacle"]))
valide = [(valuta(periodi[0][1], *v)[2], v) for v in varianti
          if valuta(periodi[0][1], *v)[0] >= 100]
out = ["## Test 2: handicap asiatico", "", "| Metodo | Periodo | Giocate | Resa | CLV |",
       "|-|-|-|-|-|"]
for periodo, d in periodi:
    out.append(f"| A caso | {periodo} | {len(d)} | {d.resa.mean():+.1%} | {d.chius.mean():+.1%} |")
if valide:
    v = max(valide)[1]
    for periodo, d in periodi:
        n, resa, clv = valuta(d, *v)
        out.append(f"| Scelto | {periodo} | {n} | {resa:+.1%} | {clv:+.1%} |")
    ok = n >= 100 and clv > 0
    out += ["", f"Peso modello {v[0]}, soglia {v[1]:.0%}, riferimento {v[2]}.", "",
            "**Esito: SUPERATO (solo prova virtuale).**" if ok else "**Esito: NON superato.**"]
else:
    out.append("\nNessuna variante con almeno 100 giocate.")
testo = "\n".join(out)
print(testo)
if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
        f.write(testo + "\n")
