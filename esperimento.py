"""Sceglie le impostazioni su 2022/23-2023/24 e le verifica dal 2024/25."""
import os
from itertools import product
import numpy as np
import pandas as pd
import scommesse as s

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
            if pm is None:
                continue
            q = s.quote(r, "B365")
            ps = s.quote(r, "PS")  # Pinnacle: per over/under le colonne sono P>2.5
            ps[3:] = [pd.to_numeric(r.get(c, np.nan), errors="coerce") for c in ("P>2.5", "P<2.5")]
            media, ps = s.senza_margine(s.quote(r, "Avg")), s.senza_margine(ps)
            chius = s.senza_margine(s.quote(r, "Avg", chiusura=True))
            for k, esito in enumerate(s.ESITI):
                if s.QUOTA_MIN <= q[k] <= s.QUOTA_MAX and np.isfinite(chius[k]):
                    righe.append(dict(g=g, id=i, anno=r.Stagione, mercato="1X2" if k < 3 else "O/U",
                                      q=q[k], pm=pm[k], Media=media[k], Pinnacle=ps[k], chius=chius[k],
                                      vinta=s.vinta(esito, r.FTHG, r.FTAG)))
t = pd.DataFrame(righe)


def valuta(d, peso, soglia, mercato, rif):
    x = d if mercato == "tutti" else d[d.mercato == mercato]
    x = x.assign(ev=(peso * x.pm + (1 - peso) * x[rif]) * x.q - 1)
    x = x[x.ev > soglia].sort_values("ev", ascending=False).drop_duplicates("id")
    x = x.groupby("g").head(int(s.BUDGET // s.PUNTATA))
    if x.empty:
        return 0, np.nan, np.nan
    return len(x), (x.q * x.vinta).mean() - 1, (x.q * x.chius - 1).mean()


scelta, verifica = t[t.anno < 2024], t[t.anno >= 2024]
varianti = list(product([0, 0.25, 0.5], [0.02, 0.05], ["1X2", "O/U", "tutti"], ["Media", "Pinnacle"]))
valide = [(valuta(scelta, *v)[2], v) for v in varianti if valuta(scelta, *v)[0] >= 100]
out = ["## Test di miglioramento", "", "| Metodo | Periodo | Giocate | Resa | CLV |", "|-|-|-|-|-|"]
prove = [("Attuale", (0.5, 0.05, "tutti", "Media"))]
if valide:
    prove.append(("Scelto", max(valide)[1]))
for nome, v in prove:
    for periodo, d in [("scelta", scelta), ("verifica", verifica)]:
        n, resa, clv = valuta(d, *v)
        out.append(f"| {nome} | {periodo} | {n} | {resa:+.1%} | {clv:+.1%} |")
if valide:
    v = prove[-1][1]
    n, _, clv = valuta(verifica, *v)
    ok = n >= 100 and clv > 0
    out += ["", f"Impostazioni scelte: peso modello {v[0]}, soglia {v[1]:.0%}, mercati {v[2]}, riferimento {v[3]}.",
            "", "**Esito: SUPERATO (ora prova virtuale).**" if ok else "**Esito: NON superato.**"]
else:
    out.append("\nNessuna variante con almeno 100 giocate.")
testo = "\n".join(out)
print(testo)
if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
        f.write(testo + "\n")
