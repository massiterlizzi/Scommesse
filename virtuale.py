"""Prova virtuale dell'handicap asiatico (riferimento: media di mercato, soglia 0)."""
import os
from datetime import date, datetime, timedelta
from html import escape
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from scipy.stats import poisson
import scommesse as s

G = np.arange(11)
DIFF = np.subtract.outer(G, G).ravel()
P = poisson.pmf(G[None, :], np.arange(0.2, 4.01, 0.03)[:, None])
M = (P[:, None, :, None] * P[None, :, None, :]).reshape(-1, 121)
M /= M.sum(1, keepdims=True)
TAB = np.c_[M[:, DIFF > 0].sum(1), M[:, DIFF == 0].sum(1), M[:, DIFF < 0].sum(1),
            M[:, np.add.outer(G, G).ravel() > 2].sum(1)]


def paga(diff, linea, lato, q):
    linee = [linea - 0.25, linea + 0.25] if round(linea * 4) % 2 else [linea]
    segno = 1 if lato == 0 else -1
    return np.mean([np.where(segno * (diff + h) > 0, q, np.where(diff + h == 0, 1.0, 0.0))
                    for h in linee], axis=0)


def valore(r, linea, lato, q, chiusura=False):
    p = s.senza_margine(s.quote(r, "Avg", chiusura=chiusura))
    if not np.isfinite(p[:4]).all():
        return np.nan
    m = M[np.argmin(((TAB - p[:4]) ** 2).sum(1))]
    return float(m @ paga(DIFF, linea, lato, q) - 1)


offline = bool(os.environ.get("OFFLINE"))
df = s.carica_storico(offline)
file_reg = s.BASE / "registro_ah.csv"
colonne = ["data", "lega", "casa", "ospite", "lato", "linea", "quota", "ev", "stato", "resa", "clv"]
reg = (pd.read_csv(file_reg, parse_dates=["data"]) if file_reg.exists()
       else pd.DataFrame(columns=colonne))

# 1) chiude le giocate con risultato disponibile
for i, x in reg[reg.stato == "aperta"].iterrows():
    m = df[(df.Div == x["lega"]) & (df.HomeTeam == x["casa"]) & (df.AwayTeam == x["ospite"])
           & ((df.Date - x["data"]).abs() <= timedelta(days=2))]
    if m.empty:
        continue
    p = m.iloc[0]
    lato = int(x["lato"])
    reg.loc[i, "resa"] = float(paga(p.FTHG - p.FTAG, x["linea"], lato, x["quota"])) - 1
    reg.loc[i, "clv"] = valore(p, x["linea"], lato, x["quota"], chiusura=True)
    reg.loc[i, "stato"] = "chiusa"

# 2) nuove proposte
file_fx = s.DATI / "fixtures.csv"
if not s.scarica(s.URL + "fixtures.csv", file_fx, offline, aggiorna=True):
    raise SystemExit("Calendario non disponibile.")
fx = s.leggi_csv(file_fx)
if "AHh" not in fx:
    raise SystemExit("Nel calendario mancano le quote handicap.")
ora = pd.Timestamp.now(tz="Europe/London").tz_localize(None)
orario = fx["Time"].astype(str) if "Time" in fx else pd.Series("", index=fx.index)
inizio = fx.Date + pd.to_timedelta(orario + ":00", errors="coerce")
limite = pd.Timestamp(date.today()) + timedelta(days=s.GIORNI_AVANTI)
fx = fx[fx.Div.isin(s.LEGHE) & (inizio.fillna(fx.Date) > ora) & (fx.Date <= limite)]
recenti = df[df.Date > ora - timedelta(days=1095)]
partite = pd.concat([recenti.HomeTeam, recenti.AwayTeam]).value_counts()

scelte = []
for _, r in fx.iterrows():
    if min(partite.get(r.HomeTeam, 0), partite.get(r.AwayTeam, 0)) < s.MIN_PARTITE:
        continue
    linea = pd.to_numeric(r.get("AHh"), errors="coerce")
    opzioni = []
    for lato, col in enumerate(["B365AHH", "B365AHA"]):
        q = pd.to_numeric(r.get(col), errors="coerce")
        if np.isfinite(linea) and s.QUOTA_MIN <= q <= s.QUOTA_MAX:
            ev = valore(r, linea, lato, q)
            if ev > 0:
                opzioni.append(dict(data=r.Date, lega=r.Div, casa=r.HomeTeam, ospite=r.AwayTeam,
                                    lato=lato, linea=linea, quota=q, ev=ev, stato="aperta",
                                    resa=np.nan, clv=np.nan))
    if opzioni:
        scelte.append(max(opzioni, key=lambda c: c["ev"]))

gia = {(x["casa"], x["ospite"], x["data"]) for x in reg.to_dict("records")}
conta = {}
for d in reg.data:
    conta[s.chiave_giornata(d)] = conta.get(s.chiave_giornata(d), 0) + 1
nuove = []
for c in sorted(scelte, key=lambda c: c["ev"], reverse=True):
    k = s.chiave_giornata(c["data"])
    if (c["casa"], c["ospite"], c["data"]) not in gia and conta.get(k, 0) < s.BUDGET // s.PUNTATA:
        conta[k] = conta.get(k, 0) + 1
        nuove.append(c)
if nuove:
    reg = pd.DataFrame(nuove) if reg.empty else pd.concat([reg, pd.DataFrame(nuove)], ignore_index=True)
reg.to_csv(file_reg, index=False, columns=colonne)

# 3) pagina
carte = ""
for x in reg[(reg.stato == "aperta") & (reg.data >= pd.Timestamp(date.today()))].to_dict("records"):
    squadra, h = (x["casa"], x["linea"]) if x["lato"] == 0 else (x["ospite"], -x["linea"])
    carte += (f"<div class=c><small>{x['data']:%d/%m} · {s.LEGHE[x['lega']]}</small>"
              f"<h3>{escape(x['casa'])} – {escape(x['ospite'])}</h3>"
              f"<p><b>{escape(squadra)} {h:+g}</b> (handicap asiatico) · quota {x['quota']:.2f}</p></div>")
chiuse = reg[reg.stato == "chiusa"]
n = len(chiuse)
stato = "Ancora nessuna giocata conclusa."
if n:
    stato = (f"{n} giocate concluse su 100 · resa {chiuse.resa.astype(float).mean():+.1%} · "
             f"CLV {chiuse.clv.astype(float).mean():+.1%}")
repo = os.environ.get("GITHUB_REPOSITORY", "")
adesso = datetime.now(ZoneInfo("Europe/Rome"))
html = f"""<!doctype html><html lang=it><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><meta name=robots content=noindex>
<title>Prova virtuale</title><style>:root{{color-scheme:light dark}}
body{{font-family:system-ui;max-width:34rem;margin:auto;padding:1rem}}
.c{{border:1px solid #8886;border-radius:12px;padding:0 1rem;margin:.75rem 0}}</style>
<h1>Prova virtuale: non giocare</h1><p><small>Aggiornata il {adesso:%d/%m/%Y alle %H:%M}</small></p>
<p><a href="https://github.com/{repo}/actions/workflows/scommesse.yml">Aggiorna ora</a></p>
<h2>Proposte aperte</h2>{carte or '<p>Nessuna.</p>'}<h2>Risultato</h2><p>{stato}</p>
<p><small>A 100 giocate: se il CLV è zero o negativo, si chiude.</small></p></html>"""
(s.BASE / "sito").mkdir(exist_ok=True)
(s.BASE / "sito" / "index.html").write_text(html, encoding="utf-8")
print(f"Nuove proposte: {len(nuove)}. {stato}")
