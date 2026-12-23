#!/usr/bin/env python3
"""
Tool scommesse v1 - Serie A, Premier League, Liga, Bundesliga, Ligue 1

Installazione:   pip install pandas numpy scipy
Uso:
  python scommesse.py backtest   -> prova il metodo sulle stagioni passate
  python scommesse.py giornata   -> report delle prossime partite + registro
  python scommesse.py bilancio   -> aggiorna esiti e mostra i risultati

Dati: football-data.co.uk (salvati nella cartella "dati").
Opzione --offline: usa solo i file già scaricati.
"""
import argparse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

# ---------------- PARAMETRI (modificabili) ----------------
LEGHE = {"I1": "Serie A", "E0": "Premier League", "SP1": "Liga",
         "D1": "Bundesliga", "F1": "Ligue 1"}
PUNTATA = 2.50          # euro per singola
BUDGET = 10.00          # euro massimi per giornata
SOGLIA = 0.05           # vantaggio minimo stimato (5%)
PESO_MODELLO = 0.50     # 1 = solo modello, 0 = solo mercato
QUOTA_MIN, QUOTA_MAX = 1.50, 4.00
EMIVITA_GIORNI = 180    # dopo 180 giorni una partita pesa la metà
MIN_PARTITE = 8         # partite minime per squadra
GIORNI_AVANTI = 4       # finestra del report

BASE = Path(__file__).resolve().parent
DATI = BASE / "dati"
REGISTRO = BASE / "registro.csv"
URL = "https://www.football-data.co.uk/"
ESITI = ["1", "X", "2", "Over 2.5", "Under 2.5"]


# ---------------- DATI ----------------
def stagione_corrente(oggi=None):
    oggi = oggi or date.today()
    return oggi.year if oggi.month >= 7 else oggi.year - 1


def codice(anno):
    return f"{anno % 100:02d}{(anno + 1) % 100:02d}"


def scarica(url, file, offline, aggiorna):
    if not offline and (aggiorna or not file.exists()):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                contenuto = r.read()
            file.write_bytes(contenuto)
        except Exception as e:
            print(f"  ! download fallito ({url}): {e}")
    return file.exists()


def leggi_csv(file):
    try:
        df = pd.read_csv(file, encoding="utf-8-sig", on_bad_lines="skip")
    except UnicodeDecodeError:
        df = pd.read_csv(file, encoding="latin-1", on_bad_lines="skip")
    df.columns = [c.replace("ï»¿", "").strip() for c in df.columns]
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    return df


def carica_storico(offline, stagioni=6):
    DATI.mkdir(exist_ok=True)
    ora = stagione_corrente()
    tutti = []
    for anno in range(ora - stagioni + 1, ora + 1):
        for lega in LEGHE:
            file = DATI / f"{lega}_{codice(anno)}.csv"
            url = f"{URL}mmz4281/{codice(anno)}/{lega}.csv"
            if scarica(url, file, offline, aggiorna=(anno == ora)):
                df = leggi_csv(file)
                df["Div"], df["Stagione"] = lega, anno
                tutti.append(df)
    if not tutti:
        raise SystemExit("Nessun dato disponibile: controlla la connessione.")
    df = pd.concat(tutti, ignore_index=True)
    return df.dropna(subset=["FTHG", "FTAG"]).sort_values("Date")


# ---------------- MODELLO (Poisson + Dixon-Coles) ----------------
def addestra(df, alla_data):
    d = df[(df.Date < alla_data) & (df.Date > alla_data - timedelta(days=1095))]
    if len(d) < 150:
        return None
    squadre = sorted(set(d.HomeTeam) | set(d.AwayTeam))
    idx = {s: i for i, s in enumerate(squadre)}
    n = len(squadre)
    h, a = d.HomeTeam.map(idx).values, d.AwayTeam.map(idx).values
    x, y = d.FTHG.values.astype(float), d.FTAG.values.astype(float)
    eta = (alla_data - d.Date).dt.days.values
    w = 0.5 ** (eta / EMIVITA_GIORNI)

    def perdita(p):
        att, dif, casa, mu = p[:n], p[n:2 * n], p[-2], p[-1]
        lh = np.exp(mu + casa + att[h] - dif[a])
        la = np.exp(mu + att[a] - dif[h])
        f = np.sum(w * (lh - x * np.log(lh) + la - y * np.log(la)))
        f += 0.5 * np.sum(p[:2 * n] ** 2)  # regolarizzazione
        rh, ra = w * (lh - x), w * (la - y)
        g_att = np.bincount(h, rh, n) + np.bincount(a, ra, n) + att
        g_dif = -np.bincount(a, rh, n) - np.bincount(h, ra, n) + dif
        return f, np.concatenate([g_att, g_dif, [rh.sum(), rh.sum() + ra.sum()]])

    p = minimize(perdita, np.zeros(2 * n + 2), jac=True, method="L-BFGS-B").x
    att, dif, casa, mu = p[:n], p[n:2 * n], p[-2], p[-1]
    lh = np.exp(mu + casa + att[h] - dif[a])
    la = np.exp(mu + att[a] - dif[h])

    def perdita_rho(r):  # correzione Dixon-Coles sui punteggi bassi
        t = np.ones_like(lh)
        for gx, gy, val in [(0, 0, 1 - lh * la * r), (0, 1, 1 + lh * r),
                            (1, 0, 1 + la * r), (1, 1, np.full_like(lh, 1 - r))]:
            m = (x == gx) & (y == gy)
            t[m] = val[m]
        return -np.sum(w * np.log(np.clip(t, 1e-9, None)))

    rho = minimize_scalar(perdita_rho, bounds=(-0.2, 0.2), method="bounded").x
    partite = d.HomeTeam.value_counts().add(d.AwayTeam.value_counts(), fill_value=0)
    return dict(idx=idx, att=att, dif=dif, casa=casa, mu=mu, rho=rho, partite=partite)


def probabilita(m, casa, ospite):
    for s in (casa, ospite):
        if s not in m["idx"] or m["partite"].get(s, 0) < MIN_PARTITE:
            return None
    i, j = m["idx"][casa], m["idx"][ospite]
    lh = np.exp(m["mu"] + m["casa"] + m["att"][i] - m["dif"][j])
    la = np.exp(m["mu"] + m["att"][j] - m["dif"][i])
    g = np.arange(11)
    M = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    r = m["rho"]
    M[0, 0] *= 1 - lh * la * r
    M[0, 1] *= 1 + lh * r
    M[1, 0] *= 1 + la * r
    M[1, 1] *= 1 - r
    M /= M.sum()
    over = M[np.add.outer(g, g) > 2].sum()
    return np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum(),
                     over, 1 - over])


# ---------------- QUOTE E SELEZIONE ----------------
def quote(riga, prefisso, chiusura=False):
    c = "C" if chiusura else ""
    col = [f"{prefisso}{c}H", f"{prefisso}{c}D", f"{prefisso}{c}A",
           f"{prefisso}{c}>2.5", f"{prefisso}{c}<2.5"]
    return np.array([pd.to_numeric(riga.get(k), errors="coerce") for k in col],
                    dtype=float)


def senza_margine(q):
    p = np.full(5, np.nan)
    for gruppo in ([0, 1, 2], [3, 4]):
        if np.all(q[gruppo] > 1):
            inv = 1 / q[gruppo]
            p[gruppo] = inv / inv.sum()
    return p


def candidati(modello, riga):
    pm = probabilita(modello, riga.HomeTeam, riga.AwayTeam)
    if pm is None:
        return []
    q = quote(riga, "B365")
    media = quote(riga, "Avg")
    mercato = senza_margine(media if np.isfinite(media[:3]).all() else q)
    migliore = None
    for k in range(5):
        if not (np.isfinite(q[k]) and np.isfinite(mercato[k])):
            continue
        p = PESO_MODELLO * pm[k] + (1 - PESO_MODELLO) * mercato[k]
        ev = p * q[k] - 1
        if ev > SOGLIA and QUOTA_MIN <= q[k] <= QUOTA_MAX:
            if migliore is None or ev > migliore["vantaggio"]:
                migliore = dict(data=riga.Date, lega=riga.Div, casa=riga.HomeTeam,
                                ospite=riga.AwayTeam, esito=ESITI[k], quota=q[k],
                                prob=p, vantaggio=ev,
                                quota_minima=(1 + SOGLIA) / p)
    return [migliore] if migliore else []  # max 1 giocata per partita


def chiave_giornata(d):
    """Weekend (ven-lun) oppure turno infrasettimanale (mar-gio)."""
    d = pd.Timestamp(d)
    if d.weekday() == 0:
        d -= timedelta(days=1)
    anno, sett, _ = d.isocalendar()
    return f"{anno}-{sett:02d}-{'WE' if d.weekday() >= 4 else 'INF'}"


def vinta(esito, gh, ga):
    return {"1": gh > ga, "X": gh == ga, "2": gh < ga,
            "Over 2.5": gh + ga > 2, "Under 2.5": gh + ga < 3}[esito]


def clv(riga, esito, quota):
    """Quota presa rispetto alla quota 'giusta' di chiusura (>0 è buono)."""
    p = senza_margine(quote(riga, "Avg", chiusura=True))[ESITI.index(esito)]
    return quota * p - 1 if np.isfinite(p) else np.nan


# ---------------- COMANDI ----------------
def backtest(df, stagioni):
    inizio = stagione_corrente() - stagioni + 1
    test = df[df.Stagione >= inizio].copy()
    if test.empty:
        raise SystemExit("Nessuna partita nel periodo di prova.")
    test["g"] = test.Date.map(chiave_giornata)
    modelli, giocate = {}, []
    print("Backtest in corso (qualche minuto)...")
    for _, turno in test.groupby("g", sort=False):
        inizio_turno = turno.Date.min()
        scelte = []
        for lega, partite in turno.groupby("Div"):
            chiave = (lega, inizio_turno)
            if chiave not in modelli:
                modelli[chiave] = addestra(df[df.Div == lega], inizio_turno)
            if modelli[chiave] is None:
                continue
            for r in partite.to_dict("records"):
                riga = pd.Series(r)
                for c in candidati(modelli[chiave], riga):
                    c["ritorno"] = (PUNTATA * c["quota"]
                                    if vinta(c["esito"], r["FTHG"], r["FTAG"]) else 0)
                    c["clv"] = clv(riga, c["esito"], c["quota"])
                    c["stagione"] = r["Stagione"]
                    scelte.append(c)
        scelte.sort(key=lambda c: c["vantaggio"], reverse=True)
        giocate += scelte[: int(BUDGET // PUNTATA)]
    if not giocate:
        print("Nessuna giocata con questi parametri.")
        return
    g = pd.DataFrame(giocate)
    g.to_csv(BASE / "backtest.csv", index=False)

    def riepilogo(nome, x):
        speso = len(x) * PUNTATA
        utile = x.ritorno.sum() - speso
        print(f"{nome:<16}{len(x):>6}{speso:>10.0f}€{utile:>+10.2f}€"
              f"{utile / speso:>+8.1%}{(x.ritorno > 0).mean():>8.0%}"
              f"{x.clv.mean():>+8.1%}")

    print(f"\n{'':<16}{'Gioc.':>6}{'Speso':>11}{'Utile':>11}{'Resa':>8}"
          f"{'Vinte':>8}{'CLV':>8}")
    for s, x in g.groupby("stagione"):
        riepilogo(f"{s}/{(s + 1) % 100:02d}", x)
    for lega, x in g.groupby("lega"):
        riepilogo(LEGHE[lega], x)
    riepilogo("TOTALE", g)
    print("\nSe il CLV è zero o negativo, il modello non ha un vantaggio reale.")
    print("Dettaglio salvato in backtest.csv")


def leggi_registro():
    if REGISTRO.exists():
        return pd.read_csv(REGISTRO, parse_dates=["data"], dtype={"esito": str})
    return pd.DataFrame()


def giornata(df, offline):
    file = DATI / "fixtures.csv"
    if not scarica(URL + "fixtures.csv", file, offline, aggiorna=True):
        raise SystemExit("Calendario non disponibile.")
    fx = leggi_csv(file)
    oggi = pd.Timestamp(date.today())
    # solo partite non ancora iniziate (gli orari della fonte sono britannici)
    ora = pd.Timestamp.now(tz="Europe/London").tz_localize(None)
    orario = fx["Time"].astype(str) if "Time" in fx else pd.Series("", index=fx.index)
    inizio = fx.Date + pd.to_timedelta(orario + ":00", errors="coerce")
    fx = fx[fx.Div.isin(LEGHE) & (inizio.fillna(fx.Date) > ora)
            & (fx.Date <= oggi + timedelta(days=GIORNI_AVANTI))]
    if fx.empty:
        print(f"Nessuna partita in calendario nei prossimi {GIORNI_AVANTI} giorni.")
        return

    reg = leggi_registro()
    scelte = []
    for lega, partite in fx.groupby("Div"):
        m = addestra(df[df.Div == lega], oggi + timedelta(days=1))
        if m is None:
            continue
        for _, riga in partite.iterrows():
            scelte += candidati(m, riga)
    scelte.sort(key=lambda c: c["vantaggio"], reverse=True)

    speso, gia = {}, set()
    for r in reg.to_dict("records"):
        k = chiave_giornata(r["data"])
        speso[k] = speso.get(k, 0) + r["puntata"]
        gia.add((r["casa"], r["ospite"], r["data"]))

    nuove = []
    for c in scelte:
        k = chiave_giornata(c["data"])
        if (c["casa"], c["ospite"], c["data"]) in gia:
            continue
        if speso.get(k, 0) + PUNTATA > BUDGET:
            continue
        speso[k] = speso.get(k, 0) + PUNTATA
        nuove.append({**c, "puntata": PUNTATA, "reale": "no", "stato": "aperta",
                      "ritorno": np.nan, "clv": np.nan})

    righe = [f"REPORT del {datetime.now():%d/%m/%Y %H:%M}"]
    if not nuove:
        righe.append("Nessuna nuova giocata consigliata: si salta.")
    for c in nuove:
        righe.append(
            f"\n{c['data']:%d/%m} {LEGHE[c['lega']]}: {c['casa']} - {c['ospite']}\n"
            f"  {c['esito']} | quota rif. {c['quota']:.2f} | prob. {c['prob']:.0%} | "
            f"giocare {PUNTATA:.2f}€ SOLO se la quota è almeno {c['quota_minima']:.2f}\n"
            f"  Prima di giocare controlla infortuni, squalifiche e turnover.")
    testo = "\n".join(righe)
    print(testo)
    (BASE / f"report_{date.today():%Y-%m-%d}.txt").write_text(testo, encoding="utf-8")
    if nuove:
        nuovo = pd.DataFrame(nuove)
        tot = nuovo if reg.empty else pd.concat([reg, nuovo], ignore_index=True)
        tot.to_csv(REGISTRO, index=False)
        print("\nGiocate aggiunte a registro.csv (come virtuali).")


def bilancio(df):
    reg = leggi_registro()
    if reg.empty:
        print("Registro vuoto: lancia prima 'giornata'.")
        return
    reg["ritorno"] = reg["ritorno"].astype(float)
    reg["clv"] = reg["clv"].astype(float)
    for i, r in reg[reg.stato == "aperta"].iterrows():
        m = df[(df.Div == r.lega) & (df.HomeTeam == r.casa) & (df.AwayTeam == r.ospite)
               & ((df.Date - r.data).abs() <= timedelta(days=2))]
        if m.empty:
            continue
        p = m.iloc[0]
        ok = vinta(r.esito, p.FTHG, p.FTAG)
        reg.loc[i, "stato"] = "vinta" if ok else "persa"
        reg.loc[i, "ritorno"] = r.puntata * r.quota if ok else 0.0
        reg.loc[i, "clv"] = clv(p, r.esito, r.quota)
    # ricalcola i ritorni, così valgono le quote corrette a mano
    v = reg.stato == "vinta"
    reg.loc[v, "ritorno"] = reg.loc[v, "puntata"] * reg.loc[v, "quota"]
    reg.to_csv(REGISTRO, index=False)

    chiuse = reg[reg.stato != "aperta"]
    print(f"Giocate aperte: {(reg.stato == 'aperta').sum()}")
    for nome, x in [("Virtuali", chiuse[chiuse.reale != "si"]),
                    ("Reali", chiuse[chiuse.reale == "si"])]:
        if len(x):
            utile = x.ritorno.sum() - x.puntata.sum()
            print(f"{nome}: {len(x)} chiuse, utile {utile:+.2f}€ "
                  f"({utile / x.puntata.sum():+.1%}), CLV medio {x.clv.mean():+.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tool scommesse v1")
    ap.add_argument("comando", choices=["backtest", "giornata", "bilancio"])
    ap.add_argument("--stagioni", type=int, default=3, help="stagioni di backtest")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    storico = carica_storico(args.offline)
    if args.comando == "backtest":
        backtest(storico, args.stagioni)
    elif args.comando == "giornata":
        giornata(storico, args.offline)
    else:
        bilancio(storico)
