"""Crea la pagina web (sito/index.html) da registro.csv e backtest.csv."""
import os
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo
import pandas as pd
import scommesse as s


def riepilogo(x, puntata):
    if x.empty:
        return "ancora nessuna giocata conclusa"
    speso = puntata.sum()
    utile = x.ritorno.sum() - speso
    clv = x.clv.mean()
    t = f"{len(x)} giocate, utile {utile:+.2f}€ ({utile / speso:+.1%})"
    return t + (f", CLV medio {clv:+.1%}" if pd.notna(clv) else "")


reg = s.leggi_registro()
aperte, stato = [], ""
if not reg.empty:
    limite = pd.Timestamp.now().normalize()
    for r in reg[(reg.stato == "aperta") & (reg.data >= limite)].sort_values("data").itertuples():
        aperte.append(
            f"<div class=c><small>{r.data:%d/%m} · {s.LEGHE[r.lega]}</small>"
            f"<h3>{escape(r.casa)} – {escape(r.ospite)}</h3>"
            f"<p><b>{escape(r.esito)}</b> · {r.puntata:.2f}€ · solo se quota ≥ "
            f"<b>{r.quota_minima:.2f}</b></p></div>")
    for nome, filtro in [("Virtuali", reg.reale != "si"), ("Reali", reg.reale == "si")]:
        x = reg[filtro & (reg.stato != "aperta")]
        stato += f"<p><b>{nome}:</b> {riepilogo(x, x.puntata)}</p>"

prova = "<p>Non ancora eseguito.</p>"
file = s.BASE / "backtest.csv"
if file.exists():
    b = pd.read_csv(file)
    prova = f"<p>{riepilogo(b, pd.Series(s.PUNTATA, index=b.index))}</p>"

repo = os.environ.get("GITHUB_REPOSITORY", "")
bottone = (f'<a class=b href="https://github.com/{repo}/actions/workflows/scommesse.yml">'
           "Aggiorna ora</a>") if repo else ""
adesso = datetime.now(ZoneInfo("Europe/Rome"))
html = f"""<!doctype html><html lang=it><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<meta name=robots content=noindex><title>Le mie giocate</title>
<style>:root{{color-scheme:light dark}}body{{font-family:system-ui;max-width:34rem;margin:auto;padding:1rem}}
.c{{border:1px solid #8886;border-radius:12px;padding:0 1rem;margin:.75rem 0}}h3{{margin:.3rem 0}}
.b{{display:block;text-align:center;padding:.8rem;border-radius:10px;background:#1a7f37;color:#fff;text-decoration:none}}</style>
<h1>Le mie giocate</h1><p><small>Aggiornata il {adesso:%d/%m/%Y alle %H:%M}</small></p>{bottone}
<h2>Da valutare</h2>{''.join(aperte) or '<p>Nessuna giocata: si salta.</p>'}
<p><small>Controlla infortuni e turnover prima di giocare. Solo 18+, su siti ADM.</small></p>
<h2>Bilancio</h2>{stato or '<p>Registro vuoto.</p>'}<h2>Backtest</h2>{prova}</html>"""
(s.BASE / "sito").mkdir(exist_ok=True)
(s.BASE / "sito" / "index.html").write_text(html, encoding="utf-8")
print("Pagina creata.")
