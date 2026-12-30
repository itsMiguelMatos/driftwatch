from html import escape
from pathlib import Path

def render(r,path):
    cards=[]
    for name in ("reference","current"):
        m=r[name]
        f=lambda x:"pending" if x is None else f"{x:.3f}"
        cards.append(f'<article><h3>{name.title()}</h3><strong>{m["coverage"]:.0%}</strong><p>Label coverage · {m["labels"]}/{m["predictions"]}</p><dl><dt>Accuracy</dt><dd>{f(m["accuracy"])}</dd><dt>Brier loss</dt><dd>{f(m["brier"])}</dd></dl></article>')
    rows=[]
    for k,v in r["js_divergence"].items():
        rows.append(f'<div class="row"><span>{escape(k)}</span><div class="track"><b style="width:{100*v:.3f}%;background:{"#b15b33" if k in r["drift_alerts"] else "#507b69"}"></b></div><em>{v:.3f}</em></div>')
    Path(path).write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Driftwatch | Cohort review</title><style>body{{margin:0;background:#f5f2e9;font:15px system-ui;color:#243529;padding:40px}}main{{max-width:1000px;margin:auto}}h1{{font:normal 52px Georgia;margin:0}}p{{color:#657467}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:20px;margin:32px 0}}article,section{{background:#fffdf6;border:1px solid #d6dacd;padding:24px;border-radius:8px}}strong{{font:normal 48px Georgia;color:#507b69}}dl{{display:grid;grid-template-columns:1fr 1fr;gap:10px}}dd{{text-align:right;margin:0}}.row{{display:grid;grid-template-columns:140px 1fr 55px;gap:14px;align-items:center;margin:20px 0}}.track{{background:#e4e6dd;height:14px;border-radius:5px;overflow:hidden}}b{{display:block;height:100%}}em{{font:14px monospace}}</style><main><h1>Driftwatch</h1><p>Delayed-label model review · {escape(r["status"])}</p><div class="cards">{''.join(cards)}</div><section><h2>Distribution shift</h2><p>Jensen–Shannon divergence, base 2 · alert threshold {r["threshold"]}</p>{''.join(rows)}<p>Accuracy and Brier loss use only labels available at the report cutoff. Partial coverage can bias these metrics.</p></section></main></html>''',encoding="utf-8")
