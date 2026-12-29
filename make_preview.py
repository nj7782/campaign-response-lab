"""Regenerate an offline summary using only the standard library and saved results."""
import csv
import json
from pathlib import Path

base = Path(__file__).resolve().parent
with (base / 'results/holdout.csv').open() as f:
    rows = list(csv.DictReader(f))
run = json.loads((base / "results/summary.json").read_text())
metrics = run["metrics"]


def rates(group):
    n = len(group)
    return (sum(int(r['responded_7d']) for r in group) / n,
            sum(float(r['probability']) for r in group) / n)


def panel(channel):
    items = [r for r in rows if channel == "all" or r["channel"] == channel]
    # Stable descending order breaks ties in file order, as in model.evaluate.
    items.reverse()
    items.sort(key=lambda r: float(r["probability"]))
    n = len(items)
    observed, predicted = rates(items)
    labels = ('Lowest', 'Second', 'Middle', 'Fourth', 'Highest')
    out = f"""<section class="panel {channel}">
    <div class="summary"><b>{n:,} events</b><span>{observed:.2%} observed</span>
    <span>{predicted:.2%} predicted</span></div>
    <div class="legend"><i></i> Observed <i class="pred"></i> Predicted</div>"""
    for i in reversed(range(5)):
        # Match the quantiles of ascending ranks in the Streamlit app.
        part = items[((n-1)*i//5+1 if i else 0):((n-1)*(i+1)//5+1)]
        out += f'<div class="group"><div>{labels[i]}<small>{len(part)} contacts</small></div><div>'
        for color, value in zip(('obs', 'pred'), rates(part)):
            out += f'<div class="track"><span class="{color}" style="width:{value/.60:.3%}"></span>{value:.1%}</div>'
        out += '</div></div>'
    return out + '</section>'


choices = {'all':'All channels','display':'Display','email':'Email','webinar':'Webinar'}
controls = ''.join(f'<input type="radio" id="{ch}" name="channel" {"checked" if ch=="all" else ""}>'
                   f'<label for="{ch}">{label}</label>' for ch, label in choices.items())
filters = ''.join(f'#{ch}:checked ~ .{ch} {{display:block}}' for ch in choices)
panels = ''.join(panel(ch) for ch in choices)
top = sorted(rows,key=lambda r:-float(r["probability"]))[:len(rows)//5]
response_count = sum(int(r['responded_7d']) for r in top)
page = """<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Campaign Response Lab · Evaluation</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#132f37;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:940px;margin:auto;padding:36px 30px}header{display:flex;align-items:center;justify-content:space-between;border-bottom:2px solid #006d64;padding-bottom:12px;font-weight:700;font-size:14px;color:#006d64}
header span{font-size:11px;letter-spacing:.12em;text-transform:uppercase}
h1{margin:26px 0 8px;letter-spacing:-.04em;font-size:clamp(26px,4.6vw,43px);line-height:1.15}p{margin:0 0 18px;color:#48616a;max-width:765px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);background:#123844;color:white;border-radius:12px;padding:20px 0;margin:22px 0}
.stats div{padding:0 22px;border-right:1px solid #41626a;font-size:14px;color:#d2e6e4}.stats div:last-child{border:0}
strong{display:block;font-size:30px;line-height:1.3;color:#fff;letter-spacing:-.02em}
article{background:white;border:1px solid #d7e3df;border-radius:12px;padding:20px 26px 12px}
h2{margin:0 0 12px;font-size:20px}input{position:absolute;width:1px;height:1px;opacity:0}label{display:inline-block;cursor:pointer;font-size:14px;padding:6px 13px;margin:3px 4px 3px 0;border:1px solid #c1d2d0;border-radius:22px}
input:checked+label{background:#006d64;border-color:#006d64;color:white}input:focus-visible+label{outline:3px solid #f69d3b}
.panel{display:none}.summary,.legend{display:flex;align-items:center;gap:18px;flex-wrap:wrap}
.summary{margin-top:14px;padding:12px 0;border-block:1px solid #e2ece9;font-size:14px}
.legend{justify-content:flex-end;gap:6px;color:#3f5860;font-size:13px;margin-top:8px}
i,.obs{background:#007c6d}i{width:10px;height:10px;margin-left:10px;display:inline-block}.pred{background:#627eac}
.group{display:grid;grid-template-columns:120px 1fr;align-items:center;padding:6px 0;gap:12px;font-size:14px;font-weight:650}
small{display:block;font-weight:400;color:#61767d}.track{display:flex;align-items:center;gap:6px;height:20px;font-size:13px;font-weight:500;background:linear-gradient(to right,#e4edec 1px,transparent 1px);background-size:33.3333% 100%}
.track span{height:11px;border-radius:0 2px 2px 0}.note{font-size:13px;color:#51666c;margin:12px 0 4px}footer{font-size:13px;padding-top:16px;color:#526c72}
@media(max-width:560px){main{padding:20px 14px}header{font-size:12px}header span{font-size:10px}.stats div{padding:0 10px;font-size:12px}strong{font-size:22px}article{padding:15px 12px}.summary{font-size:13px;gap:5px 12px}
.summary b{width:100%}.group{grid-template-columns:75px 1fr;gap:4px}label{font-size:12px;padding:6px 8px}.track{font-size:11px}p{font-size:14px}}
""" + filters + f"""</style><body><main><header>Campaign Response Lab <span>Synthetic data</span></header>
<h1>Who responds within seven days?</h1>
<p>In the final two campaign rounds, {response_count} of the {len(top)} highest-scoring contacts responded.
That’s {rates(top)[0]:.1%}, compared with {rates(rows)[0]:.1%} across all {len(rows):,} contacts.</p>
<div class="stats"><div><strong>{metrics['roc_auc']:.3f}</strong>ROC AUC</div>
<div><strong>{metrics['top_quintile_lift']:.2f}×</strong>Top 20% lift</div>
<div><strong>{metrics['log_loss']:.3f}</strong>Log loss</div></div>
<article><h2>Response rates by score group</h2>{controls}{panels}
<p class="note">Each channel is split into five groups by predicted probability. The figures above the chart update with your selection. The three headline metrics always use the full holdout.</p></article>
<footer>PyTorch classifier · {run['train_events']:,} training events · {len(rows):,} holdout events<br>
Lift describes how well the model ranks contacts. This simulation cannot establish whether the campaign caused a response.</footer></main></body></html>"""
(base / "preview.html").write_text(page, encoding="utf-8")
