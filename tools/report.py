"""Build one self-contained, offline report from actual benchmark JSON."""
from pathlib import Path
import json
import sys

if len(sys.argv) != 5:
    raise SystemExit("usage: report.py COSINE.json L2.json OVERLAP.json OUTPUT.html")
data = [json.loads(Path(p).read_text()) for p in sys.argv[1:4]]
for x in data:
    if not x["synthetic"] or len(x["workloads"]) != 2:
        raise ValueError("expected synthetic VectorForge benchmark")
payload=json.dumps(data,separators=(',',':')).replace('<','\\u003c')
template=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VectorForge | ANN Performance Lab</title>
<style>
:root{color-scheme:dark;--bg:#0c1522;--panel:#152639;--line:#30465b;--mint:#79e3be;--text:#e6eff9;--muted:#a6bbcf;--warn:#ffc67c}*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at top right,#1d3952,var(--bg) 55%);font:16px/1.5 system-ui;color:var(--text)}main{max-width:1240px;margin:auto;padding:32px 24px 44px}h1{font-size:42px;letter-spacing:-1.7px;margin:0;color:var(--mint)}p{margin:.5em 0 1em}.muted{color:var(--muted)}h2{font-size:20px;margin:0 0 12px}.label{font-size:12px;font-weight:800;letter-spacing:1.5px;color:var(--mint)}header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}header .badge{border:1px solid #376454;border-radius:30px;background:#1b3d33;color:var(--mint);padding:8px 13px;font-weight:700;font-size:12px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px}.value{font-size:28px;font-weight:750;color:var(--mint);font-variant-numeric:tabular-nums}.controls{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}.controls select,input{width:100%;display:block;margin-top:6px}select{font:inherit;color:var(--text);background:#0d1d2e;border:1px solid #4a647c;border-radius:8px;padding:10px}input{accent-color:var(--mint)}.chartgrid{display:grid;grid-template-columns:1.4fr 1fr;gap:16px}.chart{min-height:240px;display:flex;flex-direction:column;gap:9px}.barrow{display:grid;grid-template-columns:80px 1fr 86px;gap:7px;align-items:center;font-size:12px}.barbg{height:17px;background:#0c1828;border-radius:4px;overflow:hidden}.bar{height:100%;border-radius:4px;background:#5790dc}.selected .bar{background:var(--mint)}.selected{font-weight:700;color:var(--mint)}.number{text-align:right;font-variant-numeric:tabular-nums}.tablewrap{overflow:auto;margin-top:16px}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}th,td{padding:11px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}th{color:var(--muted)}.flow{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:13px}.flow span{padding:9px 10px;background:#0d1d2e;border-radius:8px;border:1px solid var(--line)}footer{font-size:13px;color:var(--muted);margin-top:20px}a{color:#9bdbff}.warning{color:var(--warn)}@media(max-width:850px){.grid{grid-template-columns:1fr 1fr}.chartgrid,.controls{grid-template-columns:1fr}}@media(max-width:480px){main{padding:20px 10px}.grid{gap:6px}.card{padding:12px}.value{font-size:22px}.barrow{grid-template-columns:64px 1fr 74px}}
</style></head>
<body><main><header><div><div class="label">C++20 · VECTOR RETRIEVAL WORKBENCH</div><h1>VectorForge.</h1><p class="muted">Inverted file index · cosine / squared L2 · exact reference</p></div><div class="badge">ACTUAL SYNTHETIC BENCHMARK</div></header>
<p>Explore the tradeoff between search completeness and cost. Results below are replayed from measured C++ runs, not live query timing. Change the metric or workload and tune <code>nprobe</code>, the number of centroid posting lists examined.</p>
<section class="panel"><h2>Search configuration</h2><div class="controls"><label>Dataset / metric<select id="scenario"><option>Separable clusters · cosine</option><option>Separable clusters · squared L2</option><option>Overlapping clusters · cosine stress</option></select></label><label>Metadata filter<select id="workload"><option>No filter</option><option>Tag equality (one of six)</option></select></label></div><label>Centroid lists to search <strong id="nprobe"></strong><input id="probe" type="range" min="0" step="1" value="2"></label>
<p class="muted" id="dataset"></p><div class="flow"><span>Query vector</span>→<span>Rank centroids</span>→<span>Probe posting lists</span>→<span>Filter tags</span>→<span>Top-k heap</span></div></section>
<div class="grid"><div class="card"><div class="label">RECALL @ K</div><div class="value" id="recall"></div><span class="muted">vs exact reference</span></div><div class="card"><div class="label">P50 LATENCY</div><div class="value" id="lat"></div><span class="muted" id="speed"></span></div><div class="card"><div class="label">VECTORS VISITED</div><div class="value" id="visited"></div><span class="muted" id="budget"></span></div><div class="card"><div class="label">VECTORS SCORED</div><div class="value" id="scored"></div><span class="muted">after metadata filter</span></div></div>
<div class="chartgrid"><section class="panel"><h2>Recall @ k by search width</h2><div class="chart" id="recallchart"></div></section><section class="panel"><h2>Median latency (lower is better)</h2><div class="chart" id="latchart"></div></section></div>
<section class="panel tablewrap"><h2>Measured comparison</h2><table><thead><tr><th>Method</th><th>Recall</th><th>Visited</th><th>Scored</th><th>P50 μs</th><th>P95 μs</th></tr></thead><tbody id="rows"></tbody></table></section>
<section class="panel" style="margin-top:16px"><h2>What the result means</h2><p id="insight"></p><p class="muted" id="memory"></p><p class="warning">Synthetic clusters deliberately simplify the search task. More overlapping clusters can require much wider probes. Timing is hardware/load-dependent and is not a production service SLA. No real embeddings, user data or network requests are used.</p></section>
<footer>Architecture: C++20 farthest-first centroid initialization, Lloyd updates, contiguous vector store, inverted postings, metadata-aware top-k heap, binary snapshots. Educational AI-assisted prototype. Report generated by Python from saved C++ benchmark results.</footer>
</main><script>
const samples=__DATA__;
const $=x=>document.getElementById(x), pct=x=>(100*x).toFixed(2)+'%', f=x=>Number(x).toLocaleString('en-US',{maximumFractionDigits:1});
function render(reset=false){
 const d=samples[$('scenario').selectedIndex], w=d.workloads[$('workload').selectedIndex], exact=w.results[0], approx=w.results.slice(1);
 $('probe').max=String(approx.length-1);if(reset)$('probe').value=String(Math.min(2,approx.length-1));
 const choice=approx[Number($('probe').value)];
 $('nprobe').textContent=choice.nprobe+' / '+d.centroids;
 $('dataset').textContent=f(d.rows)+' indexed vectors · '+d.dimension+' dimensions · '+d.centroids+' centroids · '+d.queries+' independent synthetic queries · k='+d.k+' · latent spread '+d.cluster_spread+' / noise '+d.noise_sigma;
 $('recall').textContent=pct(choice.recall_at_k);$('lat').textContent=f(choice.p50_us)+' μs';$('speed').textContent=(exact.p50_us/choice.p50_us).toFixed(2)+'× exact p50 / IVF p50';
 $('visited').textContent=f(choice.mean_visited);$('budget').textContent=pct(choice.mean_visited/d.rows)+' of indexed vectors';
 $('scored').textContent=f(choice.mean_scored);
 function chart(id,key,max,format){let root=$(id);root.replaceChildren();for(let row of w.results){let line=document.createElement('div');line.className='barrow'+(row===choice?' selected':'');let text=document.createElement('span');text.textContent=row.algorithm==='exact'?'Exact':'IVF '+row.nprobe;let track=document.createElement('div');track.className='barbg';let bar=document.createElement('div');bar.className='bar';bar.style.width=Math.min(100,row[key]/max*100)+'%';track.append(bar);let val=document.createElement('span');val.className='number';val.textContent=format(row[key]);line.append(text,track,val);root.append(line);}}
 chart('recallchart','recall_at_k',1,pct);chart('latchart','p50_us',Math.max(...w.results.map(x=>x.p50_us)),x=>f(x)+' μs');
 const table=$('rows');table.replaceChildren();for(let row of w.results){const tr=document.createElement('tr');if(row===choice)tr.className='selected';for(let val of [row.algorithm==='exact'?'Exact':'IVF '+row.nprobe,pct(row.recall_at_k),f(row.mean_visited),f(row.mean_scored),f(row.p50_us),f(row.p95_us)]){let cell=document.createElement('td');cell.textContent=val;tr.append(cell);}table.append(tr);}
 $('insight').textContent='With '+choice.nprobe+' lists, IVF recovered '+pct(choice.recall_at_k)+' of the reference neighbors on average. Missed neighbors are points in unvisited lists; distance scoring within visited lists is exact. Increasing nprobe reduces this miss risk but visits/scans more vectors. At all centroids, the result is exact and centroid-ranking overhead may make it slower than a flat scan.';
 $('memory').textContent='Index logical payload: '+f(d.logical_payload_bytes/1024/1024)+' MiB (vectors, tags, centroids, assignments, posting IDs; excludes allocation overhead/RSS). Build time for this run: '+f(d.train_ms)+' ms.';
}
$('scenario').addEventListener('change',()=>render(true));$('workload').addEventListener('change',()=>render(false));$('probe').addEventListener('input',()=>render(false));render(true);
</script></body></html>"""
Path(sys.argv[4]).write_text(template.replace("__DATA__",payload),encoding="utf-8")
