# ruff: noqa: E501
"""The single web page: diary plus 7-day latent chart (no external assets)."""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MofLife</title><style>
body{font:16px/1.6 system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem;color:#2b2b2b;background:#faf8f5}
h1{margin:0 0 .5rem}section{background:#fff;border:1px solid #e6e0d8;border-radius:12px;padding:1rem;margin:1rem 0}
input,button{font:inherit;padding:.4rem .7rem;border:1px solid #ccc;border-radius:8px}
button{background:#7a5c46;color:#fff;border:0;cursor:pointer}svg{width:100%;height:220px}
small{color:#777}
</style></head><body>
<h1>MofLife</h1><small>Moflin's diary, written from touch, light and tone. No words are ever recorded.</small>
<section><input id="id" value="MF-00140" aria-label="Moflin ID"> <button id="go">Open diary</button></section>
<section><h3>Today</h3><p id="diary">&mdash;</p><small id="meta"></small></section>
<section><h3>Last 7 days</h3><svg id="chart" viewBox="0 0 640 220"></svg>
<small><b style="color:#c8643c">&#9632;</b> mood (valence) &nbsp; <b style="color:#3c78a8">&#9632;</b> liveliness (arousal)</small>
<p id="traits"></p></section>
<script>
const $=i=>document.getElementById(i);let es;
function line(vals,color){const n=vals.length;return '<polyline fill="none" stroke-width="3" stroke="'+color+'" points="'+
vals.map((v,i)=>(30+i*(580/Math.max(1,n-1)))+','+(110-v*95)).join(' ')+'"/>'}
$('go').onclick=async()=>{const id=encodeURIComponent($('id').value.trim());$('diary').textContent='';$('meta').textContent='';
 const r=await fetch('/v1/moflins/'+id+'/trajectory');if(!r.ok){$('diary').textContent='No data for this Moflin yet.';return}
 const t=await r.json();
 $('chart').innerHTML='<line x1="30" x2="610" y1="110" y2="110" stroke="#ddd"/>'+line(t.mean_va_by_day.map(x=>x[0]),'#c8643c')+line(t.mean_va_by_day.map(x=>x[1]),'#3c78a8');
 $('traits').textContent='Day '+t.device_day+' ('+t.attachment_stage+') · '+Object.entries(t.personality_now).map(([k,v])=>k+' '+Math.round(v*100)+'%').join(' · ');
 if(es)es.close();es=new EventSource('/v1/moflins/'+id+'/diary/stream');
 es.addEventListener('token',e=>$('diary').textContent+=JSON.parse(e.data).text);
 es.addEventListener('done',e=>{const d=JSON.parse(e.data);$('meta').textContent='Privacy '+d.critic.privacy+' · Care tips '+d.care_tip_ids.join(', ');es.close()});
 es.onerror=()=>es.close();};
</script></body></html>"""
