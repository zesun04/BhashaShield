"""
BhashaShield - web app
Run from the BhashaShield folder:   python3 app.py
Then open:                          http://127.0.0.1:5050
"""
import os, re, sys, io, csv, json, socket, threading, webbrowser, contextlib, warnings
from pathlib import Path
import numpy as np
from flask import Flask, jsonify, request, Response

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
BASE = Path(__file__).resolve().parent

PORT = 5050      # not 5000: macOS AirPlay already uses 5000

# ---- names shown in the app (change here if you want other names) -------------------------------
MODELS = [
    {"key": "Model A", "name": "Chorus", "bangla": "",
     "tag": "Trained on all four forms",
     "about": "Learns from Standard Bangla, Chattogram, Sylheti and Noakhali together."},
    {"key": "Model B", "name": "Solo", "bangla": "",
     "tag": "Standard Bangla only",
     "about": "The baseline. It has only ever seen Standard Bangla."},
]

# ---- the same helper functions that were used to train the models --------------------------------
def tokenize(s):
    return re.findall(r"[ঀ-৿]+", s)

@contextlib.contextmanager
def silent():
    fd = os.dup(2); null = os.open(os.devnull, os.O_WRONLY); os.dup2(null, 2)
    old_err, old_hook = sys.stderr, sys.unraisablehook
    sys.stderr = io.StringIO(); sys.unraisablehook = lambda *a: None
    try:
        yield
    finally:
        sys.stderr, sys.unraisablehook = old_err, old_hook
        os.dup2(fd, 2); os.close(null); os.close(fd)

def predict_proba(bundle, texts, bert_vecs):
    # TF-IDF + scaled BanglaBERT vector side by side, then Logistic Regression
    from scipy.sparse import hstack, csr_matrix
    X = hstack([bundle["tfidf"].transform(texts), csr_matrix(bundle["scaler"].transform(bert_vecs) * bundle["weight"])]).tocsr()
    return bundle["clf"].predict_proba(X)[:, 1]

_bert = {}
def embed_bert(texts):
    with silent():
        if not _bert:
            import torch
            from transformers import AutoTokenizer, AutoModel
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            _bert.update(torch=torch, dev=dev,
                         tok=AutoTokenizer.from_pretrained("csebuetnlp/banglabert"),
                         model=AutoModel.from_pretrained("csebuetnlp/banglabert").to(dev).eval())
        torch, dev, tok, model = _bert["torch"], _bert["dev"], _bert["tok"], _bert["model"]
        enc = tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        with torch.no_grad():
            return model(**enc).last_hidden_state[:, 0, :].cpu().numpy()

# ---- if the app is already running, just open it in the browser ---------------------------------
def _already_running(port=PORT):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0

if __name__ == "__main__" and _already_running():
    webbrowser.open(f"http://127.0.0.1:{PORT}")
    sys.exit()

# ---- load models once ---------------------------------------------------------------------------
import joblib
with silent():
    _v2 = BASE / "models" / "models_v2.joblib"
    BUNDLES = joblib.load(_v2 if _v2.exists() else BASE / "models" / "models_v2.joblib")
    embed_bert(["ঠিক আছে"])          # warm-up, so the first check is fast

app = Flask(__name__)

@app.get("/")
def home():
    return Response(PAGE.replace("__MODELS__", json.dumps(MODELS, ensure_ascii=False)), mimetype="text/html")

@app.post("/api/check")
def check():
    text = " ".join(str((request.get_json(silent=True) or {}).get("text", "")).split())[:600]
    if not text:
        return jsonify(error="Please type a sentence."), 400
    with silent():
        vec = embed_bert([text])
        probs = {m["key"]: float(predict_proba(BUNDLES[m["key"]], [text], vec)[0]) for m in MODELS}
    return jsonify(text=text, results=[
        {"name": m["name"], "bangla": m["bangla"], "tag": m["tag"],
         "prob": round(probs[m["key"]], 4), "bully": probs[m["key"]] >= 0.5} for m in MODELS])

@app.get("/api/results")
def results():
    path = BASE / "results" / "model_v2_comparison.csv"
    if not path.exists():
        return jsonify(rows=[])
    label = {m["key"]: m["name"] for m in MODELS}
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"form": r["form"], "model": label.get(r["model"], r["model"]),
                         **{k: float(r[k]) for k in ("accuracy", "precision", "recall", "f1")}})
    return jsonify(rows=rows)

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BhashaShield</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Bengali:wght@400;500;600&family=Fraunces:opsz,wght@9..144,500;9..144,600&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#080b12; --bg2:#0d1220; --card:rgba(255,255,255,.04); --card-b:rgba(255,255,255,.09);
  --text:#eef1f7; --muted:#9aa4b8; --faint:#6b7489;
  --a1:#5eead4; --a2:#a78bfa; --bully:#fb7185; --safe:#4ade80; --warn:#fbbf24;
  --radius:20px;
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{
  font-family:"Inter","Noto Sans Bengali",system-ui,sans-serif;color:var(--text);background:var(--bg);
  min-height:100vh;line-height:1.55;-webkit-font-smoothing:antialiased;
  background-image:
    radial-gradient(900px 500px at 12% -8%,rgba(94,234,212,.16),transparent 60%),
    radial-gradient(800px 520px at 92% 4%,rgba(167,139,250,.18),transparent 60%),
    radial-gradient(700px 500px at 50% 110%,rgba(94,234,212,.08),transparent 60%);
  background-attachment:fixed;
}
.bn{font-family:"Noto Sans Bengali","Inter",sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:0 24px}
nav{display:flex;align-items:center;justify-content:space-between;padding:26px 0}
.brand{display:flex;align-items:center;gap:12px;font-weight:600;letter-spacing:.2px}
.brand svg{width:34px;height:34px}
.brand span{font-size:18px}
.pill{font-size:12px;color:var(--muted);border:1px solid var(--card-b);padding:6px 12px;border-radius:99px;background:var(--card)}
.hero{padding:46px 0 34px;text-align:center}
.eyebrow{display:inline-block;font-size:12px;letter-spacing:.18em;text-transform:uppercase;color:var(--a1);margin-bottom:18px}
h1{font-family:"Fraunces",Georgia,serif;font-weight:600;font-size:clamp(36px,6vw,64px);line-height:1.08;letter-spacing:-.02em}
h1 em{font-style:normal;background:linear-gradient(100deg,var(--a1),var(--a2));-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{max-width:640px;margin:20px auto 0;color:var(--muted);font-size:17px}
.forms{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-top:24px}
.forms span{font-size:13px;padding:6px 14px;border-radius:99px;border:1px solid var(--card-b);background:var(--card);color:#cfd6e6}

.panel{background:var(--card);border:1px solid var(--card-b);border-radius:var(--radius);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px)}
.checker{padding:26px;margin-top:14px;box-shadow:0 30px 80px -30px rgba(0,0,0,.7)}
.label{font-size:13px;color:var(--muted);margin-bottom:10px;display:flex;justify-content:space-between}
textarea{
  width:100%;min-height:118px;resize:vertical;background:rgba(0,0,0,.28);border:1px solid var(--card-b);color:var(--text);
  border-radius:14px;padding:16px 18px;font-size:18px;font-family:"Noto Sans Bengali","Inter",sans-serif;line-height:1.7;outline:none;transition:.2s}
textarea::placeholder{color:#59627a}
textarea:focus{border-color:rgba(94,234,212,.55);box-shadow:0 0 0 4px rgba(94,234,212,.10)}
.row{display:flex;gap:14px;align-items:center;justify-content:space-between;margin-top:16px;flex-wrap:wrap}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:13px;cursor:pointer;color:#cfd6e6;background:var(--card);border:1px solid var(--card-b);padding:7px 13px;border-radius:99px;transition:.18s;font-family:inherit}
.chip:hover{border-color:rgba(94,234,212,.5);color:#fff;transform:translateY(-1px)}
.btn{
  border:0;cursor:pointer;font-weight:600;font-size:15px;color:#06121a;padding:13px 26px;border-radius:14px;font-family:inherit;
  background:linear-gradient(100deg,var(--a1),var(--a2));transition:.2s;display:flex;gap:10px;align-items:center}
.btn:hover{transform:translateY(-1px);box-shadow:0 12px 30px -10px rgba(94,234,212,.5)}
.btn:disabled{opacity:.6;cursor:wait;transform:none}
.kbd{font-size:11px;opacity:.7;border:1px solid rgba(0,0,0,.3);padding:1px 6px;border-radius:6px}
.spin{width:16px;height:16px;border:2px solid rgba(6,18,26,.3);border-top-color:#06121a;border-radius:50%;animation:s .7s linear infinite;display:none}
.loading .spin{display:block}
@keyframes s{to{transform:rotate(360deg)}}
.err{color:var(--bully);font-size:14px;margin-top:12px;display:none}

#out{margin-top:26px;display:none}
.verdict{display:flex;align-items:center;gap:14px;padding:16px 20px;border-radius:16px;margin-bottom:16px;border:1px solid var(--card-b);background:var(--card)}
.verdict .dot{width:10px;height:10px;border-radius:50%}
.verdict b{font-weight:600}
.verdict small{color:var(--muted);margin-left:auto;font-size:13px;text-align:right}
.verdict.bully{border-color:rgba(251,113,133,.35);background:rgba(251,113,133,.07)}
.verdict.bully .dot{background:var(--bully);box-shadow:0 0 14px var(--bully)}
.verdict.safe{border-color:rgba(74,222,128,.3);background:rgba(74,222,128,.06)}
.verdict.safe .dot{background:var(--safe);box-shadow:0 0 14px var(--safe)}
.verdict.split{border-color:rgba(251,191,36,.35);background:rgba(251,191,36,.06)}
.verdict.split .dot{background:var(--warn);box-shadow:0 0 14px var(--warn)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.mc{padding:24px;display:flex;gap:22px;align-items:center;transition:.25s}
.mc h3{font-family:"Fraunces",serif;font-size:26px;font-weight:600;line-height:1.1}
.mc h3 span:empty{display:none}
.mc h3 span{font-family:"Noto Sans Bengali";font-size:15px;color:var(--muted);margin-left:8px;font-weight:400}
.mc p{font-size:13px;color:var(--muted);margin:6px 0 14px}
.tag{display:inline-block;font-size:12px;font-weight:600;padding:5px 12px;border-radius:99px;letter-spacing:.04em}
.tag.bully{background:rgba(251,113,133,.15);color:var(--bully)}
.tag.safe{background:rgba(74,222,128,.14);color:var(--safe)}
.gauge{position:relative;width:112px;height:112px;flex:none}
.gauge svg{transform:rotate(-90deg)}
.gauge .bg{stroke:rgba(255,255,255,.08)}
.gauge .fg{transition:stroke-dashoffset 1s cubic-bezier(.2,.8,.2,1)}
.gauge .num{position:absolute;inset:0;display:grid;place-items:center;text-align:center;font-weight:600;font-size:22px;padding-bottom:4px}
.gauge .num small{display:block;font-size:9px;font-weight:500;color:var(--muted);letter-spacing:.06em;text-transform:uppercase;margin-top:0}
.echo{margin-top:16px;font-size:14px;color:var(--muted)}
.echo q{color:#dfe5f3;font-size:16px;font-family:"Noto Sans Bengali"}

section{margin-top:84px}
h2{font-family:"Fraunces",serif;font-size:clamp(26px,3.6vw,36px);font-weight:600;letter-spacing:-.01em}
.sub{color:var(--muted);margin-top:8px;max-width:620px}
.perf{padding:28px;margin-top:26px}
.legend{display:flex;gap:20px;margin-bottom:20px;font-size:13px;color:var(--muted)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:8px}
.bars{display:grid;grid-template-columns:repeat(4,1fr);gap:22px;align-items:end;height:230px;border-bottom:1px solid var(--card-b);padding-bottom:0}
.grp{display:flex;gap:8px;align-items:flex-end;justify-content:center;height:100%}
.bar{width:34px;border-radius:9px 9px 2px 2px;position:relative;transition:height 1s cubic-bezier(.2,.8,.2,1);height:0}
.bar span{position:absolute;top:-22px;left:50%;transform:translateX(-50%);font-size:12px;font-weight:600;color:#dfe5f3}
.bar.a{background:linear-gradient(180deg,var(--a1),rgba(94,234,212,.35))}
.bar.b{background:linear-gradient(180deg,var(--a2),rgba(167,139,250,.35))}
.names{display:grid;grid-template-columns:repeat(4,1fr);gap:22px;margin-top:12px;text-align:center;font-size:14px;color:#cfd6e6}
.names small{display:block;color:var(--faint);font-size:12px}
.note{margin-top:18px;font-size:13px;color:var(--faint)}
table{width:100%;border-collapse:collapse;margin-top:24px;font-size:14px}
th,td{padding:11px 10px;text-align:right;border-bottom:1px solid var(--card-b)}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
th{color:var(--muted);font-weight:500;font-size:12px;letter-spacing:.06em;text-transform:uppercase}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:26px}
.step{padding:24px}
.step .n{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;font-weight:600;color:#06121a;background:linear-gradient(120deg,var(--a1),var(--a2));margin-bottom:16px}
.step h4{font-size:16px;margin-bottom:6px}
.step p{font-size:14px;color:var(--muted)}
footer{margin:90px 0 40px;padding-top:26px;border-top:1px solid var(--card-b);display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap;color:var(--faint);font-size:13px}
@media(max-width:760px){.grid,.steps{grid-template-columns:1fr}.mc{flex-direction:row}.bar{width:22px}.bars,.names{gap:10px}.wrap{padding:0 16px}}
.fade{animation:f .6s ease both}
@keyframes f{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
</style>
</head>
<body>
<div class="wrap">
  <nav>
    <div class="brand">
      <svg viewBox="0 0 40 40" fill="none"><defs><linearGradient id="g" x1="4" y1="2" x2="36" y2="38"><stop stop-color="#5eead4"/><stop offset="1" stop-color="#a78bfa"/></linearGradient></defs>
        <path d="M20 3 33 8v10c0 9-5.6 16.2-13 19C12.6 34.200 7 27 7 18V8L20 3Z" stroke="url(#g)" stroke-width="2.2" fill="rgba(94,234,212,.08)"/>
        <path d="M14 20.500l4.200 4.200L26.500 15" stroke="url(#g)" stroke-width="2.600" stroke-linecap="round" stroke-linejoin="round"/></svg>
      <span>BhashaShield</span>
    </div>
    <div class="pill">CSE299 · North South University</div>
  </nav>

  <header class="hero fade">
    <div class="eyebrow">Dialect-aware Bangla NLP</div>
    <h1>Detecting cyberbullying in<br><em>different form of Bangla</em></h1>
    <p class="lead">Type a message in Standard Bangla or in the Chattogram, Sylheti or Noakhali dialect. Two models read it and tell you whether it is bullying.</p>
    <div class="forms bn"><span>Standard Bangla</span><span>চট্টগ্রাম</span><span>সিলেটি</span><span>নোয়াখালী</span></div>
  </header>

  <main>
    <div class="panel checker fade" id="checker">
      <div class="label"><span>Message to check</span><span id="count">0 / 600</span></div>
      <textarea id="text" maxlength="600" placeholder="এখানে একটি বাক্য লিখুন…"></textarea>
      <div class="row">
        <div class="chips bn" id="chips"></div>
        <button class="btn" id="go"><span class="spin"></span><span id="goText">Check message</span><span class="kbd">⌘ ↵</span></button>
      </div>
      <div class="err" id="err"></div>

      <div id="out">
        <div class="verdict" id="verdict"><span class="dot"></span><b id="vTitle"></b><small id="vSub"></small></div>
        <div class="grid" id="cards"></div>
        <div class="echo" id="echo"></div>
      </div>
    </div>

    <section id="models">
      <h2>Two models, one question</h2>
      <p class="sub">Both use the same features and the same classifier. The only difference is what they learned from.</p>
      <div class="grid" style="margin-top:26px" id="about"></div>
    </section>

    <section id="results">
      <h2>How well do they work?</h2>
      <p class="sub">Average F1 score over 5-fold cross-validation. Every sentence was tested only when it was left out of training.</p>
      <div class="panel perf">
        <div class="legend"><span><i style="background:var(--a1)"></i>Chorus · all four forms</span><span><i style="background:var(--a2)"></i>Solo · Standard only</span></div>
        <div class="bars" id="bars"></div>
        <div class="names bn" id="names"></div>
        <table id="tbl"></table>
        <p class="note" id="note"></p>
      </div>
    </section>

    <section>
      <h2>How it works</h2>
      <div class="steps">
        <div class="panel step"><div class="n">1</div><h4>Read the meaning</h4><p>BanglaBERT turns the sentence into numbers that capture what it means.</p></div>
        <div class="panel step"><div class="n">2</div><h4>Add word signals</h4><p>TF-IDF adds which words and word pairs appear in the sentence.</p></div>
        <div class="panel step"><div class="n">3</div><h4>Weigh</h4><p>A Logistic Regression weighs both kinds of signal and gives the probability of bullying you see.</p></div>
      </div>
    </section>
  </main>

  <footer>
    <div>BhashaShield · Junior Design Project, CSE299 · Dr. Nabil Bin Hannan</div>
    <div>Zesun Thakur · Ahidul Hasan Dipu · Yameen Iftekhar</div>
  </footer>
</div>

<script>
const MODELS = __MODELS__;
const SAMPLES = [
  ["Friendly", "আপনার লেখাটা পড়ে অনেক ভালো লাগলো"],
  ["Insult", "তুই একটা অকর্মা, তোর দ্বারা কিছুই হবে না"],
  ["Threat", "তোকে মেরে ফেলব, সাবধানে থাক"],
  ["Sylheti", "এর সঠিক বিচার অউক, কে এই কাম করসে"],
  ["Noakhali", "হেগোরে ব্যান গরন দরকার হারামজাদারা"]
];
const $ = id => document.getElementById(id);
const text = $("text"), go = $("go");

$("chips").innerHTML = SAMPLES.map((s,i)=>`<button class="chip" data-i="${i}">${s[0]}</button>`).join("");
$("chips").onclick = e => { const b = e.target.closest(".chip"); if(!b) return; text.value = SAMPLES[b.dataset.i][1]; text.dispatchEvent(new Event("input")); run(); };
text.oninput = () => $("count").textContent = text.value.length + " / 600";
text.onkeydown = e => { if((e.metaKey||e.ctrlKey) && e.key==="Enter") run(); };
go.onclick = run;

$("about").innerHTML = MODELS.map(m=>`<div class="panel mc" style="display:block"><h3>${m.name}<span>${m.bangla}</span></h3><p style="margin:8px 0 0">${m.tag}. ${m.about}</p></div>`).join("");

const C = 2*Math.PI*46;
function gauge(p, bully){
  const col = bully ? "var(--bully)" : "var(--safe)";
  return `<div class="gauge"><svg width="112" height="112" viewBox="0 0 112 112">
    <circle class="bg" cx="56" cy="56" r="46" fill="none" stroke-width="9"/>
    <circle class="fg" cx="56" cy="56" r="46" fill="none" stroke-width="9" stroke-linecap="round" stroke="${col}" stroke-dasharray="${C}" stroke-dashoffset="${C}" data-p="${p}"/></svg>
    <div class="num">${Math.round(p*100)}%<small>bullying</small></div></div>`;
}
async function run(){
  const t = text.value.trim(); if(!t) return;
  $("err").style.display = "none"; go.disabled = true; go.classList.add("loading"); $("goText").textContent = "Checking";
  try{
    const r = await fetch("/api/check",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:t})});
    const d = await r.json(); if(!r.ok) throw new Error(d.error||"Something went wrong");
    show(d);
  }catch(e){ $("err").textContent = e.message; $("err").style.display = "block"; }
  go.disabled = false; go.classList.remove("loading"); $("goText").textContent = "Check message";
}
function show(d){
  $("out").style.display = "block";
  $("cards").innerHTML = d.results.map(m=>`
    <div class="panel mc fade">${gauge(m.prob,m.bully)}
      <div><h3>${m.name}<span>${m.bangla}</span></h3><p>${m.tag}</p>
      <span class="tag ${m.bully?"bully":"safe"}">${m.bully?"BULLYING":"NOT BULLYING"}</span></div></div>`).join("");
  requestAnimationFrame(()=>requestAnimationFrame(()=>document.querySelectorAll(".fg").forEach(c=>c.style.strokeDashoffset = C*(1-c.dataset.p))));
  const a = d.results[0], b = d.results[1], v = $("verdict");
  if(a.bully===b.bully){
    v.className = "verdict " + (a.bully?"bully":"safe");
    $("vTitle").textContent = a.bully ? "Both models see bullying" : "Both models see no bullying";
    $("vSub").textContent = "The models agree";
  }else{
    v.className = "verdict split";
    $("vTitle").textContent = "The models disagree";
    $("vSub").textContent = (a.bully? a.name : b.name) + " says bullying";
  }
  const q = document.createElement("q"); q.textContent = d.text; $("echo").textContent = "Checked: "; $("echo").appendChild(q);
}

async function perf(){
  const {rows} = await (await fetch("/api/results")).json();
  if(!rows.length){ $("results").style.display="none"; return; }
  const forms = ["standard","chittagonian","sylheti","noakhali"], nice = {standard:["Standard Bangla","মান বাংলা"],chittagonian:["Chattogram","চট্টগ্রাম"],sylheti:["Sylheti","সিলেটি"],noakhali:["Noakhali","নোয়াখালী"]};
  const get = (f,m)=>rows.find(r=>r.form===f && r.model===m.name);
  $("bars").innerHTML = forms.map(f=>`<div class="grp">${MODELS.map((m,i)=>{const r=get(f,m); return r?`<div class="bar ${i?"b":"a"}" data-h="${r.f1}"><span>${r.f1.toFixed(2)}</span></div>`:""}).join("")}</div>`).join("");
  $("names").innerHTML = forms.map(f=>`<div>${nice[f][0]}<small>${nice[f][1]}</small></div>`).join("");
  const lo = 0, hi = 1;
  setTimeout(()=>document.querySelectorAll(".bar").forEach(b=>b.style.height = (Math.max(0,(b.dataset.h-lo)/(hi-lo))*100)+"%"),150);
  const gaps = forms.map(f=>{const a=get(f,MODELS[0]), b=get(f,MODELS[1]); return a&&b?{f, a:a.f1, b:b.f1, d:a.f1-b.f1}:null}).filter(Boolean).sort((x,y)=>y.d-x.d);
  if(gaps.length){ const g=gaps[0]; $("note").textContent = `Biggest gap: ${nice[g.f][0]}, where ${MODELS[0].name} scores ${g.a.toFixed(2)} and ${MODELS[1].name} ${g.b.toFixed(2)}.`; }
  $("tbl").innerHTML = "<tr><th>Form</th><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>" +
    forms.flatMap(f=>MODELS.map(m=>{const r=get(f,m); return r?`<tr><td>${nice[f][0]}</td><td>${m.name}</td><td>${r.accuracy.toFixed(3)}</td><td>${r.precision.toFixed(3)}</td><td>${r.recall.toFixed(3)}</td><td><b>${r.f1.toFixed(3)}</b></td></tr>`:""})).join("");
}
perf();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print(f"BhashaShield is running at http://127.0.0.1:{PORT}  (close this window to stop it)")
    threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    app.run(host="127.0.0.1", port=PORT, debug=False)
