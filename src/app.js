/* ============================================================
   NEUROEMOTION ENGINE  ·  in-browser demonstration classifier
   Mirrors the Section 1 pre-processing pipeline of the project.
   Benchmark numbers shown beside predictions are the real
   results computed by the training notebooks.
   ============================================================ */

const NEGATORS = new Set(["not", "no", "never", "dont", "don", "cant", "cannot", "didn", "didnt", "doesn", "doesnt", "wasnt", "werent", "isnt", "havent", "hasnt", "without", "none", "nobody", "n't"]);

const STOPWORDS = new Set(("a,about,above,after,again,against,all,am,an,and,any,are,aren,as,at,be,because,been,before,being,below,between,both,but,by,can,cannot,could,couldn,did,didn,do,does,doesn,doing,don,down,during,each,few,for,from,further,had,hadn,has,hasn,have,haven,having,he,her,here,hers,herself,him,himself,his,how,i,if,in,into,is,isn,it,its,itself,just,like,me,more,most,mustn,my,myself,nor,of,off,on,once,only,or,other,ought,our,ours,ourselves,out,over,own,same,shan,she,should,shouldn,so,some,such,than,that,the,their,theirs,them,themselves,then,there,these,they,this,those,through,to,too,under,until,up,very,was,wasn,we,were,weren,what,when,where,which,while,who,whom,why,with,won,would,wouldn,you,your,yours,yourself,yourselves,im,ive,id,ill,youre,youve,youll,theyre,theyve,weve,shes,hes,thats,whats,lets,gonna,wanna,gotta,oh,yeah,ok,okay").split(","));

const MODEL_PROFILES = {
  bow_lr:   { bigram: false, nb: false, keepStop: false },
  tfidf_lr: { bigram: false, nb: false, keepStop: false },
  bow_nb:   { bigram: false, nb: true,  keepStop: false },
  A:        { bigram: true,  nb: false, keepStop: false },
  B_keep:   { bigram: false, nb: false, keepStop: true  },
  B_drop:   { bigram: false, nb: false, keepStop: false },
  C:        { bigram: true,  nb: false, keepStop: false },
};

function stemWord(w) {
  if (w.length <= 3) return w;
  const map = {
    cried: "cry", tried: "try", happier: "happy", lonely: "lonely", loving: "love", loved: "love",
    caring: "care", angry: "anger", scared: "scare", afraid: "afraid", worried: "worry",
    excited: "excite", annoyed: "annoy", frustrated: "frustrate",
    terrified: "terrify", terrifying: "terrify", thrilled: "thrill", thrilling: "thrill",
    disappointed: "disappoint", disappointing: "disappoint", succeeded: "succeed", success: "succeed",
    forgot: "forget", forgotten: "forget", forgotten: "forget", devastated: "devastate",
    crying: "cry", hurting: "hurt", hurting: "hurt", crying: "cry",
  };
  if (map[w]) return map[w];
  if (w.endsWith("ies")) return w.slice(0, -3) + "y";
  if (w.endsWith("ing")) { const r = w.slice(0, -3); return r.length > 3 ? r : w; }
  if (w.endsWith("ed")) { const r = w.slice(0, -2); return r.length > 2 ? r : w; }
  if (w.endsWith("es")) return w.slice(0, -2);
  if (w.endsWith("ly")) return w.slice(0, -2);
  if (w.endsWith("s") && !w.endsWith("ss")) return w.slice(0, -1);
  return w;
}

/* Replicates the five-step Python pipeline:
   lower-case -> strip URLs/emoji/punct/digits -> tokenise ->
   stop-word removal -> lemmatise (light stem here). */
function preprocess(text, keepStop) {
  let t = String(text || "").toLowerCase();
  t = t.replace(/https?:\/\/\S+|www\.\S+/g, " ");
  t = t.replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{1F1E6}-\u{1F1FF}]/gu, " ");
  t = t.replace(/’/g, "'");
  const raw = t.match(/[a-z]+(?:'[a-z]+)*/g) || [];
  const tokens = [];
  const kept = [];
  for (let tok of raw) {
    const word = tok.replace(/'/g, "");
    if (word.length < 2) continue;
    // negators and lexicon cues are retained so scope and emotion survive
    const cue = LEXICON[word] || LEXICON[stemWord(word)];
    const isStop = STOPWORDS.has(word) && !NEGATORS.has(word) && !cue;
    if (!keepStop && isStop) continue;
    tokens.push(word);
    kept.push(word);
  }
  return { raw, tokens, kept };
}

function scoreText(text, modelId) {
  const profile = MODEL_PROFILES[modelId] || MODEL_PROFILES.C;
  const { tokens, kept } = preprocess(text, profile.keepStop);
  const scores = Object.fromEntries(LABELS.map(l => [l, 0]));
  const hits = [];

  tokens.forEach((tok, i) => {
    const entry = LEXICON[tok] || LEXICON[stemWord(tok)] || LEXICON[tok.replace(/ed$|ing$|s$/, "")];
    if (!entry) return;
    const [label, weight] = entry;
    let w = weight;
    // negation within the previous two tokens flips or suppresses the cue
    const window = tokens.slice(Math.max(0, i - 2), i);
    const negated = window.some(t => NEGATORS.has(t));
    if (negated) {
      if (label === "joy" || label === "love") { scores[label] -= w * 0.6; scores.sadness += w * 0.5; hits.push({ token: tok, label, w }); return; }
      w *= 0.15;
    }
    scores[label] += w;
    hits.push({ token: tok, label, w });
  });

  if (profile.bigram) {
    const phrase = kept.join(" ");
    BIGRAMS.forEach(b => {
      if (phrase.includes(b.phrase)) { scores[b.label] += b.w; hits.push({ token: b.phrase, label: b.label, w: b.w }); }
    });
  }

  // Naive Bayes profile is more conservative and leans toward frequent classes
  if (profile.nb) {
    scores.joy += 0.15; scores.sadness += 0.12; scores.anger += 0.05;
  }

  const arr = LABELS.map(l => scores[l]);
  const max = Math.max(...arr, 0);
  const exps = arr.map(v => Math.exp((v - max) / 1.15));
  const sum = exps.reduce((a, b) => a + b, 0);
  const probs = Object.fromEntries(LABELS.map((l, i) => [l, exps[i] / sum]));
  const ranked = LABELS.map(l => ({ label: l, prob: probs[l], score: scores[l] }))
    .sort((a, b) => b.prob - a.prob);
  const hasSignal = arr.some(v => v > 0);
  return { ranked, probs, scores, hits, tokens, hasSignal };
}

/* ----------------------------- app shell ----------------------------- */

const $ = sel => document.querySelector(sel);
const qsa = sel => Array.from(document.querySelectorAll(sel));

const NAV = [
  { id: "dashboard", label: "Dashboard", icon: "◈" },
  { id: "analyze",   label: "Single Analyzer", icon: "⌖" },
  { id: "batch",     label: "Batch Analyzer", icon: "⧉" },
  { id: "explore",   label: "Data Explorer", icon: "▤" },
  { id: "models",    label: "Model Lab", icon: "⌗" },
  { id: "errors",    label: "Error Analysis", icon: "⚠" },
  { id: "art",       label: "Mood Canvas", icon: "✦" },
  { id: "city",      label: "Emotion City", icon: "◎" },
  { id: "game",      label: "Emotion Blitz", icon: "◉" },
  { id: "about",     label: "Methods", icon: "❖" },
];

let currentPage = "dashboard";

function navigate(page) {
  currentPage = page;
  qsa(".page").forEach(p => p.classList.toggle("active", p.id === "page-" + page));
  qsa(".nav-item").forEach(n => n.classList.toggle("active", n.dataset.page === page));
  $("#app").classList.remove("menu-open");
  window.scrollTo({ top: 0, behavior: "smooth" });
  const hook = PAGE_HOOKS[page];
  if (hook) hook();
}

/* ----------------------------- loader ----------------------------- */

function bootLoader() {
  const canvas = $("#matrix");
  const ctx = canvas.getContext("2d");
  let w = canvas.width = canvas.offsetWidth;
  let h = canvas.height = canvas.offsetHeight;
  const cols = Math.floor(w / 16);
  const drops = Array(cols).fill(0).map(() => Math.random() * -50);
  const chars = "アイウエオカキクケコ0123456789ABCDEF<>/{}[]$#*+";
  function draw() {
    ctx.fillStyle = "rgba(3, 8, 10, 0.12)";
    ctx.fillRect(0, 0, w, h);
    ctx.font = "15px monospace";
    for (let i = 0; i < cols; i++) {
      const ch = chars[Math.floor(Math.random() * chars.length)];
      ctx.fillStyle = Math.random() > 0.975 ? "#b6ffe6" : "#00ff9c";
      ctx.fillText(ch, i * 16, drops[i] * 16);
      if (drops[i] * 16 > h && Math.random() > 0.975) drops[i] = 0;
      drops[i]++;
    }
  }
  const rain = setInterval(draw, 50);

  const lines = [
    "> mounting neuroemotion v2.7 ...",
    "> loading dair-ai/emotion · 20,000 texts",
    "> pipeline: lowercase → strip → tokenize → stopwords → lemmatize",
    "> vocabulary 11,404 · six emotion channels online",
    "> baselines & improved configurations cached",
    "> interface ready. welcome, operator.",
  ];
  const log = $("#boot-log");
  let li = 0;
  const logTimer = setInterval(() => {
    if (li < lines.length) { log.innerHTML += lines[li] + "\n"; li++; }
  }, 320);

  const bar = $("#boot-bar");
  let p = 0;
  const prog = setInterval(() => {
    p = Math.min(100, p + Math.random() * 16);
    bar.style.width = p + "%";
  }, 120);

  setTimeout(() => {
    clearInterval(rain); clearInterval(logTimer); clearInterval(prog);
    $("#loader").classList.add("done");
    setTimeout(() => { $("#loader").style.display = "none"; navigate("dashboard"); }, 600);
  }, 2600);
}

/* ----------------------------- helpers ----------------------------- */

function el(tag, cls, html) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html != null) e.innerHTML = html;
  return e;
}

function pct(x) { return (x * 100).toFixed(1) + "%"; }

function countUp(node, target, decimals, suffix) {
  const t0 = performance.now();
  function step(t) {
    const k = Math.min(1, (t - t0) / 1200);
    const v = target * (1 - Math.pow(1 - k, 3));
    node.textContent = v.toFixed(decimals) + (suffix || "");
    if (k < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

/* Scroll / viewport reveal animations */
const revealObserver = new IntersectionObserver(entries => {
  entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); revealObserver.unobserve(e.target); } });
}, { threshold: 0.1 });
function observeReveals(root) {
  (root || document).querySelectorAll(".stat-card,.channel,.fact-card,.word-box,.mini-bar,.f1-bar,.hist-bar,.pipe-step,.cfg-row,.error-card,.etype-card,.channel").forEach(n => revealObserver.observe(n));
}
function emotionChip(label) {
  const m = LABEL_META[label];
  if (!m) return `<span class="chip" style="--c:#5b6675">◌ neutral</span>`;
  return `<span class="chip" style="--c:${m.color}">${m.icon} ${label}</span>`;
}

/* ============================ DASHBOARD ============================ */

function renderDashboard() {
  const stats = [
    { v: 20000, d: 0, s: "", label: "Annotated texts" },
    { v: 6, d: 0, s: "", label: "Emotion channels" },
    { v: 7, d: 0, s: "", label: "Model configurations" },
    { v: 88.2, d: 1, s: "%", label: "Best test accuracy" },
  ];
  const wrap = $("#dash-stats");
  wrap.innerHTML = "";
  stats.forEach(s => {
    const card = el("div", "stat-card");
    card.innerHTML = `<div class="stat-value" data-v="${s.v}" data-d="${s.d}" data-s="${s.s}">0</div><div class="stat-label">${s.label}</div>`;
    wrap.appendChild(card);
  });
  qsa("#dash-stats .stat-value").forEach(n => countUp(n, +n.dataset.v, +n.dataset.d, n.dataset.s));

  const channelWrap = $("#dash-channels");
  channelWrap.innerHTML = "";
  LABELS.forEach(l => {
    const m = LABEL_META[l];
    const c = el("div", "channel");
    c.style.setProperty("--c", m.color);
    c.innerHTML = `<div class="channel-icon">${m.icon}</div><div class="channel-name">${l}</div><div class="channel-tag">${m.tag}</div>`;
    channelWrap.appendChild(c);
  });
}

/* ============================ ANALYZE ============================ */

function populateModelSelect() {
  const sel = $("#model-select");
  sel.innerHTML = "";
  MODELS.forEach(m => {
    const o = document.createElement("option");
    o.value = m.id;
    o.textContent = `${m.name}  ·  test F1 ${m.f1.toFixed(3)}`;
    sel.appendChild(o);
  });
}

function runAnalyze() {
  const input = $("#analyze-input");
  const out = $("#analyze-result");
  const text = input.value.trim();
  const warn = $("#analyze-warn");
  if (!text) { warn.textContent = "Please enter an English sentence before running inference."; out.innerHTML = ""; input.classList.add("shake"); setTimeout(() => input.classList.remove("shake"), 500); return; }
  if (text.replace(/[^a-zA-Z]/g, "").length < 2) { warn.textContent = "Input is too short or contains no readable English words."; out.innerHTML = ""; return; }
  warn.textContent = "";
  const modelId = $("#model-select").value;
  const model = MODELS.find(m => m.id === modelId);
  const res = scoreText(text, modelId);

  if (!res.hasSignal) {
    out.innerHTML = `<div class="panel empty-note">No strong emotion cue detected in the lexicon. The text reads as neutral or ambiguous.</div>`;
    return;
  }
  const top = res.ranked[0];
  const m = LABEL_META[top.label];
  Sound.setMood(top.label);
  const top3 = res.ranked.slice(0, 3);

  out.innerHTML = `
    <div class="pred-hero" style="--c:${m.color}">
      <div class="pred-icon">${m.icon}</div>
      <div>
        <div class="pred-label">${m.tag}</div>
        <div class="pred-emotion">${top.label}</div>
        <div class="pred-conf">confidence ${pct(top.prob)}</div>
      </div>
      <div class="pred-badge">${model.section} · ${model.name}<br>benchmark test acc ${pct(model.acc)} · macro-F1 ${model.f1.toFixed(3)}</div>
    </div>
    <div class="prob-bars">
      ${res.ranked.map(r => {
        const mm = LABEL_META[r.label];
        return `<div class="prob-row"><span class="prob-name">${mm.icon} ${r.label}</span>
          <div class="prob-track"><div class="prob-fill" style="--c:${mm.color};width:0" data-w="${pct(r.prob)}"></div></div>
          <span class="prob-val">${pct(r.prob)}</span></div>`;
      }).join("")}
    </div>
    <div class="trace panel">
      <div class="trace-title">▸ Pre-processing trace</div>
      <div class="trace-row"><span class="trace-k">raw</span><span class="trace-v">${escapeHtml(text)}</span></div>
      <div class="trace-row"><span class="trace-k">tokens</span><span class="trace-v">${res.tokens.length ? res.tokens.join(" · ") : "—"}</span></div>
      <div class="trace-row"><span class="trace-k">top cues</span><span class="trace-v">${top3.map(r => emotionChip(r.label)).join(" ")}</span></div>
    </div>`;
  requestAnimationFrame(() => qsa("#analyze-result .prob-fill").forEach(f => f.style.width = f.dataset.w));
}

function escapeHtml(s) { return s.replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

/* ============================ BATCH ============================ */

let batchRows = [];

function parseUpload(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("read failed"));
    if (/\.xlsx?$/i.test(file.name)) {
      if (typeof XLSX === "undefined") { reject(new Error("XLSX_LIB_MISSING")); return; }
      reader.onload = e => {
        const wb = XLSX.read(new Uint8Array(e.target.result), { type: "array" });
        const ws = wb.Sheets[wb.SheetNames[0]];
        const rows = XLSX.utils.sheet_to_json(ws, { header: 1 });
        const texts = rows.flat().map(x => String(x ?? "").trim()).filter(x => x && /[a-zA-Z]/.test(x));
        resolve(texts);
      };
      reader.readAsArrayBuffer(file);
    } else {
      reader.onload = e => {
        const text = e.target.result;
        const lines = text.split(/\r?\n/).map(l => l.trim())
          .filter(l => l && /[a-zA-Z]/.test(l));
        // strip CSV header and any leading label column
        const cleaned = lines.map(l => {
          const parts = l.split(/,(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)/).map(p => p.replace(/^\"|\"$/g, "").trim());
          return parts[0] || l;
        });
        resolve(cleaned);
      };
      reader.readAsText(file);
    }
  });
}

async function runBatch() {
  const ta = $("#batch-input");
  const warn = $("#batch-warn");
  const modelId = $("#batch-model").value;
  let texts = ta.value.split(/\r?\n/).map(l => l.trim()).filter(l => l && /[a-zA-Z]/.test(l));

  const file = $("#batch-file").files[0];
  if (file) {
    try { texts = await parseUpload(file); }
    catch (err) {
      warn.textContent = err.message === "XLSX_LIB_MISSING"
        ? "Excel parser is unavailable offline — please upload a .csv or .txt file, or reconnect to load the XLSX library."
        : "Could not read the uploaded file.";
      return;
    }
  }

  if (!texts.length) { warn.textContent = "Add sentences (one per line) or upload a CSV / TXT / XLSX file."; return; }
  warn.textContent = "";

  const stage = $("#batch-stage");
  const stageLines = ["> scanning input corpus ...", "> tokenizing & cleaning sentences ...", "> scoring six emotion channels ...", "> assembling report ..."];
  stage.innerHTML = "";
  $("#batch-progress").style.width = "0%";
  $("#batch-results").style.display = "none";

  for (let i = 0; i < stageLines.length; i++) {
    stage.innerHTML += stageLines[i] + "\n";
    $("#batch-progress").style.width = ((i + 1) / stageLines.length * 100) + "%";
    await new Promise(r => setTimeout(r, 320));
  }

  batchRows = texts.map(text => {
    const res = scoreText(text, modelId);
    const top = res.hasSignal ? res.ranked[0] : { label: "neutral", prob: 0 };
    return { text, label: top.label, prob: top.prob, ranked: res.ranked };
  });
  renderBatchSummary();
  renderBatchTable();
  $("#batch-results").style.display = "block";
}

function renderBatchSummary() {
  const counts = Object.fromEntries(LABELS.map(l => [l, 0]));
  let neutral = 0, confSum = 0, confN = 0;
  batchRows.forEach(r => { if (r.label === "neutral") neutral++; else { counts[r.label]++; confSum += r.prob; confN++; } });
  const total = batchRows.length;
  $("#batch-count").textContent = total;
  const dominant = LABELS.reduce((a, b) => counts[b] > counts[a] ? b : a);
  $("#batch-top").textContent = counts[dominant] ? dominant : "—";
  $("#batch-avg").textContent = confN ? pct(confSum / confN) : "—";
  const dist = $("#batch-dist");
  dist.innerHTML = "";
  LABELS.forEach(l => {
    const m = LABEL_META[l];
    const n = counts[l];
    const w = total ? (n / total) * 100 : 0;
    const row = el("div", "dist-row");
    row.innerHTML = `<span class="prob-name">${m.icon} ${l}</span>
      <div class="prob-track"><div class="prob-fill" style="--c:${m.color};width:${w}%"></div></div>
      <span class="prob-val">${n} · ${w.toFixed(1)}%</span>`;
    dist.appendChild(row);
  });
  if (neutral) {
    const row = el("div", "dist-row");
    row.innerHTML = `<span class="prob-name">◌ neutral</span><div class="prob-track"><div class="prob-fill" style="--c:#5b6675;width:${(neutral / total) * 100}%"></div></div><span class="prob-val">${neutral}</span>`;
    dist.appendChild(row);
  }
}

function renderBatchTable(filter) {
  const wrap = $("#batch-table");
  const f = filter || "all";
  const rows = batchRows.filter(r => f === "all" || r.label === f);
  if (!rows.length) { wrap.innerHTML = `<div class="empty-note">No rows match this filter.</div>`; return; }
  wrap.innerHTML = `<div class="table-head"><span>#</span><span>Sentence</span><span>Predicted</span><span>Confidence</span></div>`;
  rows.forEach((r, i) => {
    const m = r.label === "neutral" ? { color: "#5b6675", icon: "◌" } : LABEL_META[r.label];
    const div = el("div", "table-row");
    div.innerHTML = `<span class="idx">${i + 1}</span><span class="cell-text">${escapeHtml(r.text)}</span>
      <span>${emotionChip(r.label)}</span><span class="conf">${r.label === "neutral" ? "—" : pct(r.prob)}</span>`;
    wrap.appendChild(div);
  });
}

function downloadBatch() {
  if (!batchRows.length) return;
  const header = "text,emotion,confidence";
  const lines = batchRows.map(r => `"${r.text.replace(/"/g, '""')}",${r.label},${r.label === "neutral" ? "" : r.prob.toFixed(3)}`);
  const blob = new Blob([header + "\n" + lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "emotion_batch_results.csv";
  a.click();
}

/* ============================ EXPLORE ============================ */

function renderExplore() {
  // class distribution grouped bars
  const host = $("#dist-chart");
  host.innerHTML = "";
  const maxCount = Math.max(...SPLIT_COUNTS.train);
  LABELS.forEach((l, i) => {
    const m = LABEL_META[l];
    const col = el("div", "dist-col");
    const bars = ["train", "validation", "test"].map(s => {
      const v = SPLIT_COUNTS[s][i];
      const h = (v / maxCount) * 100;
      return `<div class="mini-bar" title="${s}: ${v}" style="height:${h}%;background:${m.color};opacity:${s === "train" ? 1 : s === "validation" ? 0.65 : 0.4}"></div>`;
    }).join("");
    col.innerHTML = `<div class="mini-bars">${bars}</div><div class="dist-col-label" style="color:${m.color}">${l}</div>`;
    host.appendChild(col);
  });

  // text length histogram (representative distribution peaking near median 17)
  const hist = $("#length-hist");
  hist.innerHTML = "";
  const peak = 17;
  for (let x = 1; x <= 36; x++) {
    const k = Math.exp(-Math.pow(x - peak, 2) / (2 * 9 * 9));
    const bar = el("div", "hist-bar");
    bar.style.height = (k * 100) + "%";
    bar.title = `${x} words`;
    hist.appendChild(bar);
  }

  // top words tag clouds
  const tw = $("#topwords");
  tw.innerHTML = "";
  LABELS.forEach(l => {
    const m = LABEL_META[l];
    const box = el("div", "word-box");
    box.innerHTML = `<div class="word-box-title" style="color:${m.color}">${m.icon} ${l}</div>` +
      TOP_WORDS[l].map(([w, weight]) => `<span class="word-tag" style="--c:${m.color};font-size:${0.75 + weight * 0.09}rem">${w}</span>`).join("");
    tw.appendChild(box);
  });

  // fact cards
  const facts = [
    ["33.51%", "share of the training set is joy — the majority class"],
    ["3.58%", "surprise is the minority class, a 9.37 : 1 imbalance"],
    ["19.17", "mean words per text · median 17 words"],
    ["99.99%", "of texts fit inside a 64-word cut-off"],
    ["11,404", "distinct vocabulary items · 144,000 training tokens"],
    ["7.24%", "of texts carry cues from two or more class lists"],
    ["31", "duplicate texts inside the training split"],
    ["11", "copies shared between train and test splits"],
  ];
  const fwrap = $("#eda-facts");
  fwrap.innerHTML = "";
  facts.forEach(([v, d]) => {
    const c = el("div", "fact-card");
    c.innerHTML = `<div class="fact-v">${v}</div><div class="fact-d">${d}</div>`;
    fwrap.appendChild(c);
  });
}

/* ============================ MODEL LAB ============================ */

function renderModels() {
  const wrap = $("#model-table");
  wrap.innerHTML = "";
  MODELS.forEach(m => {
    const best = m.id === "C";
    const row = el("div", "table-row model-row" + (best ? " best" : ""));
    row.innerHTML = `<span class="cell-text">${m.name}${best ? ' <em class="best-tag">BEST</em>' : ""}</span>
      <span><span class="kind kind-${m.kind}">${m.section}</span></span>
      <span class="muted">${m.features} · ${m.classifier}</span>
      <span>${m.param}</span>
      <span class="conf">${pct(m.acc)}</span><span class="conf">${m.f1.toFixed(3)}</span>`;
    wrap.appendChild(row);
  });

  // per-class F1 grouped bars (baselines)
  const host = $("#f1-chart");
  host.innerHTML = "";
  const modelKeys = ["bow_lr", "tfidf_lr", "bow_nb"];
  const colors = { bow_lr: "#4C72B0", tfidf_lr: "#22d3ee", bow_nb: "#C44E52" };
  LABELS.forEach(l => {
    const col = el("div", "f1-col");
    const bars = modelKeys.map(k => {
      const f1 = PER_CLASS[k][l][2];
      return `<div class="f1-bar" title="${MODELS.find(m=>m.id===k).name}: F1 ${f1}" style="height:${f1 * 100}%;background:${colors[k]}"></div>`;
    }).join("");
    col.innerHTML = `<div class="f1-bars">${bars}</div><div class="dist-col-label">${l}</div>`;
    host.appendChild(col);
  });
  const legend = $("#f1-legend");
  legend.innerHTML = modelKeys.map(k => `<span class="leg"><i style="background:${colors[k]}"></i>${MODELS.find(m=>m.id===k).name}</span>`).join("");

  // controlled experiment callout
  const bk = MODELS.find(m => m.id === "B_keep"), bd = MODELS.find(m => m.id === "B_drop");
  $("#controlled").innerHTML = `
    <div class="ctrl-grid">
      <div class="ctrl-card"><div class="ctrl-h">Stop-words kept</div><div class="ctrl-v">${pct(bk.acc)} acc · ${bk.f1.toFixed(3)} F1</div></div>
      <div class="ctrl-arrow">⟶</div>
      <div class="ctrl-card"><div class="ctrl-h">Stop-words removed</div><div class="ctrl-v">${pct(bd.acc)} acc · ${bd.f1.toFixed(3)} F1</div></div>
    </div>
    <p class="ctrl-note">Only the stop-word handling changes; every other setting is held constant. Removing stop-words improves macro-F1 by ${((bd.f1 - bk.f1) * 100).toFixed(2)} points on the test split.</p>`;
}

/* ============================ ERRORS ============================ */

function renderErrors() {
  // confusion heatmap
  const host = $("#confusion");
  host.innerHTML = "";
  const max = Math.max(...CONFUSION.matrix.flat());
  const head = `<div class="conf-grid conf-head"><span></span>${CONFUSION.labels.map(l => `<span>${LABEL_META[l].icon}</span>`).join("")}</div>`;
  host.innerHTML = head;
  CONFUSION.matrix.forEach((row, i) => {
    const rowEl = el("div", "conf-grid");
    rowEl.innerHTML = `<span class="conf-rowlabel" style="color:${LABEL_META[CONFUSION.labels[i]].color}">${LABEL_META[CONFUSION.labels[i]].icon}</span>` +
      row.map(v => {
        const a = v / max;
        return `<div class="conf-cell" style="background:rgba(76,114,176,${0.08 + a * 0.85});color:${a > 0.55 ? "#04121a" : "#cfe3ee"}" title="true ${CONFUSION.labels[i]} → pred ${CONFUSION.labels[row.indexOf(v)]}: ${v}">${v}</div>`;
      }).join("");
    host.appendChild(rowEl);
  });

  // error cards
  const wrap = $("#error-cards");
  wrap.innerHTML = "";
  ERRORS.forEach((e, i) => {
    const card = el("div", "error-card");
    card.innerHTML = `
      <div class="error-head"><span class="error-idx">#${i + 1}</span><span class="error-type">${e.type}</span></div>
      <div class="error-text">"${escapeHtml(e.text)}"</div>
      <div class="error-flow">${emotionChip(e.true)} <span class="arrow">→</span> ${emotionChip(e.predicted)}</div>
      <div class="error-note">${e.note}</div>`;
    wrap.appendChild(card);
  });

  const tw = $("#error-types");
  tw.innerHTML = "";
  ERROR_TYPES.forEach(t => {
    const c = el("div", "etype-card");
    c.innerHTML = `<div class="etype-name">${t.name}</div><div class="etype-desc">${t.desc}</div><div class="etype-ref">examples: ${t.examples.map(n => "#" + n).join(", ")}</div>`;
    tw.appendChild(c);
  });
}

/* ============================ ABOUT ============================ */

function renderAbout() {
  const steps = [
    ["1 · Lower-casing", "All text is converted to lower case so tokens match regardless of capitalisation."],
    ["2 · Cleaning", "URLs, emoji, punctuation and digits are removed with regular expressions."],
    ["3 · Tokenisation", "Remaining letter sequences are split into word tokens (contractions are normalised)."],
    ["4 · Stop-word removal", "The NLTK English stop-word list plus contraction artifacts are dropped."],
    ["5 · Lemmatisation", "WordNet lemmatisation reduces words to their base form (verb then noun)."],
  ];
  const sw = $("#pipeline-steps");
  sw.innerHTML = "";
  steps.forEach(([t, d]) => {
    const c = el("div", "pipe-step");
    c.innerHTML = `<div class="pipe-t">${t}</div><div class="pipe-d">${d}</div>`;
    sw.appendChild(c);
  });

  const cfgs = [
    ["A", "TF-IDF word pairs (1-gram + 2-gram) + Logistic Regression, C = 1", "Short phrases such as feel lonely become their own features."],
    ["B", "Controlled stop-word experiment: kept vs removed, single words, C = 1", "A single pipeline step changes between the two variants."],
    ["C", "TF-IDF word pairs + LR, C selected over {1, 10, 100} on validation", "The focused regularisation experiment; best test result in the project."],
    ["D", "DistilBERT fine-tuned transformer, six classes", "Pre-trained sentence model (GPU run; omitted where torch/transformers are unavailable)."],
  ];
  const cw = $("#cfg-list");
  cw.innerHTML = "";
  cfgs.forEach(([k, m, d]) => {
    const c = el("div", "cfg-row");
    c.innerHTML = `<span class="cfg-k">${k}</span><div><div class="cfg-m">${m}</div><div class="cfg-d">${d}</div></div>`;
    cw.appendChild(c);
  });
}

/* ============================ MOOD CANVAS · GENERATIVE ART ============================ */
function hashSeed(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function heartPath(ctx, x, y, s) {
  ctx.beginPath();
  ctx.moveTo(x, y + s * 0.3);
  ctx.bezierCurveTo(x - s, y - s * 0.4, x - s * 0.5, y - s * 0.9, x, y - s * 0.3);
  ctx.bezierCurveTo(x + s * 0.5, y - s * 0.9, x + s, y - s * 0.4, x, y + s * 0.3);
  ctx.closePath();
}
let artResult = null;

function paintMood(canvas, text, res) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const top = res.ranked[0];
  const label = res.hasSignal ? top.label : "neutral";
  const cfg = label === "neutral"
    ? { motif: "dust", bg: ["#0c1116", "#26313a"], accent: "#9fb3bd", secondary: "#5b6675", drift: 1 }
    : MOOD_ART[label];
  const rng = mulberry32(hashSeed(text + label));

  // background gradient
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, cfg.bg[0]); bg.addColorStop(1, cfg.bg[1]);
  ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);

  // soft top-left glow from secondary emotion colour
  const glow = ctx.createRadialGradient(W * 0.18, H * 0.12, 20, W * 0.18, H * 0.12, W * 0.7);
  glow.addColorStop(0, cfg.secondary + "55"); glow.addColorStop(1, "transparent");
  ctx.fillStyle = glow; ctx.fillRect(0, 0, W, H);

  // faint technical grid
  ctx.strokeStyle = "rgba(255,255,255,0.05)"; ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
  for (let y = 0; y < H; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

  const accent = cfg.accent, drift = cfg.drift;
  const pick = n => rng() * n;

  switch (cfg.motif) {
    case "rain": {
      ctx.lineWidth = 1.4;
      for (let i = 0; i < 80; i++) {
        const x = pick(W), y = pick(H), len = 16 + pick(26);
        ctx.strokeStyle = accent + (0.25 + rng() * 0.4).toFixed(2);
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x - 3, y + len); ctx.stroke();
      }
      break;
    }
    case "sun": {
      const sx = W * 0.72, sy = H * 0.3;
      const rg = ctx.createRadialGradient(sx, sy, 10, sx, sy, 160);
      rg.addColorStop(0, accent); rg.addColorStop(1, "transparent");
      ctx.fillStyle = rg; ctx.beginPath(); ctx.arc(sx, sy, 160, 0, Math.PI * 2); ctx.fill();
      for (let i = 0; i < 14; i++) {
        const a = (i / 14) * Math.PI * 2;
        ctx.strokeStyle = accent + "66"; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(sx + Math.cos(a) * 70, sy + Math.sin(a) * 70);
        ctx.lineTo(sx + Math.cos(a) * 110, sy + Math.sin(a) * 110); ctx.stroke();
      }
      for (let i = 0; i < 24; i++) {
        ctx.fillStyle = accent + "88";
        ctx.beginPath(); ctx.arc(pick(W), pick(H), 2 + pick(3), 0, Math.PI * 2); ctx.fill();
      }
      break;
    }
    case "hearts": {
      for (let i = 0; i < 16; i++) {
        const x = pick(W), y = pick(H), s = 10 + pick(18);
        ctx.fillStyle = accent + (0.35 + rng() * 0.5).toFixed(2);
        heartPath(ctx, x, y, s); ctx.fill();
      }
      break;
    }
    case "embers": {
      for (let i = 0; i < 60; i++) {
        const x = pick(W), y = H - pick(H * 0.9), r = 1.5 + pick(3);
        ctx.fillStyle = rng() > 0.5 ? accent : cfg.secondary;
        ctx.globalAlpha = 0.3 + rng() * 0.6;
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
      }
      ctx.globalAlpha = 1;
      break;
    }
    case "rings": {
      for (let i = 0; i < 7; i++) {
        const rr = 30 + i * 42 + pick(20);
        ctx.strokeStyle = accent + (0.35 - i * 0.04).toFixed(2); ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(W / 2, H / 2, rr, 0, Math.PI * 2); ctx.stroke();
      }
      for (let i = 0; i < 18; i++) {
        ctx.fillStyle = accent + "77";
        ctx.beginPath(); ctx.arc(pick(W), pick(H), 1.5 + pick(2.5), 0, Math.PI * 2); ctx.fill();
      }
      break;
    }
    case "stars": {
      for (let i = 0; i < 34; i++) {
        const x = pick(W), y = pick(H), s = 3 + pick(6);
        ctx.strokeStyle = accent + (0.5 + rng() * 0.5).toFixed(2); ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(x - s, y); ctx.lineTo(x + s, y);
        ctx.moveTo(x, y - s); ctx.lineTo(x, y + s); ctx.stroke();
      }
      break;
    }
    default: {
      for (let i = 0; i < 50; i++) {
        ctx.fillStyle = accent + "55";
        ctx.beginPath(); ctx.arc(pick(W), pick(H), 1 + pick(2.5), 0, Math.PI * 2); ctx.fill();
      }
    }
  }

  // runner-up emotion gives a faint secondary particle stream
  if (res.ranked[1] && res.ranked[1].label !== label) {
    const m2 = LABEL_META[res.ranked[1].label];
    ctx.fillStyle = (m2 ? m2.color : "#888") + "55";
    for (let i = 0; i < 14; i++) {
      ctx.beginPath(); ctx.arc(pick(W), pick(H), 2 + pick(3), 0, Math.PI * 2); ctx.fill();
    }
  }

  // vignette
  const vg = ctx.createRadialGradient(W / 2, H / 2, H * 0.3, W / 2, H / 2, H * 0.85);
  vg.addColorStop(0, "transparent"); vg.addColorStop(1, "rgba(0,0,0,0.45)");
  ctx.fillStyle = vg; ctx.fillRect(0, 0, W, H);

  return { label, prob: top.prob, ranked: res.ranked };
}
function generateArt() {
  const input = $("#art-input"), warn = $("#art-warn");
  const text = input.value.trim();
  if (!text) { warn.textContent = "Please write a sentence before generating a scene."; return; }
  if (text.replace(/[^a-zA-Z]/g, "").length < 2) { warn.textContent = "Input is too short or contains no readable English words."; return; }
  warn.textContent = "";
  const res = scoreText(text, "C");
  const top = res.ranked[0];
  const painted = paintPoster($("#mood-canvas"), text, res);
  artResult = { text, ...painted };
  Sound.setMood(painted.label);
  const second = res.ranked[1];
  $("#art-meta").innerHTML = emotionChip(painted.label) +
    ` <span class="muted">${pct(top.prob)} confidence · ${second.label} close behind</span>`;
  $("#art-caption").textContent = `“${text}” — ${painted.label}`;
}
function seedDefaultArt() {
  if (artResult) return;
  const def = "I feel so lonely and empty after everyone left.";
  $("#art-input").value = def;
  generateArt();
}
function downloadArt() {
  if (!artResult) { $("#art-warn").textContent = "Generate a scene before saving."; return; }
  const c = $("#mood-canvas");
  const a = document.createElement("a");
  a.href = c.toDataURL("image/png");
  a.download = "mood-canvas.png";
  a.click();
}

/* ============================ SOUND · SCARE · FX ============================ */
/* ----------------------------- generative music engine ----------------------------- */
const NOTE = n => 440 * Math.pow(2, (n - 69) / 12);

const MOOD_PROFILES = {
  sadness:  { bpm: 72,  wave: "triangle", padWave: "sine",     energy: 0.35, pad: 0.16, arp: 0.07,
              prog: [ { b:45, tones:[57,60,64] }, { b:41, tones:[53,57,60] }, { b:48, tones:[60,64,67] }, { b:43, tones:[55,59,62] } ] },
  joy:      { bpm:108,  wave: "triangle", padWave: "triangle", energy: 0.80, pad: 0.14, arp: 0.09,
              prog: [ { b:36, tones:[60,64,67] }, { b:43, tones:[55,59,62] }, { b:45, tones:[57,60,64] }, { b:41, tones:[53,57,60] } ] },
  love:     { bpm: 90,  wave: "sine",    padWave: "sine",     energy: 0.50, pad: 0.16, arp: 0.07,
              prog: [ { b:41, tones:[53,57,60] }, { b:36, tones:[60,64,67] }, { b:38, tones:[50,53,57] }, { b:34, tones:[58,62,65] } ] },
  anger:    { bpm:100,  wave: "sawtooth",padWave: "sawtooth",  energy: 0.95, pad: 0.12, arp: 0.08,
              prog: [ { b:40, tones:[52,55,59] }, { b:40, tones:[52,55,59] }, { b:36, tones:[48,52,55] }, { b:38, tones:[50,54,57] } ] },
  fear:     { bpm: 82,  wave: "sine",    padWave: "sine",     energy: 0.40, pad: 0.15, arp: 0.05,
              prog: [ { b:47, tones:[59,62,66] }, { b:43, tones:[55,59,62] }, { b:47, tones:[59,62,66] }, { b:45, tones:[57,61,64] } ] },
  surprise: { bpm:122,  wave: "triangle", padWave: "triangle", energy: 0.85, pad: 0.13, arp: 0.09,
              prog: [ { b:43, tones:[55,59,62] }, { b:38, tones:[50,54,57] }, { b:40, tones:[52,55,59] }, { b:36, tones:[48,52,55] } ] },
  neutral:  { bpm: 88,  wave: "triangle", padWave: "sine",     energy: 0.45, pad: 0.15, arp: 0.06,
              prog: [ { b:38, tones:[50,53,57] }, { b:34, tones:[46,50,53] }, { b:41, tones:[53,57,60] }, { b:36, tones:[48,52,55] } ] },
};

const Sound = {
  ctx: null, master: null, musicBus: null, arpBus: null, delay: null, noiseBuf: null,
  mood: "neutral", timer: null, step: 0, nextTime: 0,
  muted: (() => { try { return localStorage.getItem("ne_mute") === "1"; } catch (e) { return false; } })(),

  prof() { return MOOD_PROFILES[this.mood] || MOOD_PROFILES.neutral; },

  ensure() {
    if (this.ctx || typeof window === "undefined") return;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    try {
      this.ctx = new AC();
      this.master = this.ctx.createGain();
      this.master.gain.value = this.muted ? 0 : 0.4;
      this.master.connect(this.ctx.destination);

      this.musicBus = this.ctx.createGain();
      this.musicBus.gain.value = 0.9;
      this.musicBus.connect(this.master);

      // dotted-echo space for melodic voices
      this.delay = this.ctx.createDelay(1);
      this.delay.delayTime.value = 0.28;
      const fb = this.ctx.createGain(); fb.gain.value = 0.25;
      const damp = this.ctx.createBiquadFilter(); damp.type = "lowpass"; damp.frequency.value = 1800;
      this.delay.connect(damp); damp.connect(fb); fb.connect(this.delay);
      const wet = this.ctx.createGain(); wet.gain.value = 0.22;
      this.delay.connect(wet); wet.connect(this.musicBus);

      this.arpBus = this.ctx.createGain();
      this.arpBus.gain.value = 1;
      this.arpBus.connect(this.musicBus);
      this.arpBus.connect(this.delay);

      const len = Math.floor(this.ctx.sampleRate * 0.5);
      this.noiseBuf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const d = this.noiseBuf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    } catch (e) {}
  },
  resume() { this.ensure(); if (this.ctx && this.ctx.state === "suspended") this.ctx.resume(); },
  toggle() {
    this.muted = !this.muted;
    try { localStorage.setItem("ne_mute", this.muted ? "1" : "0"); } catch (e) {}
    this.ensure();
    if (this.master) this.master.gain.setTargetAtTime(this.muted ? 0 : 0.4, this.ctx.currentTime, 0.1);
    return this.muted;
  },

  startMusic() {
    if (!this.ctx || this.timer) return;
    this.step = 0;
    this.nextTime = this.ctx.currentTime + 0.1;
    this.timer = setInterval(() => this._schedule(), 90);
  },
  stopMusic() { if (this.timer) { clearInterval(this.timer); this.timer = null; } },

  _schedule() {
    if (!this.ctx) return;
    const p = this.prof();
    const stepDur = (60 / p.bpm) / 4;
    if (this.nextTime < this.ctx.currentTime - 0.3) this.nextTime = this.ctx.currentTime + 0.05;
    while (this.nextTime < this.ctx.currentTime + 0.25) {
      this._step(this.step, this.nextTime, stepDur, p);
      this.nextTime += stepDur;
      this.step = (this.step + 1) % 64;
    }
  },

  _step(step, t, stepDur, p) {
    const bar = Math.floor(step / 16);
    const chord = p.prog[bar];
    const s16 = step % 16;
    if (s16 === 0) this._pad(chord, t, stepDur * 16, p);
    if (s16 === 0 || s16 === 8) this._bass(chord.b, t, stepDur * 7, p);
    else if (p.energy > 0.7 && s16 === 14) this._bass(chord.b, t, stepDur * 3, p);
    const arpEvery = p.energy > 0.6 ? 2 : 4;
    if (step % arpEvery === 0) {
      const seq = [0, 1, 2, 1];
      const n = chord.tones[seq[Math.floor(step / arpEvery) % 4]] + 12;
      this._pluck(n, t, p.arp, p.wave);
    }
    if (bar % 2 === 1 && (s16 === 0 || s16 === 8)) {
      this._pluck(chord.tones[1] + 12, t, p.arp * 0.9, "sine");
    }
    if (s16 === 0 || s16 === 8) this._kick(t);
    if (p.energy > 0.6 && (s16 === 4 || s16 === 12)) this._snare(t);
    if (s16 === 2 || s16 === 6 || s16 === 10 || s16 === 14) this._hat(t, p.energy > 0.7);
  },

  _pad(chord, t, dur, p) {
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(p.pad, t + dur * 0.3);
    g.gain.setValueAtTime(p.pad, t + dur * 0.7);
    g.gain.linearRampToValueAtTime(0.0001, t + dur + 0.1);
    const lp = this.ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 1100;
    g.connect(lp); lp.connect(this.musicBus);
    chord.tones.forEach(m => {
      [-5, 5].forEach(det => {
        const o = this.ctx.createOscillator();
        o.type = p.padWave; o.frequency.value = NOTE(m); o.detune.value = det;
        const og = this.ctx.createGain(); og.gain.value = 1 / chord.tones.length;
        o.connect(og); og.connect(g);
        o.start(t); o.stop(t + dur + 0.15);
      });
    });
  },
  _bass(midi, t, dur) {
    const o = this.ctx.createOscillator(); o.type = "sine"; o.frequency.value = NOTE(midi - 12);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(0.22, t + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g); g.connect(this.musicBus);
    o.start(t); o.stop(t + dur + 0.05);
  },
  _pluck(midi, t, vol, wave) {
    const o = this.ctx.createOscillator(); o.type = wave || "triangle"; o.frequency.value = NOTE(midi);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(vol, t + 0.012);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.3);
    o.connect(g); g.connect(this.arpBus);
    o.start(t); o.stop(t + 0.32);
  },
  _kick(t) {
    const o = this.ctx.createOscillator(); const g = this.ctx.createGain();
    o.type = "sine";
    o.frequency.setValueAtTime(130, t);
    o.frequency.exponentialRampToValueAtTime(48, t + 0.12);
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(0.24, t + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.14);
    o.connect(g); g.connect(this.musicBus);
    o.start(t); o.stop(t + 0.16);
  },
  _snare(t) {
    const src = this.ctx.createBufferSource(); src.buffer = this.noiseBuf;
    const bp = this.ctx.createBiquadFilter(); bp.type = "bandpass"; bp.frequency.value = 1800;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(0.1, t + 0.005);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.11);
    src.connect(bp); bp.connect(g); g.connect(this.musicBus);
    src.start(t); src.stop(t + 0.12);
  },
  _hat(t, open) {
    const src = this.ctx.createBufferSource(); src.buffer = this.noiseBuf;
    const hp = this.ctx.createBiquadFilter(); hp.type = "highpass"; hp.frequency.value = 6500;
    const g = this.ctx.createGain();
    const dur = open ? 0.09 : 0.04;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(0.05, t + 0.004);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.connect(hp); hp.connect(g); g.connect(this.musicBus);
    src.start(t); src.stop(t + dur + 0.02);
  },

  chime() { [523.25, 659.25, 783.99].forEach((f, i) => this._tone(f, 0.35, "sine", 0.14, i * 0.07)); },
  _tone(freq, dur, type, vol, when) {
    if (!this.ctx || this.muted) return;
    const t = this.ctx.currentTime + (when || 0);
    const o = this.ctx.createOscillator(), g = this.ctx.createGain();
    o.type = type || "sine"; o.frequency.value = freq;
    g.gain.setValueAtTime(0.0001, t); g.gain.linearRampToValueAtTime(vol || 0.18, t + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g); g.connect(this.master); o.start(t); o.stop(t + dur + 0.05);
  },
  scare() {
    if (!this.ctx || this.muted) return;
    const t = this.ctx.currentTime;
    const o = this.ctx.createOscillator(), g = this.ctx.createGain();
    o.type = "sawtooth";
    o.frequency.setValueAtTime(220, t);
    o.frequency.exponentialRampToValueAtTime(70, t + 0.9);
    g.gain.setValueAtTime(0.0001, t); g.gain.linearRampToValueAtTime(0.22, t + 0.03);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 1.0);
    o.connect(g); g.connect(this.master); o.start(t); o.stop(t + 1.05);
    this._tone(110, 0.9, "square", 0.08, 0.05);
  },

  setMood(label) {
    this.ensure(); if (!this.ctx) return;
    this.mood = label && MOOD_PROFILES[label] ? label : "neutral";
    this.startMusic();
  },
  stopAmbient() { this.stopMusic(); },
};
let scareTimer = null;
function showScare() {
  Sound.scare();
  const ov = $("#scare-overlay");
  ov.classList.add("show");
  document.body.classList.add("shake-hard");
  clearTimeout(scareTimer);
  scareTimer = setTimeout(() => { ov.classList.remove("show"); document.body.classList.remove("shake-hard"); }, 1150);
}
function burst(x, y, color) {
  for (let i = 0; i < 14; i++) {
    const p = el("span", "burst-p");
    p.style.background = color;
    p.style.left = x + "px"; p.style.top = y + "px";
    const a = Math.random() * Math.PI * 2, d = 40 + Math.random() * 60;
    p.style.setProperty("--dx", Math.cos(a) * d + "px");
    p.style.setProperty("--dy", Math.sin(a) * d + "px");
    document.body.appendChild(p);
    setTimeout(() => p.remove(), 900);
  }
}

/* ============================ POSTER RENDERER ============================ */
function rrPath(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
function wrapLines(ctx, text, maxW) {
  const words = String(text).split(/\s+/); const lines = []; let cur = "";
  for (const w of words) {
    const t = cur ? cur + " " + w : w;
    if (ctx.measureText(t).width > maxW && cur) { lines.push(cur); cur = w; } else cur = t;
  }
  if (cur) lines.push(cur);
  return lines;
}
function paintPoster(canvas, text, res) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const top = res.ranked[0];
  const label = res.hasSignal ? top.label : "neutral";
  const cfg = label === "neutral"
    ? { motif: "dust", bg: ["#0c1116", "#26313a"], accent: "#9fb3bd", secondary: "#5b6675" }
    : MOOD_ART[label];
  const rng = mulberry32(hashSeed(text + label));
  const accent = cfg.accent, secondary = cfg.secondary;
  const pick = n => rng() * n;
  const regionH = 360;

  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, cfg.bg[0]); bg.addColorStop(1, cfg.bg[1]);
  ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);

  const glow = ctx.createRadialGradient(W * 0.72, H * 0.3, 20, W * 0.72, H * 0.3, W * 0.65);
  glow.addColorStop(0, accent + "44"); glow.addColorStop(1, "transparent");
  ctx.fillStyle = glow; ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(255,255,255,0.045)"; ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 36) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
  for (let y = 0; y < H; y += 36) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

  switch (cfg.motif) {
    case "rain":
      ctx.lineWidth = 1.4;
      for (let i = 0; i < 70; i++) {
        const x = pick(W), y = pick(regionH), len = 16 + pick(26);
        ctx.strokeStyle = accent + (0.25 + rng() * 0.4).toFixed(2);
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x - 3, y + len); ctx.stroke();
      }
      break;
    case "sun":
      for (let i = 0; i < 22; i++) { ctx.fillStyle = accent + "88"; ctx.beginPath(); ctx.arc(pick(W), pick(regionH), 2 + pick(3), 0, Math.PI * 2); ctx.fill(); }
      break;
    case "hearts":
      for (let i = 0; i < 14; i++) { const x = pick(W), y = pick(regionH), s = 10 + pick(16); ctx.fillStyle = accent + (0.35 + rng() * 0.5).toFixed(2); heartPath(ctx, x, y, s); ctx.fill(); }
      break;
    case "embers":
      for (let i = 0; i < 50; i++) { const x = pick(W), y = regionH - pick(regionH * 0.9), r = 1.5 + pick(3); ctx.fillStyle = rng() > 0.5 ? accent : secondary; ctx.globalAlpha = 0.3 + rng() * 0.6; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); }
      ctx.globalAlpha = 1; break;
    case "rings":
      for (let i = 0; i < 16; i++) { ctx.fillStyle = accent + "77"; ctx.beginPath(); ctx.arc(pick(W), pick(regionH), 1.5 + pick(2.5), 0, Math.PI * 2); ctx.fill(); }
      break;
    case "stars":
      for (let i = 0; i < 28; i++) { const x = pick(W), y = pick(regionH), s = 3 + pick(6); ctx.strokeStyle = accent + (0.5 + rng() * 0.5).toFixed(2); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(x - s, y); ctx.lineTo(x + s, y); ctx.moveTo(x, y - s); ctx.lineTo(x, y + s); ctx.stroke(); }
      break;
    default:
      for (let i = 0; i < 40; i++) { ctx.fillStyle = accent + "55"; ctx.beginPath(); ctx.arc(pick(W), pick(regionH), 1 + pick(2.5), 0, Math.PI * 2); ctx.fill(); }
  }

  // central orb + orbit
  const ox = W * 0.72, oy = H * 0.30, orad = 62;
  const orb = ctx.createRadialGradient(ox, oy, 6, ox, oy, orad);
  orb.addColorStop(0, accent); orb.addColorStop(1, accent + "00");
  ctx.fillStyle = orb; ctx.beginPath(); ctx.arc(ox, oy, orad, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = accent + "88"; ctx.setLineDash([6, 8]); ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(ox, oy, orad + 22, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
  for (let i = 0; i < 5; i++) { const a = rng() * Math.PI * 2; ctx.fillStyle = accent; ctx.beginPath(); ctx.arc(ox + Math.cos(a) * (orad + 22), oy + Math.sin(a) * (orad + 22), 3, 0, Math.PI * 2); ctx.fill(); }

  if (res.ranked[1] && res.ranked[1].label !== label) {
    const m2 = LABEL_META[res.ranked[1].label];
    ctx.fillStyle = (m2 ? m2.color : "#888") + "55";
    for (let i = 0; i < 12; i++) { ctx.beginPath(); ctx.arc(pick(W), pick(regionH), 2 + pick(3), 0, Math.PI * 2); ctx.fill(); }
  }

  // frame + corner ticks
  ctx.strokeStyle = accent + "55"; ctx.lineWidth = 1.5; rrPath(ctx, 18, 18, W - 36, H - 36, 18); ctx.stroke();
  ctx.strokeStyle = accent; ctx.lineWidth = 3;
  [[30, 30, 1, 1], [W - 30, 30, -1, 1], [30, H - 30, 1, -1], [W - 30, H - 30, -1, -1]].forEach(([x, y, sx, sy]) => {
    ctx.beginPath(); ctx.moveTo(x, y + 14 * sy); ctx.lineTo(x, y); ctx.lineTo(x + 14 * sx, y); ctx.stroke();
  });

  // header
  ctx.fillStyle = "rgba(220,234,241,0.6)"; ctx.font = "12px monospace"; ctx.textBaseline = "alphabetic";
  ctx.fillText("NEUROEMOTION · MOOD POSTER", 38, 46);

  const meta = label === "neutral" ? { icon: "◌", tag: "UNCLASSIFIED", color: "#9fb3bd" } : LABEL_META[label];
  ctx.fillStyle = meta.color; ctx.font = "800 44px Inter, system-ui, sans-serif";
  ctx.fillText(meta.icon + "  " + label.toUpperCase(), 38, 150);
  ctx.fillStyle = "rgba(220,234,241,0.55)"; ctx.font = "13px monospace";
  ctx.fillText(meta.tag + " · CHANNEL LOCKED", 40, 178);

  // sentence panel
  const px = 36, py = 388, pw = W - 72, ph = 116;
  ctx.fillStyle = "rgba(4,10,14,0.55)"; rrPath(ctx, px, py, pw, ph, 14); ctx.fill();
  ctx.strokeStyle = "rgba(120,180,200,0.18)"; ctx.lineWidth = 1; rrPath(ctx, px, py, pw, ph, 14); ctx.stroke();
  ctx.fillStyle = "rgba(236,244,248,0.95)"; ctx.font = "18px Inter, system-ui, sans-serif";
  const lines = wrapLines(ctx, text, pw - 44).slice(0, 4);
  let ly = py + 34;
  lines.forEach(ln => { ctx.fillText(ln, px + 22, ly); ly += 27; });

  // bottom meta
  ctx.fillStyle = "rgba(220,234,241,0.55)"; ctx.font = "12px monospace";
  ctx.fillText("CONFIDENCE " + pct(top.prob), 38, H - 30);
  const seed = hashSeed(text + label).toString(16).toUpperCase().slice(0, 6);
  ctx.textAlign = "right"; ctx.fillText("SEED #" + seed, W - 38, H - 30); ctx.textAlign = "left";

  const vg = ctx.createRadialGradient(W / 2, H / 2, H * 0.3, W / 2, H / 2, H * 0.85);
  vg.addColorStop(0, "transparent"); vg.addColorStop(1, "rgba(0,0,0,0.42)");
  ctx.fillStyle = vg; ctx.fillRect(0, 0, W, H);

  return { label, prob: top.prob, ranked: res.ranked };
}

/* ============================ GAME · EMOTION BLITZ ============================ */
const ROUND_TIME = 15;
const GAME = { deck: [], idx: 0, score: 0, combo: 0, bestCombo: 0, correct: 0, total: 0, timeLeft: ROUND_TIME, timer: null, locked: false, best: 0 };
GAME.best = +(localStorage.getItem("ne_best_score") || 0);

function shuffle(arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
function gameIntro() {
  Sound.setMood("neutral");
  const root = $("#game-root");
  root.innerHTML = `
    <div class="panel game-intro">
      <div class="intro-icon">◉</div>
      <h2>How sharp is your emotion radar?</h2>
      <p>Ten rounds. Fifteen seconds per sentence. Pick the correct emotion to keep your combo alive; a miss or a timeout resets the multiplier. Points scale with your combo, up to ×5.</p>
      <div class="hud-pill best">Personal best · <span id="intro-best">${GAME.best}</span></div>
      <button class="btn primary" id="btn-start">▶ Start mission</button>
    </div>`;
  $("#btn-start").onclick = startGame;
}
function startGame() {
  Sound.setMood("fear");
  GAME.deck = shuffle(QUIZ_POOL).slice(0, 10);
  GAME.idx = 0; GAME.score = 0; GAME.combo = 0; GAME.bestCombo = 0; GAME.correct = 0; GAME.total = 0;
  showPlay();
  nextQuestion();
}
function showPlay() {
  $("#game-root").innerHTML = `
    <div class="panel game-panel">
      <div class="game-hud">
        <div class="hud-pill">ROUND <span id="g-round">0/10</span></div>
        <div class="hud-pill">SCORE <span id="g-score">0</span></div>
        <div class="hud-pill combo" id="g-combo">COMBO ×1</div>
        <div class="hud-pill best">BEST <span id="g-best">${GAME.best}</span></div>
      </div>
      <div class="game-timer"><div id="g-timer-bar"></div></div>
      <div class="game-question" id="g-q"></div>
      <div class="game-options" id="g-opts"></div>
      <div class="game-feedback" id="g-fb"></div>
    </div>`;
}
function nextQuestion() {
  if (GAME.idx >= GAME.deck.length) { endGame(); return; }
  GAME.locked = false;
  const q = GAME.deck[GAME.idx];
  $("#g-round").textContent = `${GAME.idx + 1}/${GAME.deck.length}`;
  $("#g-q").textContent = `“${q.text}”`;
  $("#g-fb").textContent = "";
  $("#g-fb").className = "game-feedback";
  const opts = $("#g-opts");
  opts.innerHTML = "";
  LABELS.forEach(label => {
    const m = LABEL_META[label];
    const b = el("button", "game-opt");
    b.style.setProperty("--c", m.color);
    b.innerHTML = `<span class="opt-icon">${m.icon}</span><span>${label}</span>`;
    b.onclick = () => answer(label, b);
    opts.appendChild(b);
  });
  GAME.timeLeft = ROUND_TIME;
  clearInterval(GAME.timer);
  GAME.timer = setInterval(() => {
    GAME.timeLeft -= 0.1;
    const k = Math.max(0, GAME.timeLeft / ROUND_TIME);
    $("#g-timer-bar").style.width = (k * 100) + "%";
    $("#g-timer-bar").style.background = k > 0.5 ? "var(--green)" : k > 0.25 ? "#ffd27a" : "#ff6b6b";
    if (GAME.timeLeft <= 0) { clearInterval(GAME.timer); answer(null, null); }
  }, 100);
}
function answer(choice, btn) {
  if (GAME.locked) return;
  GAME.locked = true;
  clearInterval(GAME.timer);
  const q = GAME.deck[GAME.idx];
  const ok = choice === q.label;
  GAME.total++;
  const opts = qsa("#g-opts .game-opt");
  opts.forEach(b => {
    const label = b.querySelector("span:last-child").textContent;
    if (label === q.label) b.classList.add("correct");
    else if (b === btn) b.classList.add("wrong");
    b.disabled = true;
  });
  if (ok) {
    GAME.combo++;
    GAME.bestCombo = Math.max(GAME.bestCombo, GAME.combo);
    GAME.correct++;
    const mult = Math.min(GAME.combo, 5);
    const pts = 100 * mult;
    GAME.score += pts;
    Sound.chime();
    if (btn) { const r = btn.getBoundingClientRect(); burst(r.left + r.width / 2, r.top + r.height / 2, LABEL_META[q.label].color); }
    $("#g-fb").textContent = `✓ Correct · +${pts} (combo ×${mult})`;
    $("#g-fb").classList.add("good");
  } else {
    GAME.combo = 0;
    showScare();
    $("#g-fb").textContent = choice === null ? `⏱ Time up · the answer was ${q.label}` : `✕ Not quite · the answer was ${q.label}`;
    $("#g-fb").classList.add("bad");
  }
  $("#g-score").textContent = GAME.score;
  $("#g-combo").textContent = `COMBO ×${Math.min(GAME.combo, 5)}`;
  GAME.idx++;
  setTimeout(nextQuestion, 950);
}
function endGame() {
  clearInterval(GAME.timer);
  const acc = GAME.total ? Math.round((GAME.correct / GAME.total) * 100) : 0;
  if (GAME.score > GAME.best) { GAME.best = GAME.score; localStorage.setItem("ne_best_score", GAME.best); }
  const verdict = acc >= 80 ? "Elite classifier." : acc >= 60 ? "Solid radar." : "Keep training.";
  $("#game-root").innerHTML = `
    <div class="panel game-end">
      <div class="end-tag">MISSION COMPLETE</div>
      <div class="end-score">${GAME.score}</div>
      <div class="end-verdict">${verdict}</div>
      <div class="end-stats">
        <div class="end-stat"><div class="end-v">${GAME.correct}/${GAME.total}</div><div class="end-d">correct</div></div>
        <div class="end-stat"><div class="end-v">${acc}%</div><div class="end-d">accuracy</div></div>
        <div class="end-stat"><div class="end-v">×${GAME.bestCombo}</div><div class="end-d">best combo</div></div>
        <div class="end-stat"><div class="end-v">${GAME.best}</div><div class="end-d">personal best</div></div>
      </div>
      <button class="btn primary" id="btn-retry">↻ Play again</button>
    </div>`;
  $("#btn-retry").onclick = startGame;
}

/* ----------------------------- EMOTION CITY · open-world ----------------------------- */
const CITY = {
  pos: { x: 90, y: 600 }, keys: {}, solved: {}, points: 0, clues: [],
  unlocked: { 2: false, 3: false }, active: null, model: null,
  raf: null, canvas: null, ctx: null, nearest: null, panelOpen: false,
};
const CITY_W = 1200, CITY_H = 720;

function citySave() {
  try { localStorage.setItem("ne_city", JSON.stringify({ pos: CITY.pos, solved: CITY.solved, points: CITY.points, clues: CITY.clues, unlocked: CITY.unlocked })); } catch (e) {}
}
function cityLoad() {
  let s = null; try { s = JSON.parse(localStorage.getItem("ne_city")); } catch (e) {}
  if (s) {
    CITY.pos = s.pos || CITY.pos; CITY.solved = s.solved || {};
    CITY.points = s.points || 0; CITY.clues = s.clues || [];
    CITY.unlocked = s.unlocked || { 2: false, 3: false };
  }
}
function cityNpcOpen(n) {
  return n.district === 1 || (n.district === 2 && CITY.points >= 250) || (n.district === 3 && CITY.points >= 600);
}
function cityMaxX() {
  if (CITY.points < 250) return 390;
  if (CITY.points < 600) return 790;
  return CITY_W - 30;
}
function cityDistrictOf(x) { return x < 400 ? 1 : x < 800 ? 2 : 3; }

function cityInit() {
  cityLoad();
  Sound.setMood("neutral");
  const root = $("#city-root");
  root.innerHTML = `
    <div class="city-hud">
      <div class="hud-pill">DECODE <span id="city-points">0</span></div>
      <div class="hud-pill">CASES <span id="city-solved">0/12</span></div>
      <div class="hud-pill" id="city-zone">OLD MARKET</div>
      <button class="btn" id="city-dossier">▤ Dossier</button>
      <button class="btn ghost" id="city-reset">↻ Reset</button>
    </div>
    <div class="city-stage">
      <canvas id="city-canvas" width="${CITY_W}" height="${CITY_H}"></canvas>
      <div class="city-prompt" id="city-prompt"></div>
      <div class="city-toast" id="city-toast"></div>
    </div>
    <div class="city-panel" id="city-panel"></div>
    <div class="city-modal" id="city-modal"></div>`;
  CITY.canvas = $("#city-canvas");
  CITY.ctx = CITY.canvas.getContext("2d");
  CITY.panelOpen = false; CITY.active = null; CITY.model = null; CITY.nearest = null;

  window.addEventListener("keydown", cityKeyDown);
  window.addEventListener("keyup", cityKeyUp);
  CITY.canvas.addEventListener("click", cityClick);
  $("#city-dossier").onclick = renderDossier;
  $("#city-reset").onclick = resetCity;

  citySyncHud();
  if (CITY.raf) cancelAnimationFrame(CITY.raf);
  CITY.raf = requestAnimationFrame(cityFrame);
}

function cityFrame() {
  if (currentPage === "city") { cityMove(); cityDraw(); }
  CITY.raf = requestAnimationFrame(cityFrame);
}

function cityMove() {
  if (CITY.panelOpen) return;
  const k = CITY.keys; let dx = 0, dy = 0;
  if (k["arrowleft"] || k["a"]) dx -= 1;
  if (k["arrowright"] || k["d"]) dx += 1;
  if (k["arrowup"] || k["w"]) dy -= 1;
  if (k["arrowdown"] || k["s"]) dy += 1;
  if (dx || dy) {
    const m = Math.hypot(dx, dy); dx /= m; dy /= m;
    CITY.pos.x = Math.max(30, Math.min(cityMaxX(), CITY.pos.x + dx * 3.2));
    CITY.pos.y = Math.max(70, Math.min(CITY_H - 30, CITY.pos.y + dy * 3.2));
  }
  CITY.nearest = null; let best = 72;
  CITY_NPCS.forEach(n => {
    if (!cityNpcOpen(n)) return;
    const d = Math.hypot(n.x - CITY.pos.x, n.y - CITY.pos.y);
    if (d < best) { best = d; CITY.nearest = n; }
  });
  const pr = $("#city-prompt");
  if (pr) {
    if (CITY.nearest) { pr.style.opacity = 1; pr.textContent = "E · Engage " + CITY.nearest.name; }
    else pr.style.opacity = 0;
  }
  const zone = $("#city-zone");
  if (zone) zone.textContent = CITY_DISTRICTS[cityDistrictOf(CITY.pos.x) - 1].name.toUpperCase();
}

function cityKeyDown(e) {
  if (currentPage !== "city") return;
  const k = e.key.toLowerCase(); CITY.keys[k] = true;
  if (k === "e" && CITY.nearest && !CITY.panelOpen) openNPC(CITY.nearest);
  if (k === "escape") { closePanel(); closeModal(); }
}
function cityKeyUp(e) { CITY.keys[e.key.toLowerCase()] = false; }

function cityClick(e) {
  if (currentPage !== "city" || CITY.panelOpen) return;
  const r = CITY.canvas.getBoundingClientRect();
  const x = (e.clientX - r.left) * (CITY_W / r.width);
  const y = (e.clientY - r.top) * (CITY_H / r.height);
  let hit = null, best = 42;
  CITY_NPCS.forEach(n => {
    if (!cityNpcOpen(n)) return;
    const d = Math.hypot(n.x - x, n.y - y);
    if (d < best) { best = d; hit = n; }
  });
  if (hit) openNPC(hit);
}

/* ------- drawing ------- */
function cityDraw() {
  const ctx = CITY.ctx;
  ctx.clearRect(0, 0, CITY_W, CITY_H);
  const zones = ["#071018", "#0a0d1c", "#120b16"];
  CITY_DISTRICTS.forEach((d, i) => {
    ctx.fillStyle = zones[i];
    ctx.fillRect(i * 400, 0, 400, CITY_H);
    ctx.strokeStyle = "rgba(120,180,200,0.10)";
    ctx.strokeRect(i * 400 + 1, 1, 398, CITY_H - 2);
    ctx.fillStyle = "rgba(120,180,200,0.35)";
    ctx.font = "600 15px monospace";
    ctx.fillText(d.tag, i * 400 + 18, 34);
  });
  // streets
  ctx.strokeStyle = "rgba(120,180,200,0.08)";
  for (let y = 120; y < CITY_H; y += 120) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(CITY_W, y); ctx.stroke(); }
  // decorative buildings
  const blocks = [
    [60, 90, 90, 70], [220, 150, 110, 60], [80, 300, 100, 80], [230, 430, 90, 70],
    [460, 90, 100, 70], [620, 150, 110, 60], [470, 300, 90, 80], [630, 430, 100, 70],
    [860, 90, 100, 70], [1020, 150, 110, 60], [870, 300, 90, 80], [1030, 430, 100, 70],
  ];
  ctx.fillStyle = "rgba(22,32,44,0.85)";
  blocks.forEach(b => { ctx.fillRect(b[0], b[1], b[2], b[3]); ctx.strokeStyle = "rgba(120,180,200,0.12)"; ctx.strokeRect(b[0], b[1], b[2], b[3]); });

  // locked gates
  [[400, CITY.points >= 250, 250], [800, CITY.points >= 600, 600]].forEach(([gx, open, need]) => {
    if (!open) {
      ctx.fillStyle = "rgba(196,78,82,0.18)";
      ctx.fillRect(gx - 6, 0, 12, CITY_H);
      ctx.fillStyle = "#ff8b8b"; ctx.font = "700 13px monospace";
      ctx.fillText("🔒 " + need + " PTS", gx - 58, 360);
    }
  });

  // NPCs
  CITY_NPCS.forEach(n => {
    const open = cityNpcOpen(n);
    const solved = CITY.solved[n.id];
    const meta = LABEL_META[n.label];
    const col = solved ? meta.color : open ? "#5f7d8a" : "#33424c";
    if (n.clue) {
      ctx.setLineDash([6, 5]); ctx.strokeStyle = col; ctx.beginPath(); ctx.arc(n.x, n.y, 26, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.beginPath(); ctx.arc(n.x, n.y, 18, 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.globalAlpha = open ? 1 : 0.35; ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#04070b"; ctx.font = "700 15px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(meta.icon, n.x, n.y + 5);
    ctx.textAlign = "left";
    ctx.fillStyle = open ? "rgba(220,235,240,0.85)" : "rgba(120,140,150,0.4)";
    ctx.font = "12px monospace";
    ctx.fillText(n.name, n.x - 26, n.y + 38);
  });

  // player
  const p = CITY.pos;
  const grd = ctx.createRadialGradient(p.x, p.y, 4, p.x, p.y, 34);
  grd.addColorStop(0, "rgba(0,255,156,0.55)"); grd.addColorStop(1, "rgba(0,255,156,0)");
  ctx.fillStyle = grd; ctx.beginPath(); ctx.arc(p.x, p.y, 34, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(p.x, p.y, 13, 0, Math.PI * 2);
  ctx.fillStyle = "var(--green)"; ctx.fillStyle = "#00ff9c"; ctx.fill();
  ctx.strokeStyle = "#b6ffe6"; ctx.lineWidth = 2; ctx.stroke();
}

/* ------- panel / interaction ------- */
function openNPC(n) {
  CITY.active = n; CITY.model = null; CITY.panelOpen = true;
  Sound.setMood("neutral");
  const p = $("#city-panel");
  const solved = CITY.solved[n.id];
  p.innerHTML = `
    <div class="city-panel-card">
      <button class="city-x" id="city-close">✕</button>
      <div class="cp-eyebrow">${CITY_DISTRICTS[n.district - 1].tag} · ${escapeHtml(n.role)}</div>
      <h3>${escapeHtml(n.name)}</h3>
      <p class="cp-intro muted">${escapeHtml(n.intro)}</p>
      <div class="cp-line">“${escapeHtml(n.line)}”</div>
      <div id="cp-model"></div>
      <div class="cp-actions"><button class="btn primary" id="cp-run">⌖ Run classifier</button></div>
      <div class="cp-opts" id="cp-opts"></div>
      <div class="cp-feedback" id="cp-fb"></div>
      <div class="cp-clue" id="cp-clue"></div>
    </div>`;
  $("#city-close").onclick = closePanel;
  $("#cp-run").onclick = () => runModel(n);
  if (solved) renderSolved(n, solved);
}

function closePanel() {
  CITY.panelOpen = false; CITY.active = null;
  const p = $("#city-panel"); if (p) p.innerHTML = "";
}

function runModel(n) {
  const res = scoreText(n.line, "C");
  CITY.model = res;
  $("#cp-model").innerHTML = `<div class="cp-sub">Classifier readout · configuration C</div>` + res.ranked.map(r => {
    const m = LABEL_META[r.label];
    return `<div class="city-bar"><span class="cb-label">${m.icon} ${r.label}</span><div class="cb-track"><div class="cb-fill" style="width:${(r.prob * 100).toFixed(1)}%;background:${m.color}"></div></div><span class="cb-val">${(r.prob * 100).toFixed(0)}%</span></div>`;
  }).join("");
  const opts = $("#cp-opts"); opts.innerHTML = "";
  LABELS.forEach(label => {
    const m = LABEL_META[label];
    const b = el("button", "game-opt"); b.style.setProperty("--c", m.color);
    b.innerHTML = `<span class="opt-icon">${m.icon}</span><span>${label}</span>`;
    b.onclick = () => submitCall(n, label, b);
    opts.appendChild(b);
  });
}

function submitCall(n, label, btn) {
  if (CITY.solved[n.id]) return;
  const res = CITY.model; const top = res.ranked[0].label;
  const ok = label === n.label;
  let pts = 0, note = "";
  if (ok) {
    const modelAgree = top === n.label;
    pts = modelAgree ? 100 : 150;
    note = modelAgree ? "Model agreed with your call." : `Analyst override — the model leaned ${top}, your read held.`;
    CITY.points += pts;
    CITY.solved[n.id] = { label: n.label, model: top, correct: true, pts, call: label };
    if (n.clue && !CITY.clues.includes(n.id)) CITY.clues.push(n.id);
    Sound.chime();
    const r = btn.getBoundingClientRect(); burst(r.left + r.width / 2, r.top + r.height / 2, LABEL_META[n.label].color);
  } else {
    note = `Not quite — the signal was ${n.label}.`;
    Sound.scare();
  }
  citySave(); citySyncHud(); unlockCheck();
  const fb = $("#cp-fb");
  fb.className = "cp-feedback " + (ok ? "good" : "bad");
  fb.innerHTML = ok ? `✓ Decoded · +${pts} pts <span class="muted">${note}</span>` : `✕ ${note}`;
  qsa("#cp-opts .game-opt").forEach(b => {
    const l = b.querySelector("span:last-child").textContent;
    if (l === n.label) b.classList.add("correct");
    else if (b === btn) b.classList.add("wrong");
    b.disabled = true;
  });
  if (n.clue && ok) $("#cp-clue").innerHTML = `<div class="ds-clue">${escapeHtml(n.clue)}</div>`;
  if (ok) checkEnding();
}

function renderSolved(n, s) {
  const meta = LABEL_META[s.label];
  runModel(n);
  const fb = $("#cp-fb");
  fb.className = "cp-feedback good";
  fb.innerHTML = `✓ Already decoded · ${meta.tag} · ${s.pts} pts`;
  qsa("#cp-opts .game-opt").forEach(b => {
    const l = b.querySelector("span:last-child").textContent;
    b.classList.toggle("correct", l === s.label); b.disabled = true;
  });
  if (n.clue) $("#cp-clue").innerHTML = `<div class="ds-clue">${escapeHtml(n.clue)}</div>`;
}

function unlockCheck() {
  const d2 = CITY.points >= 250, d3 = CITY.points >= 600;
  if (d2 && !CITY.unlocked[2]) { CITY.unlocked[2] = true; cityToast("Neon Row unlocked · 250 decode points"); }
  if (d3 && !CITY.unlocked[3]) { CITY.unlocked[3] = true; cityToast("The Hollow unlocked · 600 decode points"); }
  citySave();
}

function cityToast(msg) {
  const t = $("#city-toast"); if (!t) return;
  t.textContent = msg; t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2600);
}

function citySyncHud() {
  const s = Object.keys(CITY.solved).length;
  const pts = $("#city-points"); if (pts) pts.textContent = CITY.points;
  const sc = $("#city-solved"); if (sc) sc.textContent = `${s}/12`;
}

function checkEnding() {
  if (Object.keys(CITY.solved).length === CITY_NPCS.length) {
    setTimeout(() => { renderDossier(); cityToast("The Decoded Truth recovered."); }, 600);
  }
}

function endingHtml() {
  return `<div class="ds-ending">
    <h4>◈ The Decoded Truth</h4>
    <p>Twelve signals, six channels, one buried thread. Beneath the masked faces of Emotion City every resident carried a real feeling — joy in the stalls, grief on the bench, love in the folded notes, anger in the kitchen, dread in the dark, surprise in the silence. The model did not invent these emotions; it recovered what the words already held. You didn't just classify sentences — you decoded the city.</p>
  </div>`;
}

function renderDossier() {
  const m = $("#city-modal");
  const solvedCount = Object.keys(CITY.solved).length;
  const rows = CITY_NPCS.map(n => {
    const s = CITY.solved[n.id]; const meta = LABEL_META[n.label];
    return `<div class="ds-row ${s ? "" : "locked"}">
      <span class="ds-ic" style="color:${meta.color}">${meta.icon}</span>
      <div class="ds-body"><div class="ds-name">${escapeHtml(n.name)} <span class="muted">· ${escapeHtml(n.role)}</span></div>
      <div class="ds-line muted">${escapeHtml(n.line)}</div></div>
      <div class="ds-tag">${s ? meta.tag : "UNDECODED"}</div>
    </div>`;
  }).join("");
  m.innerHTML = `<div class="city-modal-card">
    <button class="city-x" id="ds-close">✕</button>
    <h3>Field Dossier</h3>
    <div class="ds-meta"><span class="hud-pill">${solvedCount}/12 decoded · ${CITY.points} pts</span><span class="hud-pill">Echoes ${CITY.clues.length}/3</span></div>
    <div class="ds-rows">${rows}</div>
    ${solvedCount === CITY_NPCS.length ? endingHtml() : ""}
  </div>`;
  m.classList.add("open");
  $("#ds-close").onclick = closeModal;
}
function closeModal() { const m = $("#city-modal"); if (m) { m.classList.remove("open"); m.innerHTML = ""; } }

function resetCity() {
  try { localStorage.removeItem("ne_city"); } catch (e) {}
  CITY.pos = { x: 90, y: 600 }; CITY.solved = {}; CITY.points = 0; CITY.clues = [];
  CITY.unlocked = { 2: false, 3: false };
  closePanel(); closeModal(); cityInit();
}

/* ----------------------------- hooks & init ----------------------------- */

const PAGE_HOOKS = {
  dashboard: () => { renderDashboard(); observeReveals(); },
  analyze: () => {},
  batch: () => {},
  explore: () => { renderExplore(); observeReveals(); },
  models: () => { renderModels(); observeReveals(); },
  errors: () => { renderErrors(); observeReveals(); },
  art: seedDefaultArt,
  city: cityInit,
  game: gameIntro,
  about: () => { renderAbout(); observeReveals(); },
};

function init() {
  bootLoader();
  populateModelSelect();

  const navWrap = $("#nav");
  NAV.forEach(n => {
    const item = el("div", "nav-item" + (n.id === "dashboard" ? " active" : ""));
    item.dataset.page = n.id;
    item.innerHTML = `<span class="nav-icon">${n.icon}</span><span class="nav-label">${n.label}</span>`;
    item.onclick = () => navigate(n.id);
    navWrap.appendChild(item);
  });

  $("#btn-analyze").onclick = runAnalyze;
  $("#analyze-input").addEventListener("keydown", e => { if (e.key === "Enter") runAnalyze(); });
  const sampleWrap = $("#sample-chips");
  SAMPLE_TEXTS.forEach(s => {
    const c = el("button", "sample-chip", escapeHtml(s));
    c.onclick = () => { $("#analyze-input").value = s; runAnalyze(); };
    sampleWrap.appendChild(c);
  });

  $("#btn-batch").onclick = runBatch;
  $("#batch-filter").onchange = e => renderBatchTable(e.target.value);
  $("#btn-download").onclick = downloadBatch;
  $("#btn-art").onclick = generateArt;
  $("#btn-art-download").onclick = downloadArt;
  $("#menu-btn").onclick = () => $("#app").classList.toggle("menu-open");
  // background sound toggle + first-gesture audio unlock
  const bgmBtn = $("#bgm-toggle");
  const syncBgm = () => { bgmBtn.textContent = Sound.muted ? "🔇 Sound off" : "🔊 Sound on"; };
  syncBgm();
  bgmBtn.onclick = () => { Sound.resume(); Sound.toggle(); syncBgm(); };
  document.addEventListener("pointerdown", () => Sound.resume());
  // cursor-follow glow
  const glow = el("div", "cursor-glow"); document.body.appendChild(glow);
  document.addEventListener("mousemove", e => { glow.style.setProperty("--mx", e.clientX + "px"); glow.style.setProperty("--my", e.clientY + "px"); });

  // populate batch model select
  const bsel = $("#batch-model");
  MODELS.forEach(m => { const o = document.createElement("option"); o.value = m.id; o.textContent = m.name; bsel.appendChild(o); });
}

document.addEventListener("DOMContentLoaded", init);
