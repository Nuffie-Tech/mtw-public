"""
embed_compare.py — Compare embedding models side by side.

Usage:
    python embed_compare.py                                # interactive mode
    python embed_compare.py --sentences "Hello" "World"    # one-shot
    python embed_compare.py --models nomic-ai/nomic-embed-text-v1.5 BAAI/bge-small-en-v1.5

Generates `embedding_report.html` in the current directory and opens it.

Requires:
    pip install sentence-transformers numpy
"""
import argparse
import json
import sys
import webbrowser
from pathlib import Path

import numpy as np


# ---------- defaults ----------
# A balanced set spanning different sizes, tokenizers and architectures.
# Add/remove freely; any sentence-transformers-compatible model works.
DEFAULT_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",     # 22M params, 384-dim, classic baseline
    "BAAI/bge-small-en-v1.5",                     # 33M, 384-dim, strong small model
    "nomic-ai/nomic-embed-text-v1.5",             # 137M, 768-dim, long context
]

DEFAULT_SENTENCES = [
    "The cat sat on the mat",
    "A kitten rested on the rug",
    "Machine learning models need lots of data",
    "I had pasta for dinner last night",
    "Antidisestablishmentarianism is a long word",
]


# ---------- core encoding ----------
def encode_with_model(model_name, sentences):
    """Load a model and return tokens, embeddings, and metadata for each sentence."""
    # Imported lazily so the script still runs --help without sentence-transformers installed
    from sentence_transformers import SentenceTransformer

    print(f"  Loading {model_name}...", flush=True)
    model = SentenceTransformer(model_name, trust_remote_code=True)
    tokenizer = model.tokenizer

    # Some models (nomic, e5, bge) want a task prefix on inputs to perform best.
    # We use a sensible default — encoding documents.
    prefix = ""
    name_lower = model_name.lower()
    if "nomic" in name_lower:
        prefix = "search_document: "
    elif name_lower.startswith("intfloat/e5") or "/e5-" in name_lower:
        prefix = "passage: "
    elif "bge" in name_lower and "instruct" not in name_lower:
        prefix = ""  # bge-v1.5 doesn't need a prefix for documents

    prefixed = [prefix + s for s in sentences]

    # Tokenize each sentence individually so we can show the token list
    per_sentence_tokens = []
    for s in prefixed:
        ids = tokenizer(s, add_special_tokens=True)["input_ids"]
        toks = tokenizer.convert_ids_to_tokens(ids)
        per_sentence_tokens.append({"tokens": toks, "ids": ids})

    # Encode all sentences
    embs = model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)

    # Get model metadata
    try:
        hidden_dim = int(model.get_sentence_embedding_dimension())
    except Exception:
        hidden_dim = int(embs.shape[1])

    try:
        max_seq = int(model.max_seq_length)
    except Exception:
        max_seq = None

    try:
        vocab_size = int(tokenizer.vocab_size)
    except Exception:
        vocab_size = None

    # Cosine similarity matrix (embeddings are already normalised)
    sim = embs @ embs.T

    return {
        "model_name": model_name,
        "prefix": prefix,
        "hidden_dim": hidden_dim,
        "max_seq_length": max_seq,
        "vocab_size": vocab_size,
        "tokenizer_class": type(tokenizer).__name__,
        "per_sentence": per_sentence_tokens,
        "embeddings_preview": [list(map(float, e[:32])) for e in embs],
        "similarity_matrix": [[round(float(v), 4) for v in row] for row in sim],
        "embedding_norm": float(np.linalg.norm(embs[0])),
    }


# ---------- HTML report ----------
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Embedding Model Comparison</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;0,9..144,800;1,9..144,400&family=JetBrains+Mono:wght@400;500;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root {
  --paper:#f4ede0; --paper-dark:#e8dcc4; --ink:#1a1612; --ink-soft:#4a4036;
  --ink-faint:#8a7e6f; --accent:#b8431f; --accent-soft:#d4634a; --rule:#c9bda6;
  --cool:#2d4a5c; --good:#5a7a3a; --warn:#c08a30;
  --grid:rgba(26,22,18,0.06);
  --m1:#b8431f; --m2:#2d4a5c; --m3:#7a6034; --m4:#5a4a8a; --m5:#3a6a5c; --m6:#8a3a5a;
}
* { box-sizing:border-box; margin:0; padding:0; }
html, body {
  background:var(--paper); color:var(--ink);
  font-family:'Inter', sans-serif; line-height:1.55;
  background-image:
    repeating-linear-gradient(0deg, var(--grid) 0 1px, transparent 1px 80px),
    repeating-linear-gradient(90deg, var(--grid) 0 1px, transparent 1px 80px);
}
.container { max-width:1280px; margin:0 auto; padding:60px 48px 120px; }

.masthead {
  border-top:3px double var(--ink); border-bottom:1px solid var(--ink);
  padding:18px 0; margin-bottom:48px;
  display:flex; justify-content:space-between; align-items:baseline;
  font-family:'JetBrains Mono', monospace; font-size:11px;
  letter-spacing:0.15em; text-transform:uppercase; color:var(--ink-soft);
}
.masthead .vol { font-weight:700; color:var(--ink); }

.title-block { margin-bottom:48px; max-width:920px; }
.eyebrow {
  font-family:'JetBrains Mono', monospace; font-size:12px;
  letter-spacing:0.25em; text-transform:uppercase; color:var(--accent);
  margin-bottom:24px; display:flex; align-items:center; gap:14px;
}
.eyebrow::before { content:""; height:1px; background:var(--accent); flex:0 0 32px; }
.eyebrow::after  { content:""; height:1px; background:var(--accent); flex:1; }

h1 {
  font-family:'Fraunces', serif; font-weight:600;
  font-size:clamp(40px, 6vw, 72px); line-height:0.95;
  letter-spacing:-0.025em;
  font-variation-settings:"opsz" 144, "SOFT" 50;
}
h1 em { font-style:italic; font-weight:400; color:var(--accent); }
.subtitle {
  font-family:'Fraunces', serif; font-style:italic;
  font-size:20px; color:var(--ink-soft); margin-top:20px;
  font-variation-settings:"opsz" 36;
}

.run-meta {
  display:grid; grid-template-columns:repeat(auto-fit, minmax(160px, 1fr));
  gap:0; border:1px solid var(--rule);
  margin-bottom:48px;
}
.meta-cell {
  padding:18px 20px; border-right:1px solid var(--rule);
}
.meta-cell:last-child { border-right:none; }
.meta-cell .ml {
  font-family:'JetBrains Mono', monospace; font-size:10px;
  letter-spacing:0.2em; text-transform:uppercase; color:var(--ink-faint);
  margin-bottom:6px;
}
.meta-cell .mv {
  font-family:'Fraunces', serif; font-size:24px; font-weight:600;
  font-variation-settings:"opsz" 36;
}

/* sections */
section { margin-bottom:80px; }
.section-header {
  display:grid; grid-template-columns:1fr auto;
  gap:24px; align-items:end;
  margin-bottom:28px; padding-bottom:16px;
  border-bottom:1px solid var(--rule);
}
.section-header h2 {
  font-family:'Fraunces', serif; font-size:34px; font-weight:600;
  letter-spacing:-0.015em;
  font-variation-settings:"opsz" 60;
}
.section-header h2 em { color:var(--accent); font-style:italic; font-weight:400; }
.section-meta {
  font-family:'JetBrains Mono', monospace; font-size:11px;
  letter-spacing:0.15em; text-transform:uppercase; color:var(--ink-faint);
}
.section-intro {
  font-family:'Fraunces', serif; font-size:17px; color:var(--ink-soft);
  max-width:760px; margin-bottom:24px;
  font-variation-settings:"opsz" 24;
}

/* model overview cards */
.model-cards {
  display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr));
  gap:0; border-top:1px solid var(--ink); border-left:1px solid var(--ink);
}
.model-card {
  border-right:1px solid var(--ink); border-bottom:1px solid var(--ink);
  padding:24px; background:#faf6ec;
}
.model-card .mc-color {
  width:36px; height:6px; margin-bottom:14px;
}
.model-card .mc-name {
  font-family:'JetBrains Mono', monospace; font-size:13px; font-weight:500;
  word-break:break-word; margin-bottom:14px; color:var(--ink);
}
.model-card .mc-stats {
  display:grid; grid-template-columns:1fr 1fr; gap:8px 16px;
  font-family:'JetBrains Mono', monospace; font-size:11px;
}
.model-card .mc-stats .lbl { color:var(--ink-faint); letter-spacing:0.1em; text-transform:uppercase; font-size:9px; }
.model-card .mc-stats .val { color:var(--ink); font-weight:500; }
.model-card .mc-prefix {
  margin-top:14px; padding:8px 10px;
  background:var(--paper); border-left:2px solid var(--accent);
  font-family:'JetBrains Mono', monospace; font-size:11px;
  color:var(--ink-soft);
}
.model-card .mc-prefix .pl { color:var(--ink-faint); font-size:9px; letter-spacing:0.15em; text-transform:uppercase; }

/* tokenization comparison */
.tok-block {
  background:#faf6ec; border:1px solid var(--rule); padding:24px;
  margin-bottom:18px;
}
.tok-block .tb-sentence {
  font-family:'Fraunces', serif; font-style:italic; font-size:22px;
  color:var(--ink); padding-bottom:16px; margin-bottom:16px;
  border-bottom:1px dashed var(--rule);
  font-variation-settings:"opsz" 36;
}
.tok-row {
  display:grid; grid-template-columns:240px 1fr;
  gap:20px; padding:14px 0;
  border-bottom:1px dashed var(--rule);
  align-items:start;
}
.tok-row:last-child { border-bottom:none; }
.tok-row .tr-meta {
  font-family:'JetBrains Mono', monospace; font-size:11px;
}
.tok-row .tr-meta .tr-mname {
  font-weight:700; color:var(--ink); margin-bottom:4px;
  word-break:break-word;
}
.tok-row .tr-meta .tr-count {
  color:var(--ink-faint);
}
.tok-row .tr-meta .tr-color {
  width:24px; height:4px; margin-bottom:8px;
}
.tok-list {
  display:flex; flex-wrap:wrap; gap:6px;
}
.tok {
  font-family:'JetBrains Mono', monospace;
  font-size:12px; padding:5px 9px;
  background:var(--paper); border:1px solid var(--ink-faint);
  white-space:nowrap;
}
.tok.special { background:var(--ink); color:var(--paper); border-color:var(--ink); }
.tok.subword { border-color:var(--accent); color:var(--accent); }
.tok.subword::before { content:""; }

.tok-legend {
  font-family:'JetBrains Mono', monospace; font-size:10px;
  color:var(--ink-faint);
  margin-bottom:16px; display:flex; gap:18px; flex-wrap:wrap;
}
.tok-legend span { display:inline-flex; align-items:center; gap:6px; }
.tok-legend .sw {
  width:10px; height:10px; display:inline-block; border:1px solid;
}

/* embedding preview */
.emb-block { background:#faf6ec; border:1px solid var(--rule); padding:24px; margin-bottom:18px; }
.emb-block .eb-sentence {
  font-family:'Fraunces', serif; font-style:italic; font-size:18px;
  color:var(--ink-soft); margin-bottom:16px;
  font-variation-settings:"opsz" 24;
}
.emb-row {
  display:grid; grid-template-columns:240px 1fr;
  gap:20px; align-items:center; padding:8px 0;
}
.emb-row .er-label {
  font-family:'JetBrains Mono', monospace; font-size:11px;
  word-break:break-word;
}
.emb-row .er-cells {
  display:grid; grid-template-columns:repeat(32, 1fr);
  gap:1px; height:24px;
}
.emb-row .er-cells > div {
  transition:transform 0.15s;
}
.emb-row .er-cells > div:hover {
  transform:scaleY(1.4); z-index:5; box-shadow:0 0 0 1px var(--ink);
}

/* similarity */
.sim-grid {
  display:grid; grid-template-columns:repeat(auto-fit, minmax(420px, 1fr));
  gap:24px;
}
.sim-card {
  background:#faf6ec; border:1px solid var(--rule); padding:24px;
}
.sim-card h3 {
  font-family:'JetBrains Mono', monospace; font-size:12px;
  letter-spacing:0.15em; text-transform:uppercase;
  margin-bottom:4px;
  word-break:break-word;
}
.sim-card .sh-color { width:40px; height:5px; margin-bottom:10px; }
.sim-table { width:100%; border-collapse:separate; border-spacing:2px; margin-top:12px; }
.sim-table th, .sim-table td {
  font-family:'JetBrains Mono', monospace; font-size:10px;
  padding:8px 4px; text-align:center;
}
.sim-table th {
  font-weight:500; color:var(--ink-soft); background:var(--paper);
  vertical-align:bottom; max-width:80px; line-height:1.2;
}
.sim-table td { font-weight:600; color:var(--ink); border-radius:2px; }

/* divergence panel */
.diverge-panel {
  background:var(--paper-dark); padding:28px;
  border-left:4px solid var(--accent);
}
.diverge-panel h3 {
  font-family:'Fraunces', serif; font-size:24px;
  margin-bottom:14px;
  font-variation-settings:"opsz" 36;
}
.diverge-panel p {
  font-family:'Fraunces', serif; font-size:16px;
  line-height:1.6; color:var(--ink-soft); margin-bottom:10px;
  font-variation-settings:"opsz" 24;
}
.diverge-list {
  margin-top:16px; display:grid; gap:10px;
  font-family:'JetBrains Mono', monospace; font-size:12px;
}
.diverge-list .dl-item {
  background:var(--paper); padding:10px 14px; border-left:2px solid var(--accent);
}
.diverge-list .dl-pair {
  color:var(--ink-soft); font-size:11px;
}
.diverge-list .dl-delta {
  color:var(--accent); font-weight:700;
}

footer {
  margin-top:80px; padding-top:24px; border-top:1px solid var(--rule);
  font-family:'JetBrains Mono', monospace; font-size:11px;
  color:var(--ink-faint); letter-spacing:0.1em; text-transform:uppercase;
  text-align:center;
}

@media (max-width: 880px) {
  .container { padding:32px 20px 80px; }
  .tok-row, .emb-row { grid-template-columns:1fr; gap:8px; }
  .run-meta { grid-template-columns:1fr 1fr; }
}
</style>
</head>
<body>

<div class="container">

  <div class="masthead">
    <div><span class="vol">Vol. II</span> &nbsp;·&nbsp; A Field Guide to Vectors</div>
    <div>side-by-side · real models · live data</div>
  </div>

  <div class="title-block">
    <div class="eyebrow"><span>Comparison report</span></div>
    <h1>How <em>different models</em> see the same words.</h1>
    <p class="subtitle">Run your sentences through several embedding models and watch them disagree — on tokenization, on dimension, and on what counts as similar.</p>
  </div>

  <div class="run-meta" id="run-meta"></div>

  <!-- Models overview -->
  <section>
    <div class="section-header">
      <h2>The <em>models</em> in this run.</h2>
      <div class="section-meta">overview · architecture &amp; tokenizer</div>
    </div>
    <p class="section-intro">Every model brings its own tokenizer, vocabulary size, embedding dimension and context length. These choices alone affect cost, storage, and what a "token" even means.</p>
    <div class="model-cards" id="model-cards"></div>
  </section>

  <!-- Tokenization -->
  <section>
    <div class="section-header">
      <h2>How each model <em>splits your text</em>.</h2>
      <div class="section-meta">tokenization · subword behaviour</div>
    </div>
    <p class="section-intro">Same sentence, different slicing. Models trained on different corpora or with different vocabulary sizes will fragment rare and long words in different ways. Subword tokens are highlighted in red — these are word pieces, not whole words.</p>
    <div class="tok-legend">
      <span><span class="sw" style="background:var(--ink);"></span> special token</span>
      <span><span class="sw" style="background:var(--paper); border-color:var(--ink-faint);"></span> whole word</span>
      <span><span class="sw" style="background:var(--paper); border-color:var(--accent);"></span> subword piece</span>
    </div>
    <div id="tok-blocks"></div>
  </section>

  <!-- Embeddings preview -->
  <section>
    <div class="section-header">
      <h2>The vectors <em>themselves</em>.</h2>
      <div class="section-meta">first 32 of N dims · sentence embedding</div>
    </div>
    <p class="section-intro">Each row below is a fingerprint of one sentence under one model. Different models live in different vector spaces — you can't compare a vector from model A to one from model B directly. But you can compare patterns and shape.</p>
    <div id="emb-blocks"></div>
  </section>

  <!-- Similarity matrices -->
  <section>
    <div class="section-header">
      <h2>Who agrees on <em>what's similar</em>?</h2>
      <div class="section-meta">cosine similarity · pairwise</div>
    </div>
    <p class="section-intro">Each card shows one model's view of how related your sentences are. Strong models put genuinely related ideas closer together (high values off the diagonal); weaker or less domain-appropriate ones blur the distinctions.</p>
    <div class="sim-grid" id="sim-grid"></div>
  </section>

  <!-- Divergence -->
  <section>
    <div class="section-header">
      <h2>Where they <em>disagree most</em>.</h2>
      <div class="section-meta">cross-model divergence</div>
    </div>
    <p class="section-intro">For each pair of sentences, we can compute the spread of similarity scores across all models. Larger spreads mean the models genuinely disagree about the relationship — those are the pairs worth investigating on your own data.</p>
    <div class="diverge-panel" id="diverge-panel"></div>
  </section>

  <footer>Generated by embed_compare.py · open source · MIT</footer>

</div>

<script>
const REPORT_DATA = __DATA__;

const MODEL_COLORS = ["var(--m1)","var(--m2)","var(--m3)","var(--m4)","var(--m5)","var(--m6)"];

// ---------- run meta ----------
function renderMeta() {
  const wrap = document.getElementById("run-meta");
  const cells = [
    ["Models", REPORT_DATA.models.length],
    ["Sentences", REPORT_DATA.sentences.length],
    ["Generated", REPORT_DATA.generated_at],
    ["Total tokens", REPORT_DATA.models.reduce((s, m) => s + m.per_sentence.reduce((a, p) => a + p.tokens.length, 0), 0)],
  ];
  wrap.innerHTML = cells.map(([l, v]) => `
    <div class="meta-cell">
      <div class="ml">${l}</div>
      <div class="mv">${v}</div>
    </div>`).join("");
}

// ---------- model cards ----------
function renderModelCards() {
  const wrap = document.getElementById("model-cards");
  wrap.innerHTML = REPORT_DATA.models.map((m, i) => `
    <div class="model-card">
      <div class="mc-color" style="background:${MODEL_COLORS[i % MODEL_COLORS.length]};"></div>
      <div class="mc-name">${m.model_name}</div>
      <div class="mc-stats">
        <div><div class="lbl">Dim</div><div class="val">${m.hidden_dim}</div></div>
        <div><div class="lbl">Max len</div><div class="val">${m.max_seq_length ?? "—"}</div></div>
        <div><div class="lbl">Vocab</div><div class="val">${m.vocab_size?.toLocaleString() ?? "—"}</div></div>
        <div><div class="lbl">Tokenizer</div><div class="val" style="font-size:10px;">${m.tokenizer_class}</div></div>
      </div>
      ${m.prefix ? `<div class="mc-prefix"><div class="pl">input prefix</div>"${m.prefix.trim()}"</div>` : ""}
    </div>
  `).join("");
}

// ---------- tokenization ----------
function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", "\"":"&quot;", "'":"&#39;" }[c]));
}
function classifyToken(t) {
  if (t.startsWith("[") && t.endsWith("]")) return "special";
  if (t.startsWith("<") && t.endsWith(">")) return "special";
  if (t.startsWith("##")) return "subword";        // BERT/WordPiece continuation
  if (t.startsWith("▁")) return "whole";           // SentencePiece word-start
  if (t.startsWith("Ġ")) return "whole";           // GPT-2/RoBERTa space prefix
  return "whole";
}
function renderTokens() {
  const wrap = document.getElementById("tok-blocks");
  wrap.innerHTML = REPORT_DATA.sentences.map((s, si) => `
    <div class="tok-block">
      <div class="tb-sentence">"${escapeHtml(s)}"</div>
      ${REPORT_DATA.models.map((m, mi) => {
        const ps = m.per_sentence[si];
        return `
        <div class="tok-row">
          <div class="tr-meta">
            <div class="tr-color" style="background:${MODEL_COLORS[mi % MODEL_COLORS.length]};"></div>
            <div class="tr-mname">${m.model_name}</div>
            <div class="tr-count">${ps.tokens.length} tokens</div>
          </div>
          <div class="tok-list">
            ${ps.tokens.map(t => `<span class="tok ${classifyToken(t)}">${escapeHtml(t)}</span>`).join("")}
          </div>
        </div>`;
      }).join("")}
    </div>
  `).join("");
}

// ---------- embeddings preview ----------
function divColor(v, max) {
  const t = Math.max(-1, Math.min(1, v / max));
  if (t > 0) {
    const r = Math.round(244 + (184 - 244) * t);
    const g = Math.round(237 + (67 - 237) * t);
    const b = Math.round(224 + (31 - 224) * t);
    return `rgb(${r},${g},${b})`;
  } else {
    const k = -t;
    const r = Math.round(244 + (45 - 244) * k);
    const g = Math.round(237 + (74 - 237) * k);
    const b = Math.round(224 + (92 - 224) * k);
    return `rgb(${r},${g},${b})`;
  }
}
function renderEmbeddings() {
  const wrap = document.getElementById("emb-blocks");
  wrap.innerHTML = REPORT_DATA.sentences.map((s, si) => {
    const allVals = REPORT_DATA.models.flatMap(m => m.embeddings_preview[si]);
    const max = Math.max(...allVals.map(Math.abs));
    return `
    <div class="emb-block">
      <div class="eb-sentence">"${escapeHtml(s)}"</div>
      ${REPORT_DATA.models.map((m, mi) => {
        const cells = m.embeddings_preview[si].map(v =>
          `<div style="background:${divColor(v, max)}" title="${v.toFixed(3)}"></div>`
        ).join("");
        return `
        <div class="emb-row">
          <div class="er-label">
            <div style="width:24px;height:3px;background:${MODEL_COLORS[mi % MODEL_COLORS.length]};margin-bottom:4px;"></div>
            ${m.model_name}<br>
            <span style="color:var(--ink-faint);">first 32 / ${m.hidden_dim} dims</span>
          </div>
          <div class="er-cells">${cells}</div>
        </div>`;
      }).join("")}
    </div>`;
  }).join("");
}

// ---------- similarity ----------
function simColor(v) {
  // -0.2 cool blue, 0 paper, 1 accent
  if (v >= 0) {
    const t = Math.min(1, v);
    const r = Math.round(244 + (184 - 244) * t);
    const g = Math.round(237 + (67 - 237) * t);
    const b = Math.round(224 + (31 - 224) * t);
    return `rgb(${r},${g},${b})`;
  } else {
    const t = Math.min(1, -v / 0.5);
    const r = Math.round(244 + (45 - 244) * t);
    const g = Math.round(237 + (74 - 237) * t);
    const b = Math.round(224 + (92 - 224) * t);
    return `rgb(${r},${g},${b})`;
  }
}
function renderSimilarity() {
  const grid = document.getElementById("sim-grid");
  grid.innerHTML = REPORT_DATA.models.map((m, mi) => {
    const M = m.similarity_matrix;
    const sents = REPORT_DATA.sentences;
    let table = "<table class='sim-table'><thead><tr><th></th>";
    sents.forEach((_, j) => table += `<th>S${j+1}</th>`);
    table += "</tr></thead><tbody>";
    sents.forEach((s, i) => {
      table += `<tr><th style="text-align:right;">S${i+1}</th>`;
      M[i].forEach((v, j) => {
        table += `<td style="background:${simColor(v)};color:${v > 0.85 ? 'var(--paper)' : 'var(--ink)'}">${v.toFixed(2)}</td>`;
      });
      table += "</tr>";
    });
    table += "</tbody></table>";
    return `
    <div class="sim-card">
      <div class="sh-color" style="background:${MODEL_COLORS[mi % MODEL_COLORS.length]};"></div>
      <h3>${m.model_name}</h3>
      ${table}
      <div style="margin-top:12px;font-family:'Fraunces',serif;font-style:italic;font-size:12px;color:var(--ink-faint);">
        ${sents.map((s, i) => `S${i+1}: ${escapeHtml(s.length > 50 ? s.slice(0, 50) + "…" : s)}`).join("&nbsp;·&nbsp;")}
      </div>
    </div>`;
  }).join("");
}

// ---------- divergence ----------
function renderDivergence() {
  const sents = REPORT_DATA.sentences;
  const models = REPORT_DATA.models;
  const pairs = [];
  for (let i = 0; i < sents.length; i++) {
    for (let j = i + 1; j < sents.length; j++) {
      const vals = models.map(m => m.similarity_matrix[i][j]);
      const min = Math.min(...vals), max = Math.max(...vals);
      const spread = max - min;
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      pairs.push({ i, j, vals, min, max, spread, mean });
    }
  }
  pairs.sort((a, b) => b.spread - a.spread);
  const top = pairs.slice(0, Math.min(5, pairs.length));

  const wrap = document.getElementById("diverge-panel");
  if (models.length < 2) {
    wrap.innerHTML = `<p style="font-family:'Fraunces',serif;font-style:italic;color:var(--ink-soft);">Add a second model to see disagreement.</p>`;
    return;
  }
  wrap.innerHTML = `
    <h3>Top ${top.length} pairs with the largest cross-model disagreement</h3>
    <p>The pairs below are where the models part ways most. If your real data lives in this kind of grey zone, the choice of model matters a lot — pick by testing on your own queries.</p>
    <div class="diverge-list">
      ${top.map(p => `
        <div class="dl-item">
          <div class="dl-pair">"${escapeHtml(sents[p.i])}" ↔ "${escapeHtml(sents[p.j])}"</div>
          <div style="margin-top:6px;">
            min ${p.min.toFixed(3)} · max ${p.max.toFixed(3)} ·
            <span class="dl-delta">Δ ${p.spread.toFixed(3)}</span> ·
            mean ${p.mean.toFixed(3)}
          </div>
          <div style="margin-top:6px;display:flex;gap:8px;flex-wrap:wrap;">
            ${models.map((m, mi) => `<span style="font-size:10px;color:var(--ink-faint);">
              <span style="display:inline-block;width:8px;height:8px;background:${MODEL_COLORS[mi % MODEL_COLORS.length]};margin-right:4px;"></span>
              ${m.model_name.split('/').pop()}: ${p.vals[mi].toFixed(3)}
            </span>`).join("")}
          </div>
        </div>
      `).join("")}
    </div>
  `;
}

renderMeta();
renderModelCards();
renderTokens();
renderEmbeddings();
renderSimilarity();
renderDivergence();
</script>

</body>
</html>
"""


def build_report(sentences, model_results, output_path):
    from datetime import datetime
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "sentences": sentences,
        "models": model_results,
    }
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(payload))
    Path(output_path).write_text(html, encoding="utf-8")


# ---------- CLI ----------
def interactive_sentences():
    print("\nEnter the sentences you want to compare, one per line.")
    print("Press Enter on an empty line when done.\n")
    out = []
    i = 1
    while True:
        try:
            s = input(f"  [{i}] ").strip()
        except EOFError:
            break
        if not s:
            if not out:
                print("  (need at least one sentence)")
                continue
            break
        out.append(s)
        i += 1
    return out


def interactive_models():
    print("\nWhich models? Enter HuggingFace model names, one per line.")
    print("Press Enter alone to use the defaults:")
    for m in DEFAULT_MODELS:
        print(f"    - {m}")
    print()
    out = []
    i = 1
    while True:
        try:
            s = input(f"  [{i}] ").strip()
        except EOFError:
            break
        if not s:
            break
        out.append(s)
        i += 1
    return out or DEFAULT_MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", help="HuggingFace model names")
    parser.add_argument("--sentences", nargs="+", help="Sentences to compare")
    parser.add_argument("--out", default="embedding_report.html", help="Output HTML path")
    parser.add_argument("--no-open", action="store_true", help="Don't auto-open the report")
    parser.add_argument("--demo", action="store_true", help="Use built-in demo sentences and models")
    args = parser.parse_args()

    if args.demo:
        sentences = DEFAULT_SENTENCES
        models = DEFAULT_MODELS
    else:
        sentences = args.sentences or interactive_sentences()
        models = args.models or interactive_models()

    print(f"\nComparing {len(models)} model(s) on {len(sentences)} sentence(s)...\n")
    results = []
    for m in models:
        try:
            r = encode_with_model(m, sentences)
            results.append(r)
            print(f"  ✓ {m} ({r['hidden_dim']}-dim, {r['tokenizer_class']})")
        except Exception as e:
            print(f"  ✗ {m} failed: {type(e).__name__}: {e}")

    if not results:
        print("\nNo models succeeded. Aborting.")
        sys.exit(1)

    out = Path(args.out).resolve()
    build_report(sentences, results, out)
    print(f"\nReport written to {out}")

    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
