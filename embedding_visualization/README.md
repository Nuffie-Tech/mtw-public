# Note:
This readme file and all code was generated using Claude!

# Embedding Models — Learning Toolkit

A small set of files for understanding how text embedding models work and comparing different ones on your own data. Built around the question "what actually happens when a sentence becomes a vector?"

## Contents

| File | What it is | Needs internet? |
|---|---|---|
| `embedding_pipeline.py` | A from-scratch simulation of the embedding pipeline (tokenize → embed → attention → pool → normalize). Educational. | No |
| `embedding_visualization.html` | Interactive 6-step walkthrough of the pipeline above. Open in any browser. | No (uses a CDN font) |
| `embed_compare.py` | Real comparison tool — loads actual Hugging Face models and shows how they tokenize and embed your sentences differently. | Yes (downloads models) |

The recommended path is: open the HTML to build intuition, skim the pipeline script to see the math, then run the comparison tool on your own text.

## Requirements

You need Python 3.9 or newer. Install dependencies:

```bash
pip install sentence-transformers numpy
```

That's it for `embed_compare.py`. The pipeline script only needs `numpy`. The HTML file needs no installation — just a browser.

If you prefer isolated environments:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install sentence-transformers numpy
```

The first time you run `embed_compare.py` with a given model, `sentence-transformers` downloads the model weights from Hugging Face (typically a few hundred MB per model) and caches them under `~/.cache/huggingface/`. Subsequent runs are offline-capable.

---

## 1. `embedding_pipeline.py`

A self-contained simulation of every step a transformer-based embedding model performs. It uses random but deterministic weights, so the *shape* of the computation is real even though the *values* are not. This is the educational counterpart to `embed_compare.py` — read it to understand the mechanics.

**What it does, step by step:**

1. **Tokenization** — splits an input string into tokens, mimicking BERT-style WordPiece behavior. Adds `[CLS]` and `[SEP]` markers and converts each token to an integer ID via hashing.
2. **Token embedding lookup** — replaces each token ID with a vector. Adds sinusoidal positional encoding so the model knows token order.
3. **Multi-head self-attention** — runs three transformer encoder layers, each with four attention heads, residual connections, and layer normalization. This is where context flows between tokens.
4. **Mean pooling** — averages the contextual token vectors into one sentence-level vector.
5. **L2 normalization** — divides by the vector's length so it sits on the unit sphere, which makes cosine similarity well-behaved.
6. **PCA projection** — projects the high-dimensional vectors to 2D so they can be plotted.

**Run it:**

```bash
python embedding_pipeline.py
```

It prints a similarity matrix to your terminal and writes `embedding_data.json` next to itself. That JSON is what `embedding_visualization.html` consumes (the version shipped already has data baked in, so you don't need to re-run the script just to view the HTML).

**Tweak it:** change `SENTENCES`, `FOCUS_SENTENCE`, or the dimensions (`HIDDEN_DIM`, `N_HEADS`, `N_LAYERS`) at the top of the file. The defaults are deliberately small so output stays readable.

A real production model like `nomic-embed-text-v1.5` runs the same operations at 768 dimensions across 12 layers with 12 heads, on weights trained over billions of tokens. Use this script to understand the *process*; use `embed_compare.py` to see *real* outputs.

---

## 2. `embedding_visualization.html`

A standalone interactive page that walks through the pipeline above in six clickable steps. Designed for learning by clicking — no code, no setup.

**Open it:**

```bash
# macOS
open embedding_visualization.html

# Linux
xdg-open embedding_visualization.html

# Windows
start embedding_visualization.html
```

Or just double-click the file. The page loads its data from a JSON blob embedded directly in the HTML, so it works fully offline once the page is open. The only network request is for Google Fonts; if you're offline the page still renders, just with fallback fonts.

**What you'll see:**

- **Step 1 · Tokenization** — the input string sliced into tokens with their integer IDs
- **Step 2 · Token embeddings** — each token's vector shown as a colored heatmap row
- **Step 3 · Self-attention** — the attention matrix with hover-to-inspect weights
- **Step 4 · Before vs. after** — PCA scatter plots showing how tokens reposition once context flows through them
- **Step 5 · Pooling** — many vectors collapsing into one sentence vector
- **Step 6 · Similarity** — pairwise cosine similarity across six sample sentences

**To regenerate with different sentences:** edit `SENTENCES` and `FOCUS_SENTENCE` in `embedding_pipeline.py`, run it to produce a new `embedding_data.json`, then inline that JSON into the HTML's `EMBEDDING_DATA` variable (search for `EMBEDDING_DATA = ` in the file).

---

## 3. `embed_compare.py`

The practical comparison tool. Loads real embedding models from Hugging Face and shows you, side by side, how they tokenize and embed *your* sentences. This is the file you'll spend the most time with.

**Three ways to run it:**

```bash
# Interactive — prompts for sentences and models
python embed_compare.py

# One-liner with your own inputs
python embed_compare.py \
  --models sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 \
  --sentences "Hello world" "Antidisestablishmentarianism"

# Demo mode with built-in defaults
python embed_compare.py --demo
```

**Other useful flags:**

- `--out my_report.html` — choose the output filename (default: `embedding_report.html`)
- `--no-open` — don't auto-launch the browser

**What you get:** a self-contained HTML report with five sections — model overview, side-by-side tokenization (subwords highlighted), vector previews as colored heatmaps, pairwise similarity matrices per model, and a divergence panel that surfaces the sentence pairs where models disagree most. The report is self-contained and shareable.

**Recommended models to try.** Any sentence-transformers-compatible model on Hugging Face works. A balanced starter set spanning sizes, tokenizers, and architectures:

- `sentence-transformers/all-MiniLM-L6-v2` — 22M parameters, 384 dims, fast CPU baseline
- `BAAI/bge-small-en-v1.5` — 33M, 384 dims, strong English performance
- `nomic-ai/nomic-embed-text-v1.5` — 137M, 768 dims, long context (8k tokens)
- `intfloat/e5-base-v2` — uses `query:` / `passage:` prefix convention
- `BAAI/bge-m3` — multilingual, 100+ languages
- `Qwen/Qwen3-Embedding-0.6B` — top of MTEB multilingual at small size
- `jinaai/jina-embeddings-v2-base-code` — specialized for code

The script auto-detects when nomic and e5 want input prefixes and adds them.

**Where to look first when comparing tokenizers.** Feed it inputs likely to expose differences: long words (`Antidisestablishmentarianism`), technical jargon, hyphenated terms (`COVID-19`, `state-of-the-art`), contractions (`don't`, `it's`), accented characters (`naïve résumé`), or domain-specific vocabulary from your own corpus. Models with smaller vocabularies fragment unfamiliar words more aggressively, which affects both retrieval quality and cost.

---

## Troubleshooting

**`OSError: We couldn't connect to 'https://huggingface.co'`** — `embed_compare.py` needs internet on the first run for each model to download weights. After that it caches locally. If you're behind a corporate proxy, set `HTTPS_PROXY` and `HTTP_PROXY` environment variables.

**`trust_remote_code` warnings** — some models (notably nomic and Qwen3) ship custom Python code with their weights. The script passes `trust_remote_code=True` so they load. If you're cautious about this, stick to standard models like the BGE and sentence-transformers families which don't require it.

**Slow on first run** — model downloads are typically 100–500 MB each. Subsequent runs read from cache and load in seconds.

**Out of memory** — these models load into RAM. The defaults (MiniLM, BGE-small, nomic) need under 1 GB combined. Larger models like `Qwen3-Embedding-8B` need 16 GB+. Pick the smallest model that gets the job done.

**No GPU?** — these models run fine on CPU at the sentence counts you'll use for exploration (tens to hundreds). If you want to embed thousands of documents you'll want a GPU; install PyTorch with CUDA support before installing `sentence-transformers`.

---

## License

MIT. Use, modify, and redistribute freely.
