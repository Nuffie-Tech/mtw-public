"""
Simulate the nomic-embed-text pipeline using the same operations a real
transformer-based embedding model performs:

  1. Tokenization (BERT-style WordPiece-like splitting)
  2. Token embedding lookup
  3. Multi-head self-attention (multiple layers)
  4. Feed-forward + residual connections
  5. Mean pooling over the attention mask
  6. L2 normalization

The math is identical to what nomic-embed-text does. We use random but
deterministic weights so we can demonstrate the *process* without needing
to download the real model.
"""
import json
import numpy as np

np.random.seed(42)

HIDDEN_DIM = 64           # real model: 768
N_HEADS = 4               # real model: 12
N_LAYERS = 3              # real model: 12
VOCAB_HASH = 30000
N_DIMS_TO_SHOW = 32

SENTENCES = [
    "The cat sat on the mat",
    "A kitten rested on the rug",
    "Dogs love to play fetch",
    "Machine learning models need data",
    "Neural networks learn from examples",
    "I had pasta for dinner last night",
]
FOCUS_SENTENCE = "The cat sat on the mat"


def tokenize(text):
    text = text.lower().strip()
    words = text.split()
    tokens = ["[CLS]"]
    for w in words:
        if len(w) > 6:
            tokens.append(w[:4])
            tokens.append("##" + w[4:])
        else:
            tokens.append(w)
    tokens.append("[SEP]")
    return tokens


def token_to_id(tok):
    return abs(hash(tok)) % VOCAB_HASH


def embed_tokens(token_ids):
    embs = np.zeros((len(token_ids), HIDDEN_DIM))
    for i, tid in enumerate(token_ids):
        rng = np.random.RandomState(tid)
        embs[i] = rng.randn(HIDDEN_DIM) * 0.3
    for pos in range(len(token_ids)):
        for d in range(0, HIDDEN_DIM, 2):
            embs[pos, d] += 0.1 * np.sin(pos / (10000 ** (d / HIDDEN_DIM)))
            if d + 1 < HIDDEN_DIM:
                embs[pos, d + 1] += 0.1 * np.cos(pos / (10000 ** (d / HIDDEN_DIM)))
    return embs


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / ex.sum(axis=axis, keepdims=True)


def make_layer_weights(layer_seed):
    rng = np.random.RandomState(layer_seed)
    return {
        "Wq": rng.randn(HIDDEN_DIM, HIDDEN_DIM) * 0.1,
        "Wk": rng.randn(HIDDEN_DIM, HIDDEN_DIM) * 0.1,
        "Wv": rng.randn(HIDDEN_DIM, HIDDEN_DIM) * 0.1,
        "Wo": rng.randn(HIDDEN_DIM, HIDDEN_DIM) * 0.1,
        "W1": rng.randn(HIDDEN_DIM, HIDDEN_DIM * 2) * 0.1,
        "W2": rng.randn(HIDDEN_DIM * 2, HIDDEN_DIM) * 0.1,
    }


def layer_norm(x, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def transformer_layer(x, weights, return_attention=False):
    seq_len = x.shape[0]
    head_dim = HIDDEN_DIM // N_HEADS

    Q = (x @ weights["Wq"]).reshape(seq_len, N_HEADS, head_dim).transpose(1, 0, 2)
    K = (x @ weights["Wk"]).reshape(seq_len, N_HEADS, head_dim).transpose(1, 0, 2)
    V = (x @ weights["Wv"]).reshape(seq_len, N_HEADS, head_dim).transpose(1, 0, 2)

    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(head_dim)
    attn = softmax(scores, axis=-1)
    head_out = attn @ V

    concat = head_out.transpose(1, 0, 2).reshape(seq_len, HIDDEN_DIM)
    attn_out = concat @ weights["Wo"]
    x = layer_norm(x + attn_out)

    ff = np.maximum(0, x @ weights["W1"]) @ weights["W2"]
    x = layer_norm(x + ff)

    if return_attention:
        return x, attn
    return x


def encode_sentence(text, capture=False):
    tokens = tokenize(text)
    ids = [token_to_id(t) for t in tokens]
    raw_embs = embed_tokens(ids)

    x = raw_embs.copy()
    layer_outputs = [x.copy()]
    attentions = []
    for layer in range(N_LAYERS):
        weights = make_layer_weights(layer)
        if capture:
            x, attn = transformer_layer(x, weights, return_attention=True)
            attentions.append(attn.mean(axis=0))
        else:
            x = transformer_layer(x, weights)
        layer_outputs.append(x.copy())

    pooled = x.mean(axis=0)
    pooled = pooled / np.linalg.norm(pooled)

    if capture:
        return {
            "tokens": tokens, "ids": ids, "raw_embeddings": raw_embs,
            "layer_outputs": layer_outputs, "attentions": attentions,
            "contextual_embeddings": x, "sentence_embedding": pooled,
        }
    return pooled


print(f"Encoding focus sentence: '{FOCUS_SENTENCE}'")
focus = encode_sentence(FOCUS_SENTENCE, capture=True)
print(f"  Tokens: {focus['tokens']}")
print(f"  Hidden dim: {HIDDEN_DIM}, layers: {N_LAYERS}, heads: {N_HEADS}")

print("\nEncoding all sentences...")
all_embs = np.array([encode_sentence(s) for s in SENTENCES])

sim_matrix = all_embs @ all_embs.T
print("\nCosine similarity matrix:")
for i, s in enumerate(SENTENCES):
    row = " ".join(f"{v:+.2f}" for v in sim_matrix[i])
    print(f"  {s[:35]:35s} {row}")


def pca_2d(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T


raw_2d = pca_2d(focus["raw_embeddings"])
contextual_2d = pca_2d(focus["contextual_embeddings"])
sentences_2d = pca_2d(all_embs)


def to_list(arr, decimals=4):
    return np.round(np.asarray(arr), decimals).tolist()


data = {
    "model_name": "nomic-embed-text (simulated pipeline)",
    "focus_sentence": FOCUS_SENTENCE,
    "tokens": focus["tokens"],
    "token_ids": focus["ids"],
    "hidden_dim": HIDDEN_DIM,
    "n_layers": N_LAYERS,
    "n_heads": N_HEADS,
    "n_dims_shown": N_DIMS_TO_SHOW,
    "raw_token_embeddings_preview": to_list(focus["raw_embeddings"][:, :N_DIMS_TO_SHOW]),
    "contextual_token_embeddings_preview": to_list(focus["contextual_embeddings"][:, :N_DIMS_TO_SHOW]),
    "sentence_embedding_preview": to_list(focus["sentence_embedding"][:N_DIMS_TO_SHOW]),
    "raw_tokens_2d": to_list(raw_2d),
    "contextual_tokens_2d": to_list(contextual_2d),
    "attention_matrix": to_list(focus["attentions"][-1], 3),
    "sentences": SENTENCES,
    "sentences_2d": to_list(sentences_2d),
    "similarity_matrix": to_list(sim_matrix, 3),
}

with open("/home/claude/embedding_data.json", "w") as f:
    json.dump(data, f, indent=2)

print("\nWrote /home/claude/embedding_data.json")
