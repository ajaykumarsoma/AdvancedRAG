"""
Advanced RAG — BM25 · Hybrid RRF · Cross-Encoder Reranking · Query Expansion
=============================================================================
Builds a four-stage production RAG pipeline from scratch and measures each
stage's incremental contribution to retrieval and answer accuracy.

Stages (each extends the previous):
  Stage 0 — TF-IDF baseline     (from RAG project)
  Stage 1 — BM25                (better term-frequency saturation)
  Stage 2 — Hybrid RRF          (BM25 + dense fusion via Reciprocal Rank Fusion)
  Stage 3 — Cross-Encoder Rerank (GPT-2 relevance scoring of top-10 candidates)
  Stage 4 — Query Expansion     (2 variant queries → union retrieval → rerank)

Techniques:

  BM25 (Robertson et al. 1994):
    score(D,Q) = Σ_t IDF(t) · (tf(t,D) · (k1+1)) / (tf(t,D) + k1·(1-b+b·|D|/avgdl))
    k1=1.5, b=0.75 — the standard Elasticsearch/Lucene defaults.
    vs TF-IDF: BM25 saturates term frequency (log scale TF),
    and length-normalises better (b parameter).

  Reciprocal Rank Fusion (Cormack et al. 2009):
    RRF(D) = Σ_r  1 / (k + rank_r(D))    k=60 (standard)
    Combines BM25 rank and dense embedding rank without tuning a
    weighting coefficient. The most reliable zero-shot fusion method.

  Cross-Encoder Reranking:
    For each (query, candidate doc) pair, compute:
      score = log P(" yes" | "Is the following relevant?\nDoc: {doc}\nQuery: {query}\nAnswer:")
    Rerank top-10 BM25+dense candidates by this score.
    Cross-encoders see both query and document jointly (unlike bi-encoders),
    giving much more accurate relevance judgements.

  Query Expansion:
    For each query, generate 2 alternative phrasings by prepending
    synonymic phrasing patterns and retrieving with all variants.
    Merge retrieved sets, deduplicate, then cross-encoder rerank.
    Improves recall when the query uses different vocabulary from the KB.

Metric: log P(gold_first_token | retrieved_context + question)
Same metric as RAG project — directly comparable.

M4 design: MPS for GPT-2. BM25/RRF/expansion are pure numpy.
No training. ~60 seconds total.
"""
import os, re, math
from collections import Counter
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import GPT2LMHeadModel, GPT2Tokenizer

DEVICE    = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEED      = 42; torch.manual_seed(SEED); np.random.seed(SEED)
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")

# BM25 params
K1, B = 1.5, 0.75
RRF_K = 60

KB = [
    "The capital of France is Paris, located on the River Seine.",
    "The capital of Japan is Tokyo, the world's most populous metropolitan area.",
    "The capital of Germany is Berlin, reunified in 1990 after the Cold War.",
    "The capital of Australia is Canberra, chosen as a compromise between Sydney and Melbourne.",
    "The capital of Brazil is Brasília, a planned city built in the 1950s.",
    "The capital of Canada is Ottawa, located in Ontario near the Quebec border.",
    "The capital of India is New Delhi, built during British colonial rule.",
    "The capital of China is Beijing, home to the Forbidden City and Tiananmen Square.",
    "The capital of Russia is Moscow, situated on the Moskva River.",
    "The capital of South Africa has three capitals: Pretoria executive, Cape Town legislative, Bloemfontein judicial.",
    "The Nile is the longest river in the world, flowing through northeastern Africa.",
    "The Amazon is the world's largest river by discharge volume, located in South America.",
    "Mount Everest, in the Himalayas on the Nepal-China border, is the highest mountain at 8,849 metres.",
    "The Pacific Ocean is the largest and deepest ocean, covering more than 30% of Earth's surface.",
    "The Sahara is the world's largest hot desert, covering much of North Africa.",
    "The speed of light in a vacuum is approximately 299,792 kilometres per second.",
    "The chemical formula for water is H2O, consisting of two hydrogen and one oxygen atom.",
    "The atomic number of hydrogen is 1, making it the lightest and most abundant element.",
    "The chemical symbol for gold is Au, from the Latin word aurum.",
    "The chemical symbol for iron is Fe, from the Latin word ferrum.",
    "The chemical symbol for sodium is Na, from the Latin word natrium.",
    "The chemical symbol for silver is Ag, from the Latin word argentum.",
    "DNA stands for deoxyribonucleic acid, the molecule that carries genetic instructions.",
    "The boiling point of water at sea level is 100 degrees Celsius or 212 degrees Fahrenheit.",
    "The freezing point of water is 0 degrees Celsius or 32 degrees Fahrenheit.",
    "Newton's first law states that an object at rest remains at rest unless acted on by a force.",
    "The theory of general relativity was published by Albert Einstein in 1915.",
    "Penicillin was discovered by Alexander Fleming in 1928.",
    "The structure of DNA was described by Watson and Crick in 1953.",
    "Photosynthesis is the process by which plants convert sunlight into chemical energy.",
    "The Python programming language was created by Guido van Rossum and released in 1991.",
    "The internet was developed from ARPANET, a US military network created in the 1960s.",
    "The World Wide Web was invented by Tim Berners-Lee in 1989 at CERN.",
    "The first iPhone was unveiled by Steve Jobs on January 9, 2007.",
    "Google was founded by Larry Page and Sergey Brin at Stanford University in 1998.",
    "The Linux kernel was created by Linus Torvalds and first released in 1991.",
    "Bitcoin was invented by the pseudonymous Satoshi Nakamoto and launched in 2009.",
    "The transformer architecture was introduced in the paper Attention Is All You Need in 2017.",
    "GPT stands for Generative Pre-trained Transformer.",
    "BERT stands for Bidirectional Encoder Representations from Transformers, released by Google in 2018.",
    "World War I began in 1914 and ended in 1918 with the Treaty of Versailles.",
    "World War II began in 1939 and ended in 1945 with Allied victory.",
    "The French Revolution began in 1789 with the storming of the Bastille.",
    "The American Declaration of Independence was adopted on July 4, 1776.",
    "The Berlin Wall fell on November 9, 1989.",
    "The first moon landing was achieved by Apollo 11 on July 20, 1969.",
    "Nelson Mandela became South Africa's first democratically elected president in 1994.",
    "The printing press was invented by Johannes Gutenberg around 1440.",
    "Hamlet was written by William Shakespeare, probably between 1599 and 1601.",
    "The Mona Lisa was painted by Leonardo da Vinci, likely between 1503 and 1519.",
    "The Eiffel Tower was built by Gustave Eiffel and completed in 1889.",
    "The Colosseum in Rome was completed in 80 AD and could hold up to 80,000 spectators.",
    "Harry Potter was written by J.K. Rowling, beginning with The Philosopher's Stone in 1997.",
    "Jupiter is the largest planet in the solar system, more massive than all other planets combined.",
    "Mercury is the closest planet to the Sun and has the shortest orbital period at 88 days.",
    "Mars is called the Red Planet because of iron oxide on its surface.",
    "Saturn is known for its distinctive ring system made of ice and rock particles.",
    "The Moon orbits Earth at an average distance of 384,400 kilometres.",
    "The Milky Way galaxy contains an estimated 100 to 400 billion stars.",
    "Pi is the ratio of a circle's circumference to its diameter, approximately 3.14159.",
    "The Pythagorean theorem states that a squared plus b squared equals c squared.",
]

QA = [
    ("The capital of France is", "Paris", 0),
    ("The capital of Japan is", "Tokyo", 1),
    ("The capital of Germany is", "Berlin", 2),
    ("The capital of Australia is", "Canberra", 3),
    ("The capital of Brazil is", "Bras", 4),
    ("The capital of Canada is", "Ottawa", 5),
    ("The longest river in the world is the", "Nile", 10),
    ("The largest ocean is the", "Pacific", 13),
    ("The speed of light is approximately", "299", 15),
    ("The chemical formula for water is", "H2O", 16),
    ("The chemical symbol for gold is", "Au", 18),
    ("The chemical symbol for iron is", "Fe", 19),
    ("The boiling point of water is", "100", 23),
    ("Penicillin was discovered by", "Fleming", 27),
    ("The structure of DNA was described by", "Watson", 28),
    ("Python was created by", "Rossum", 30),
    ("The World Wide Web was invented by", "Berners", 32),
    ("Google was founded by Larry Page and", "Brin", 34),
    ("The Linux kernel was created by", "Torvalds", 35),
    ("GPT stands for Generative Pre-trained", "Transform", 38),
    ("World War I ended in", "1918", 40),
    ("World War II began in", "1939", 41),
    ("The French Revolution began in", "1789", 42),
    ("The Berlin Wall fell in", "1989", 44),
    ("The first moon landing was achieved by", "Apollo", 45),
    ("Hamlet was written by", "Shakespeare", 48),
    ("The Mona Lisa was painted by", "Leonardo", 49),
    ("The Eiffel Tower was built by", "Eiffel", 50),
    ("Harry Potter was written by", "Rowling", 52),
    ("Jupiter is the", "largest", 53),
    ("Mercury is the closest planet to the", "Sun", 54),
    ("Pi is approximately", "3.14", 59),
    ("The Pythagorean theorem states a squared plus b squared equals", "c", 59),
    ("DNA stands for deoxyribonucleic", "acid", 22),
    ("The atomic number of hydrogen is", "1", 17),
    ("The theory of general relativity was published by", "Einstein", 26),
    ("Newton's first law states that", "object", 25),
    ("BERT stands for Bidirectional Encoder Representations from", "Transform", 39),
    ("The Bitcoin was invented by", "Nakamoto", 36),
    ("The transformer architecture was introduced in", "2017", 37),
]

# ── Tokenizer ────────────────────────────────────────────────────────────────
def tok(text): return re.findall(r"[a-z]+", text.lower())

# ── Stage 0: TF-IDF ───────────────────────────────────────────────────────────
def build_tfidf(corpus):
    N = len(corpus); tc = [tok(d) for d in corpus]
    df = Counter(w for d in tc for w in set(d))
    idf = {w: math.log((N+1)/(c+1)) for w,c in df.items()}
    V = list(idf); v2i = {w:i for i,w in enumerate(V)}
    rows = []
    for d in tc:
        tf = Counter(d); t = max(len(d),1)
        r = np.zeros(len(V))
        for w,c in tf.items():
            if w in v2i: r[v2i[w]] = c/t * idf[w]
        r /= np.linalg.norm(r)+1e-9; rows.append(r)
    return np.array(rows), V, v2i, idf

def tfidf_rank(q, mat, V, v2i, idf, k=10):
    toks = tok(q); tf = Counter(toks); t = max(len(toks),1)
    qv = np.zeros(len(V))
    for w,c in tf.items():
        if w in v2i: qv[v2i[w]] = c/t * idf.get(w,0)
    qv /= np.linalg.norm(qv)+1e-9
    scores = mat @ qv
    return scores.argsort()[::-1][:k].tolist()

# ── Stage 1: BM25 ─────────────────────────────────────────────────────────────
def build_bm25(corpus):
    tc = [tok(d) for d in corpus]
    N = len(corpus)
    avgdl = np.mean([len(d) for d in tc])
    df = Counter(w for d in tc for w in set(d))
    idf = {w: math.log((N - f + 0.5)/(f + 0.5) + 1) for w,f in df.items()}
    return tc, idf, avgdl

def bm25_rank(q, tc, idf, avgdl, k=10):
    qts = tok(q)
    scores = []
    for d in tc:
        tf_map = Counter(d); dl = len(d)
        s = sum(idf.get(t,0) * (tf_map[t]*(K1+1)) /
                (tf_map[t] + K1*(1-B+B*dl/avgdl)) for t in qts)
        scores.append(s)
    return np.array(scores).argsort()[::-1][:k].tolist()

# ── Stage 2: RRF (BM25 + dense) ──────────────────────────────────────────────
def rrf_fuse(rank_lists, k=RRF_K):
    scores = Counter()
    for ranks in rank_lists:
        for rank, doc_id in enumerate(ranks):
            scores[doc_id] += 1.0 / (k + rank + 1)
    return [d for d,_ in scores.most_common()]

def batch_embed_kb(model, tokeniser, texts, max_len=64):
    enc = tokeniser(texts, return_tensors="pt", padding=True,
                    truncation=True, max_length=max_len).to(DEVICE)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    h = out.hidden_states[-1]
    mask = enc["attention_mask"].unsqueeze(-1).float()
    vecs = (h*mask).sum(1)/(mask.sum(1))
    vecs = vecs.cpu().float().numpy()
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)+1e-9
    return vecs

def dense_rank(q_vec, kb_vecs, k=10):
    scores = kb_vecs @ q_vec
    return scores.argsort()[::-1][:k].tolist()

# ── Stage 3: Cross-Encoder Rerank ────────────────────────────────────────────
@torch.no_grad()
def cross_encode(model, tokeniser, query, docs, yes_id, no_id, top_k=1):
    scores = []
    for doc in docs:
        prompt = (f"Is the following relevant?\nDocument: {doc}\n"
                  f"Query: {query}\nAnswer:")
        enc = tokeniser(prompt, return_tensors="pt",
                        truncation=True, max_length=200).to(DEVICE)
        logits = model(**enc).logits[0, -1, :]
        lp = torch.log_softmax(logits, dim=-1)
        p_yes = float(torch.tensor([lp[yes_id], lp[no_id]]).softmax(0)[0])
        scores.append(p_yes)
    ranked = np.array(scores).argsort()[::-1][:top_k]
    return [docs[i] for i in ranked]

# ── Stage 4: Query Expansion ─────────────────────────────────────────────────
EXPANSION_PREFIXES = ["Tell me about", "What is the information regarding"]

def expand_query(query):
    base = query.rstrip("?:").strip()
    return [query] + [f"{p} {base.lower()}" for p in EXPANSION_PREFIXES]

# ── Log-prob scoring ──────────────────────────────────────────────────────────
@torch.no_grad()
def score_answer(model, tokeniser, context, question, gold_tok_id):
    prompt = f"Context: {context}\n\n{question}"
    enc = tokeniser(prompt, return_tensors="pt",
                    truncation=True, max_length=200).to(DEVICE)
    logits = model(**enc).logits[0, -1, :]
    return float(torch.log_softmax(logits, dim=-1)[gold_tok_id])

# ── Main ─────────────────────────────────────────────────────────────────────
print("="*58)
print("Advanced RAG — BM25 · Hybrid RRF · Rerank · Query Expansion")
print("="*58)
print(f"\n  KB: {len(KB)} facts  |  Questions: {len(QA)}  |  Device: {DEVICE}")

print("\nLoading GPT-2 Small...")
tokeniser = GPT2Tokenizer.from_pretrained("gpt2")
tokeniser.pad_token = tokeniser.eos_token
model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
model.eval()

YES_ID = tokeniser(" yes", add_special_tokens=False)["input_ids"][0]
NO_ID  = tokeniser(" no",  add_special_tokens=False)["input_ids"][0]

print("  Building indexes (TF-IDF, BM25, dense)...")
tfidf_mat, V, v2i, idf_map = build_tfidf(KB)
bm25_tc, bm25_idf, avgdl   = build_bm25(KB)
kb_vecs = batch_embed_kb(model, tokeniser, KB)   # (N,768)

# Retrieval accuracy + log-prob per stage
stage_names  = ["TF-IDF", "BM25", "Hybrid RRF", "Rerank", "QExpand+Rerank"]
ret_correct  = {s: [] for s in stage_names}
logprob_vals = {s: [] for s in stage_names}

print(f"\nEvaluating {len(QA)} questions × {len(stage_names)} stages...")
for q, gold, gold_idx in QA:
    gold_tok = tokeniser(" "+gold, add_special_tokens=False)["input_ids"][0]

    # Stage 0: TF-IDF
    tf_rank  = tfidf_rank(q, tfidf_mat, V, v2i, idf_map, k=10)
    ctx0 = KB[tf_rank[0]]
    ret_correct["TF-IDF"].append(int(gold_idx in tf_rank[:1]))
    logprob_vals["TF-IDF"].append(score_answer(model, tokeniser, ctx0, q, gold_tok))

    # Stage 1: BM25
    bm_rank = bm25_rank(q, bm25_tc, bm25_idf, avgdl, k=10)
    ctx1 = KB[bm_rank[0]]
    ret_correct["BM25"].append(int(gold_idx in bm_rank[:1]))
    logprob_vals["BM25"].append(score_answer(model, tokeniser, ctx1, q, gold_tok))

    # Stage 2: Hybrid RRF
    q_enc = tokeniser(q, return_tensors="pt", truncation=True, max_length=64).to(DEVICE)
    with torch.no_grad():
        out = model(**q_enc, output_hidden_states=True)
    qv = out.hidden_states[-1].mean(1).squeeze().cpu().float().numpy()
    qv /= np.linalg.norm(qv)+1e-9
    dense_r = dense_rank(qv, kb_vecs, k=10)
    rrf_r   = rrf_fuse([bm_rank, dense_r])
    ctx2 = KB[rrf_r[0]]
    ret_correct["Hybrid RRF"].append(int(gold_idx in rrf_r[:1]))
    logprob_vals["Hybrid RRF"].append(score_answer(model, tokeniser, ctx2, q, gold_tok))

    # Stage 3: Cross-Encoder Rerank top-10 RRF candidates
    cands   = [KB[i] for i in rrf_r[:10]]
    reranked = cross_encode(model, tokeniser, q, cands, YES_ID, NO_ID, top_k=1)
    ctx3 = reranked[0]
    rr_idx = KB.index(ctx3) if ctx3 in KB else -1
    ret_correct["Rerank"].append(int(gold_idx == rr_idx))
    logprob_vals["Rerank"].append(score_answer(model, tokeniser, ctx3, q, gold_tok))

    # Stage 4: Query Expansion + Rerank
    variants = expand_query(q)
    all_cands = []
    seen = set()
    for vq in variants:
        bm_v = bm25_rank(vq, bm25_tc, bm25_idf, avgdl, k=5)
        for idx in bm_v:
            if idx not in seen: all_cands.append(KB[idx]); seen.add(idx)
    reranked4 = cross_encode(model, tokeniser, q, all_cands[:15], YES_ID, NO_ID, top_k=1)
    ctx4 = reranked4[0]
    qe_idx = KB.index(ctx4) if ctx4 in KB else -1
    ret_correct["QExpand+Rerank"].append(int(gold_idx == qe_idx))
    logprob_vals["QExpand+Rerank"].append(score_answer(model, tokeniser, ctx4, q, gold_tok))

# ── Results ──────────────────────────────────────────────────────────────────
print(f"\n{'Stage':<22} {'Ret@1':>6} {'Mean logP':>10} {'logP lift':>10}")
print("-"*52)
base_lp = np.mean(logprob_vals["TF-IDF"])
for s in stage_names:
    r  = np.mean(ret_correct[s])
    lp = np.mean(logprob_vals[s])
    print(f"  {s:<20} {r:>5.0%}  {lp:>+9.2f}  {lp-base_lp:>+9.2f}")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
colors = ["#94a3b8","#2563eb","#7c3aed","#16a34a","#dc2626"]

ax = axes[0]
ret_vals = [np.mean(ret_correct[s]) for s in stage_names]
bars = ax.bar(range(len(stage_names)), ret_vals, color=colors, width=0.6)
ax.set_xticks(range(len(stage_names)))
ax.set_xticklabels([s.replace(" ","\n") for s in stage_names], fontsize=8)
ax.set_ylabel("Retrieval accuracy (R@1)"); ax.set_ylim(0,1.15)
ax.set_title("Retrieval Accuracy by Stage\n(R@1 — correct doc in top-1)", fontsize=10)
ax.grid(axis="y", alpha=0.3)
for bar,v in zip(bars,ret_vals):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.02, f"{v:.0%}",
            ha="center", fontsize=9, fontweight="bold")

ax = axes[1]
lp_vals = [np.mean(logprob_vals[s]) for s in stage_names]
lift_vals = [v - lp_vals[0] for v in lp_vals]
bars = ax.bar(range(len(stage_names)), lift_vals, color=colors, width=0.6)
ax.set_xticks(range(len(stage_names)))
ax.set_xticklabels([s.replace(" ","\n") for s in stage_names], fontsize=8)
ax.set_ylabel("Log-prob lift vs TF-IDF baseline")
ax.set_title("Answer Log-Prob Lift per Stage\n(↑ = better P(gold answer | context))", fontsize=10)
ax.axhline(0, color="black", lw=0.8); ax.grid(axis="y", alpha=0.3)
for bar,v in zip(bars,lift_vals):
    ax.text(bar.get_x()+bar.get_width()/2, v+(0.05 if v>=0 else -0.15),
            f"{v:+.2f}", ha="center", fontsize=9, fontweight="bold")

ax = axes[2]
ax.plot(range(len(stage_names)), ret_vals, "o-", lw=2, color="#2563eb",
        ms=9, label="Retrieval R@1")
ax2 = ax.twinx()
ax2.plot(range(len(stage_names)), lp_vals, "s--", lw=2, color="#dc2626",
         ms=9, label="Mean log-prob")
ax.set_xticks(range(len(stage_names)))
ax.set_xticklabels([s.replace(" ","\n") for s in stage_names], fontsize=8)
ax.set_ylabel("Retrieval accuracy", color="#2563eb")
ax2.set_ylabel("Mean log P(gold)", color="#dc2626")
ax.set_title("Retrieval vs Answer Quality\nper Pipeline Stage", fontsize=10)
lines1,labs1 = ax.get_legend_handles_labels()
lines2,labs2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, labs1+labs2, fontsize=8, loc="lower right")
ax.grid(alpha=0.3)

fig.suptitle(f"Advanced RAG Pipeline — {len(KB)}-fact KB | {len(QA)} questions | {DEVICE}\n"
             f"TF-IDF → BM25 → Hybrid RRF → Cross-Encoder Rerank → Query Expansion",
             fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR,"advanced_rag.png"), dpi=150, bbox_inches="tight")
plt.close(fig); print("\n  Saved → advanced_rag.png")

print()
print("="*58)
print("EXPERIMENT COMPLETE")
print("="*58)
for s in stage_names:
    r  = np.mean(ret_correct[s])
    lp = np.mean(logprob_vals[s])
    print(f"  {s:<22} ret={r:.0%}  logP={lp:+.2f}  lift={lp-base_lp:+.2f}")
print(f"\nPlots → {PLOTS_DIR}/")
