# Model pipeline

The end-to-end workflow of LCMM: every component, in the order data flows through it, as implemented in [`train_v5.ipynb`](../notebooks/training/train_v5.ipynb) (cell 3 model code; the eval notebooks use an identical copy). Section 5 shows how earlier versions differ. Section 6 lists corrections to the hand-drawn version of this diagram.

Notation: B = batch (16), P = prefix length (1,024), S = suffix length (256), d = model width (384), M = memory slots (32), K = fixed tail slots (16).

---

## 1. Full pipeline (v5, `WRITER="hybrid"`, default config)

![LCMM v5 pipeline](images/model_pipeline.svg)

The same pipeline as a Mermaid flowchart (GitHub renders it as a diagram):

```mermaid
flowchart TB
    W["Wikipedia window<br/>1,281 BPE tokens"]
    W --> P["Prefix tokens w[0:1024]<br/>never seen by the decoder"]
    W --> S["Suffix tokens w[1024:1280]<br/>targets = next token"]

    subgraph ENC["Prefix path: encoder"]
        direction TB
        P --> E0["Token embedding<br/>(shared table)"]
        E0 --> E1["Encoder: 2 × bidirectional Mamba (SSD)<br/>forward + backward scan, residual"]
        E1 --> E2["enc_norm → states h1 … h1024"]
        E2 --> T["Fixed tail<br/>states at last 16 positions<br/>no score, no gradient"]
        E2 --> WR["Laya Writer<br/>MLP scores positions 0–1007<br/>top-16 (Gumbel in training)"]
        T --> MEM["Memory bank, M = 32<br/>[16 writer picks | 16 tail]<br/>+ slot position embedding<br/>mem_norm × straight-through factor"]
        WR --> MEM
    end

    subgraph DEC["Suffix path: decoder"]
        direction TB
        S --> D0["Token embedding<br/>(same shared table)"]
        D0 --> L1["Mamba layers 1–3 (causal)"]
        L1 --> X1["Gated cross-attention #1"]
        X1 --> L2["Mamba layers 4–6 (causal)"]
        L2 --> X2["Gated cross-attention #2"]
        X2 --> H["final_norm → tied LM head"]
        H --> LOSS["Cross-entropy on 256 suffix tokens"]
    end

    MEM -. "keys, values" .-> X1
    MEM -. "keys, values" .-> X2

    classDef enc fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef wr fill:#fff7ed,stroke:#c2410c,color:#0f172a
    classDef mem fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef dec fill:#f3e8ff,stroke:#7e22ce,color:#0f172a
    classDef io fill:#f1f5f9,stroke:#475569,color:#0f172a
    class P,E0,E1,E2 enc
    class WR wr
    class T,MEM,X1,X2 mem
    class S,D0,L1,L2 dec
    class W,H,LOSS io
```

Plain-text version (fits a narrow screen):

```
Wikipedia window (1,281 tokens)
 │
 ├─► PREFIX w[0:1024]                 ├─► SUFFIX w[1024:1280]
 │     │                              │     │
 │   Token embedding (shared)         │   Token embedding (shared)
 │     │                              │     │
 │   Encoder: 2 × Bi-Mamba            │   Mamba layer 1
 │   (fwd + bwd scan)                 │   Mamba layer 2
 │     │                              │   Mamba layer 3
 │   enc_norm → h1 … h1024            │     │
 │     │                              │   Cross-attn #1 ◄── memory
 │     ├─► Fixed tail (last 16)       │     │
 │     └─► Laya Writer (top 16        │   Mamba layer 4
 │         of positions 0–1007)       │   Mamba layer 5
 │           │                        │   Mamba layer 6
 │   MEMORY: 32 slots                 │     │
 │   [16 picks | 16 tail]             │   Cross-attn #2 ◄── memory
 │   + slot position embedding        │     │
 │   mem_norm × straight-through      │   final_norm → tied LM head
 │     │                              │     │
 │     └──── keys, values ──► both    │   loss on 256 suffix tokens
 │           cross-attn blocks        │
```

Each gated cross-attention computes `x ← x + keep · σ(Wg·RMSNorm(x)) ⊙ (Attn(Q=x, K=V=memory)·Wo)`, with 6 heads of 64, no mask, `Wo` zero-initialised, and `keep = 0` for 10% of training samples (memory dropout).

---

## 2. Components

| # | Component | Shape in → out | Parameters | Notes |
|---|---|---|---|---|
| 1 | BPE tokenizer | text → ids | — | 16,384 vocab, trained on 30k articles; only articles ≥ 1,281 tokens kept |
| 2 | Window sampler | article → 1,281 ids | — | prefix 1,024, suffix 256, +1 for shifted targets; long articles over-represented |
| 3 | Token embedding | B×L → B×L×384 | 6.29M | one table for encoder input, decoder input and LM head |
| 4 | SSD block (Mamba-2 style) | B×L×384 → B×L×384 | 0.94M each | in_proj 384→1,676; depthwise conv k=4 over 896 channels; 12 heads × 64, state 64, chunk 64; gated RMSNorm; out_proj 768→384. Pure PyTorch, checked against a sequential recurrence |
| 5 | Encoder BiLayer ×2 | B×1024×384 → same | 2 SSD blocks each | forward scan + flipped backward scan, summed, residual. `ENC_BIDIR=False` uses one causal block |
| 6 | enc_norm | | | RMSNorm. Writer and memory read the post-norm states; the `norm` baseline uses pre-norm magnitude |
| 7 | Laya Writer | B×1024×384 → B×1024 scores | 148k | MLP 384→384→GELU→1. Trained only through the straight-through factor and Gumbel exploration |
| 8 | Slot selection | scores → 32 indices | — | hybrid: 16 picks from positions 0–1,007 + fixed 1,008–1,023. Other writers: `learned` (all 32 picked), `tail`, `norm`, `random` |
| 9 | Slot position embedding | index → 384 | 393k | added to each gathered state so the decoder knows where in the prefix it came from |
| 10 | mem_norm + straight-through | B×32×384 | | factor σ(s)−stopgrad(σ(s))+1 = 1 forward; applied after the norm because RMSNorm is scale-invariant |
| 11 | State slots (optional) | encoder final states → +48 slots | 1.6M | one per layer × direction × head; projected 4,096→384 plus an id embedding. Off in all runs so far |
| 12 | Decoder CausalLayer ×6 | B×256×384 → same | 1 SSD block each | sees only the suffix, never prefix tokens |
| 13 | GatedCrossAttn ×2 | B×256×384 + memory → B×256×384 | 0.74M each | after decoder layers 3 and 6; per-channel sigmoid gate from the decoder state; zero-init output |
| 14 | Memory dropout | per sample | — | training only: 10% of samples get keep=0, so the cross-attention update is zeroed and "no memory" is in-distribution |
| 15 | final_norm + tied LM head | B×256×384 → B×256×16,384 | — | head shares the embedding table |
| 16 | Loss | | — | mean cross-entropy over the 256 suffix positions |

Total: **17,751,017 parameters** for `lcmm` (≈12.0M for `full_context` / `suffix_only`, which have no encoder, writer or cross-attention).

---

## 3. Training-time vs evaluation-time path

| Step | Training | Evaluation |
|---|---|---|
| Writer selection | Gumbel noise × τ added to scores, τ anneals 1.0 → 0.1 | plain top-k (τ = 0) |
| Straight-through factor | carries gradient to the writer | value 1, no effect |
| Memory dropout | keep = 0 for 10% of samples | off; "no memory" ablation skips cross-attention |
| Random writer | fresh randomness | fixed seed 0 (deterministic) |
| Mixed precision | fp16 autocast, mixer norm kept ≥ fp32 | same |
| Extra eval paths | | shuffled memory (another article's), slot swaps, drop tests, chunk memories, gap shifts, needle insertion |

---

## 4. Baseline modes (same targets, same decoder)

```
 MODE="lcmm"          prefix ──► encoder ──► writer ──► memory ──┐
                      suffix ───────────────────────────────────► decoder (+ cross-attn) ──► loss

 MODE="full_context"  prefix + suffix (1,280 tokens) ──────────► decoder (no memory) ──► loss on last 256

 MODE="suffix_only"   suffix ──────────────────────────────────► decoder (no memory) ──► loss
```

Writer variants inside `lcmm`: `hybrid` (v5 default), `learned` (v4), `tail` (key control), `norm`, `random`.

---

## 5. How the pipeline changed across versions

| Component | v1 | v2 | v4 (evaluated run) | v5 (evaluated run) |
|---|---|---|---|---|
| Memory size M | 64 | 64 | 64 | **32** |
| Slot choice | writer picks all 64 | same | same | **16 fixed tail + 16 writer picks** |
| Writer candidates | all 1,024 | all 1,024 | all 1,024 | positions 0–1,007 (tail excluded) |
| Straight-through factor | before mem_norm (≈0 gradient, bug) | **after mem_norm** | after | after |
| `norm` writer score | post-norm magnitude (≈constant, bug) | **pre-norm magnitude** | pre-norm | pre-norm |
| Cross-attn init | gate bias −4 (throttled memory path) | **zero-init Wo, gate bias 0** | same | same |
| Mixer norm precision | fp16 | **≥ fp32** | ≥ fp32 | ≥ fp32 |
| Memory dropout | — | — | — | **0.1** |
| Writers available | learned, norm | + random | learned, norm, random | + **hybrid, tail** |
| Options | — | — | — | `STATE_SLOTS`, `ENC_BIDIR`, `GAP_MAX`, `MEM_PROCESSOR` |
| Training data | Wikipedia cache | same | 150M tokens (HF stream) | **500M tokens** |

Encoder, decoder, SSD blocks, cross-attention placement and the tied head are the same in every version.

---

## 6. Issues in the hand-drawn diagram (checked against the code)

| # | In the hand-drawn diagram | What the code does | Fix in the diagram |
|---|---|---|---|
| 1 | Memory bank `[16 tail \| 16 wr]` | Slots are concatenated as `[picks, tail]`, and since picks come from positions < 1,008 the bank is ordered by prefix position | Write `[16 writer picks \| 16 tail]` |
| 2 | Writer chooses among all tokens | Writer can only pick from positions 0–1,007; the last 16 are reserved for the tail | Add "candidates exclude the tail" |
| 3 | No position information on slots | `slot_pos(index)` embedding is added to every slot before `mem_norm` | Add a "slot position embedding" step |
| 4 | "writer gradient flows here" at `mem_norm` | The straight-through factor multiplies the memory *after* `mem_norm`; tail slots get a constant 1 (no gradient) | Show the factor as a step after the norm |
| 5 | "dropout 0.1 → empty memory" | The memory is still built; for 10% of samples the cross-attention *update* is multiplied by 0 (the whole sample, not individual slots) | Write "10% of samples: cross-attn update × 0" |
| 6 | Suffix goes straight into the decoder | Suffix tokens pass through the same shared token embedding first | Add the embedding on the suffix side |
| 7 | "probed after L2, L5" | 2 cross-attention blocks sit after decoder layers 3 and 6 (code indices 2 and 5, which the eval tables print). There are not cross-attn blocks in every layer | Write "after layers 3 and 6" and show only 2 blocks |
| 8 | Separate "sigmoid memory GATE" block | The gate is inside each cross-attention: σ(Wg·RMSNorm(x)) per channel, multiplying the zero-initialised output | Draw the gate inside GatedCrossAttn |
| 9 | Fixed tail = "last 16 toks" | The tail holds the encoder's *hidden states* at those positions, which (bidirectional encoder) summarise the whole prefix, not raw tokens | Write "states at the last 16 positions" |
| 10 | LM head only | There is a final RMSNorm, and the head is the transposed embedding (tied weights) | Add `final_norm` and "tied" |
| 11 | Writer details missing | Training uses Gumbel top-k with τ 1.0 → 0.1; evaluation uses plain top-k | Optional annotation |
| 12 | Options not shown | `STATE_SLOTS` (+48 slots), `MEM_PROCESSOR`, `GAP_MAX` exist but are off in every run so far | Optional, mark as "off" |

The overall structure of the hand-drawn diagram is right: prefix → bidirectional Mamba encoder → fixed tail + Laya writer → 32-slot memory → causal Mamba decoder reading the memory through gated cross-attention → LM head.
