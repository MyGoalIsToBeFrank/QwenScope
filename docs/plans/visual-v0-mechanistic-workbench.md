# visual_v0 Mechanistic Workbench Upgrade

## Product direction

Upgrade the current token animation into the foundation of a mechanistic
interpretability workbench. The interface must distinguish observation,
comparison, intervention, and causal evidence instead of treating brightness
as a universal importance signal.

## This implementation

### 1. Repository boundary

```text
visual_v0/
├─ backend/
│  ├─ app.py          # FastAPI composition and static mounting
│  ├─ schemas.py      # API contracts
│  ├─ inference.py    # deterministic token generation and SSE events
│  ├─ runs.py         # reproducible run records and replay
│  ├─ runtime.py      # shared model runtime
│  └─ tracer.py       # hooks, activation summaries and weights
└─ frontend/
   ├─ index.html
   ├─ styles.css
   └─ app.js
```

The backend exposes JSON/SSE only. The frontend has no direct model knowledge.

### 2. Network computation graph

Each selected `layer × token` renders a zoomable canvas graph:

```text
Residual Pre
  ├─ RMSNorm → Q → RoPE ─┐
  │           K → RoPE ──┼─ QK score → Softmax → Attention pattern
  │           V ─────────┘                    → OV write
  └────────────────────────────────────────────→ Residual Mid
                                                   │
                                                   └─ RMSNorm
                                                      ├─ Gate → SiLU
                                                      ├─ Up
                                                      └─ multiply → Down → MLP write
                                                                  ↓
                                                            Residual Post
```

Nodes are clickable. Edge width encodes write magnitude, node fill encodes
activation scale, outline flash encodes a new update, and causal state remains
a separate marker. Pan, zoom, fit, compact and detailed layouts are supported.

### 3. Trace data

Compact tracing records residual pre/mid/post, attention output and MLP output.
Detailed tracing additionally records input/post-attention RMSNorm, Q/K/V/O,
gate/up/down projections and token-level prefill series. KV cache metadata is
emitted separately for prefill and each decode step.

The graph exposes real captured values only. QK attention matrices, per-head
OV decomposition, CLT/SAE and J-Lens are capability-gated until their required
backend implementation/model artifacts exist.

### 4. Reproducible runs and replay

Every run records:

- run ID, timestamps, model path and architecture;
- model revision fingerprint and tokenizer/Transformers versions;
- prompt text and token IDs;
- dtype, attention backend, quantization status and CUDA device;
- temperature, top-p, max tokens and seed;
- prefill/decode KV cache sizes;
- emitted token IDs, candidate probabilities and trace events;
- intervention list and visualizer version.

Runs are kept in a bounded in-memory store in `visual_v0`. Replay returns the
original recorded event stream without recomputation. Persistence/export is a
later research-mode milestone.

## Next milestones

1. Dual clean/counterfactual runs with standardized layer deltas.
2. Residual/attention/MLP patching and causal metrics.
3. Batch concept × template experiments and durable run storage.
4. Qwen CLT/Circuit Tracer plugin with unexplained-error nodes.
5. J-Lens/J-Space plugin and reusable semantic-interface experiments.

