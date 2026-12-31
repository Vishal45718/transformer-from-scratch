# Project Audit: Transformer from Scratch

## 1. Existing Implementation

The project consists of:
- `transformer_from_scratch.py` (366 lines): A self-contained PyTorch implementation of an Encoder–Decoder Transformer trained on a synthetic sequence-copying task (`VOCAB = 13`, `PAD = 10`, `BOS = 11`, `EOS = 12`, data tokens `0..9`, sequence lengths `3..10`).
- `Roadmap.md`: A companion walkthrough document explaining the architecture, mathematics, tensor shapes, and debugging.

### Baseline Execution Status
- **Syntax check**: `python3 -m py_compile transformer_from_scratch.py` passed with exit code `0`.
- **Runtime check**: Running `python3 transformer_from_scratch.py` failed immediately with:
  ```
  ModuleNotFoundError: No module named 'torch'
  ```
  PyTorch (`torch`), `pip`, and `python3.14-venv` are not installed in the current environment, so live baseline training metrics could not be recorded.

---

## 2. Verified Working Components (by Code Inspection)

1. **Positional Encoding (`sinusoidal_encoding`, `InputLayer`)**
   - Correctly implements sinusoidal positional encoding:
     $$\text{PE}(\text{pos}, 2i) = \sin(\text{pos} \cdot 10000^{-2i/D}), \quad \text{PE}(\text{pos}, 2i+1) = \cos(\text{pos} \cdot 10000^{-2i/D})$$
   - Registered as a non-trainable buffer (`register_buffer("pe", ...)`), so it moves with `.to(device)` and is excluded from optimizer updates.
   - Token embeddings are initialized with $\mathcal{N}(0, D^{-1/2})$ and scaled by $\sqrt{D}$ before adding positional encoding.

2. **Scaled Dot-Product Attention (`attention`)**
   - Computes $\text{softmax}(QK^T / \sqrt{d_k}) V$ with `q.size(-1)` as $d_k$.
   - Applies `scores.masked_fill(~mask, float("-inf"))` prior to `F.softmax(scores, dim=-1)`.

3. **Multi-Head Attention (`MultiHeadAttention`)**
   - Projects `query`, `key`, `value` via `nn.Linear(d_model, d_model)` and splits into `(B, H, L, K)` where $K = D / H$.
   - Calls `transpose(1, 2).contiguous().view(B, Lq, self.h * self.k)` before `self.w_o`.
   - Stores `self.last_weights = weights.detach()` for attention visualization.

4. **Feed-Forward & Residual/Norm (`FeedForward`, `AddNorm`)**
   - `FeedForward`: 2-layer MLP (`d_model -> d_ff -> d_model`) with `ReLU`.
   - `AddNorm`: Post-LN formulation `LayerNorm(x + Dropout(sub_out))`, matching the 2017 paper.

5. **Encoder, Decoder, and Masks (`EncoderBlock`, `DecoderBlock`, `Transformer`)**
   - `make_src_mask(src)`: `(src != PAD)[:, None, None, :]` -> `(B, 1, 1, S)`, broadcasting cleanly to `(B, H, Lq, S)`.
   - `make_tgt_mask(tgt)`: Combines `(tgt != PAD)[:, None, None, :]` with `torch.ones(T, T, dtype=torch.bool).tril()` -> `(B, 1, T, T)`.
   - `DecoderBlock` applies masked self-attention (`tgt_mask`), cross-attention (`Q=decoder, K/V=encoder, src_mask`), and `FeedForward`.

6. **Training Loop, Teacher Forcing, Loss, and Scheduler (`main`)**
   - `collate()` constructs `src = x + PAD`, `tgt_in = BOS + x`, `tgt_out = x + EOS`.
   - Uses `nn.CrossEntropyLoss(ignore_index=PAD)` on flattened `(B*T, V)` logits.
   - Uses `Adam(lr=1.0, betas=(0.9, 0.98), eps=1e-9)` with Noam-style `LambdaLR` (`d_model**-0.5 * min((n+1)**-0.5, (n+1) * warmup**-1.5)`).
   - Clips gradients with `clip_grad_norm_(model.parameters(), 1.0)`.

7. **Autoregressive Evaluation (`greedy_decode`, `exact_accuracy`)**
   - `greedy_decode()` genuinely performs autoregressive inference: it encodes `src` once, starts `ys` with `BOS`, and iteratively appends `model.decode(ys, memory, src_mask)[:, -1].argmax(-1)` until all sequences emit `EOS` or `max_new` is reached.

---

## 3. Issues Discovered

1. **Device Mismatch in `greedy_decode()` (Bug)**
   - Lines 230–231:
     ```python
     ys = torch.full((src.size(0), 1), BOS, dtype=torch.long)
     done = torch.zeros(src.size(0), dtype=torch.bool)
     ```
   - Neither tensor specifies `device=src.device`. Moving `model` and `src` to GPU/MPS will raise a `RuntimeError` when concatenating or masking.

2. **Potential `NaN` in `attention()` on All-Masked Rows (Numerical Stability)**
   - If a query row has all `False` entries in `mask` (e.g., an all-`PAD` source sequence), every score in that row becomes `-inf`, causing `F.softmax(scores, dim=-1)` to produce `NaN`.

3. **Hardcoded `max_len=64` in `InputLayer`**
   - `Transformer.__init__` does not accept or forward `max_len` to `InputLayer`, silently limiting sequence length to 64.

4. **Missing Attention Dropout**
   - `MultiHeadAttention` does not apply dropout to attention weights, and `Transformer` defaults `dropout=0.0`.

5. **Minor Code Structure / Efficiency**
   - `greedy_decode()` recomputes `model.decode(ys, ...)` over the entire growing prefix `ys` at every decoding step ($O(T^2)$) instead of caching K/V states.
   - `make_splits()` uses `sorted(test, key=lambda s: rng.random())` instead of `rng.shuffle(list(test))`.

---

## 4. Missing Features (vs. Paper & Production Readiness)

- **Label Smoothing**: Paper uses $\epsilon_{ls} = 0.1$; current script uses standard `CrossEntropyLoss`.
- **Weight Sharing**: Paper shares weights between source/target embeddings and the pre-softmax linear projection (`self.out`).
- **KV Caching**: Incremental decoding cache for faster autoregressive generation.
- **Beam Search**: Only greedy decoding is implemented.
- **CLI / Configurability**: No `argparse` support for hyperparameters, device selection, or running checks independently of training.

---

## 5. Recommended Implementation Order

1. **Fix `device=src.device` in `greedy_decode()`** to make inference device-agnostic.
2. **Expose `max_len` in `Transformer.__init__`** and guard `attention()` against all-masked rows.
3. **Add optional label smoothing and weight tying** (configurable flags so the baseline copy task remains unchanged).
4. **Add KV caching** to `DecoderBlock` / `greedy_decode()`.
5. **Separate `run_checks()`** into a standalone test/CLI mode and add `argparse` for training configuration.
