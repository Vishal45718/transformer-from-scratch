"""Transformer from scratch ("Attention Is All You Need", 2017) on a copy task.

Run:  python transformer_from_scratch.py          (CPU, a few minutes at most)

Shape letters: B=batch, S=source length, T=target length, D=d_model,
               H=number of heads, K=D//H (size per head), V=vocab size
"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PAD, BOS, EOS = 10, 11, 12      # ids 0..9 are the data symbols
VOCAB = 13
MIN_LEN, MAX_LEN = 3, 10


# 1. Positional encoding ------------------------------------------------------
def sinusoidal_encoding(max_len, d_model):
    """PE[pos, 2i] = sin(pos / 10000^(2i/D)),  PE[pos, 2i+1] = cos(same)."""
    pos = torch.arange(max_len).float().unsqueeze(1)                  # (max_len, 1)
    two_i = torch.arange(0, d_model, 2).float()                       # (D/2,)
    div = torch.exp(-math.log(10000.0) * two_i / d_model)             # (D/2,)
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)                                # even columns
    pe[:, 1::2] = torch.cos(pos * div)                                # odd columns
    return pe                                                         # (max_len, D)


class InputLayer(nn.Module):
    """token ids (B, L) -> embeddings * sqrt(D) + position (B, L, D)."""
    def __init__(self, vocab, d_model, dropout, max_len=64):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)
        self.drop = nn.Dropout(dropout)
        self.d_model = d_model
        # A buffer moves with .to(device) and is saved, but is never trained.
        self.register_buffer("pe", sinusoidal_encoding(max_len, d_model))

    def forward(self, ids):
        x = self.embed(ids) * math.sqrt(self.d_model)                 # (B, L, D)
        return self.drop(x + self.pe[: ids.size(1)])                  # (L, D) broadcasts over B


# 2. Scaled dot-product attention ---------------------------------------------
def attention(q, k, v, mask=None):
    """softmax(q k^T / sqrt(d_k)) v.

    q: (..., Lq, K)   k: (..., Lk, K)   v: (..., Lk, Kv)
    mask: broadcastable to (..., Lq, Lk); True means "may attend".
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))          # (..., Lq, Lk)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))             # before softmax!
    weights = F.softmax(scores, dim=-1)                               # each row sums to 1
    return weights @ v, weights                                       # (..., Lq, Kv)


# 3. Multi-head attention ------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.k = n_heads, d_model // n_heads
        # One D->D layer holds all H per-head D->K projections side by side.
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.last_weights = None                                      # for inspection

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.k).transpose(1, 2)           # (B, H, L, K)

    def forward(self, query, key, value, mask=None):
        q = self.split(self.w_q(query))                               # (B, H, Lq, K)
        k = self.split(self.w_k(key))                                 # (B, H, Lk, K)
        v = self.split(self.w_v(value))                               # (B, H, Lk, K)
        out, weights = attention(q, k, v, mask)                       # (B, H, Lq, K)
        self.last_weights = weights.detach()                          # (B, H, Lq, Lk)
        B, _, Lq, _ = out.shape
        # transpose leaves memory non-contiguous, so call contiguous() before view.
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.h * self.k)  # (B, Lq, D)
        return self.w_o(out)


# 4. Feed-forward, residual + layer norm ---------------------------------------
class FeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2, applied to each position separately."""
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))

    def forward(self, x):                                             # (B, L, D)
        return self.net(x)                                            # (B, L, D)


class AddNorm(nn.Module):
    """LayerNorm(x + Dropout(sublayer_output)), the paper's post-norm form."""
    def __init__(self, d_model, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, sub_out):
        return self.norm(x + self.drop(sub_out))


# 5. Encoder, decoder, full model ----------------------------------------------
class EncoderBlock(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.self_attn = MultiHeadAttention(d, h)
        self.ff = FeedForward(d, d_ff)
        self.an1, self.an2 = AddNorm(d, p), AddNorm(d, p)

    def forward(self, x, src_mask):
        x = self.an1(x, self.self_attn(x, x, x, src_mask))
        return self.an2(x, self.ff(x))                                # (B, S, D)


class DecoderBlock(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.self_attn = MultiHeadAttention(d, h)
        self.cross_attn = MultiHeadAttention(d, h)
        self.ff = FeedForward(d, d_ff)
        self.an1, self.an2, self.an3 = AddNorm(d, p), AddNorm(d, p), AddNorm(d, p)

    def forward(self, y, memory, tgt_mask, src_mask):
        y = self.an1(y, self.self_attn(y, y, y, tgt_mask))            # masked self-attention
        y = self.an2(y, self.cross_attn(y, memory, memory, src_mask)) # Q=decoder, K,V=encoder
        return self.an3(y, self.ff(y))                                # (B, T, D)


class Transformer(nn.Module):
    def __init__(self, vocab=VOCAB, d_model=64, n_heads=4, d_ff=128, n_layers=2, dropout=0.0):
        super().__init__()
        self.src_in = InputLayer(vocab, d_model, dropout)
        self.tgt_in = InputLayer(vocab, d_model, dropout)
        self.encoder = nn.ModuleList(
            EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.decoder = nn.ModuleList(
            DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.out = nn.Linear(d_model, vocab)

    @staticmethod
    def make_src_mask(src):
        return (src != PAD)[:, None, None, :]                         # (B, 1, 1, S)

    @staticmethod
    def make_tgt_mask(tgt):
        T = tgt.size(1)
        causal = torch.ones(T, T, dtype=torch.bool, device=tgt.device).tril()  # (T, T)
        not_pad = (tgt != PAD)[:, None, None, :]                      # (B, 1, 1, T)
        return not_pad & causal                                       # (B, 1, T, T)

    def encode(self, src, src_mask):
        x = self.src_in(src)
        for block in self.encoder:
            x = block(x, src_mask)
        return x                                                      # (B, S, D)

    def decode(self, tgt, memory, src_mask):
        y = self.tgt_in(tgt)
        tgt_mask = self.make_tgt_mask(tgt)
        for block in self.decoder:
            y = block(y, memory, tgt_mask, src_mask)
        return self.out(y)                                            # (B, T, V) logits

    def forward(self, src, tgt):
        src_mask = self.make_src_mask(src)
        return self.decode(tgt, self.encode(src, src_mask), src_mask)


# 6. Data -----------------------------------------------------------------------
def random_sequence(rng):
    return tuple(rng.randrange(10) for _ in range(rng.randint(MIN_LEN, MAX_LEN)))


def make_splits(n_train, n_test, seed=0):
    """Test sequences are guaranteed never to appear in the training set."""
    rng = random.Random(seed)
    test = set()
    while len(test) < n_test:
        test.add(random_sequence(rng))
    train = []
    while len(train) < n_train:
        s = random_sequence(rng)
        if s not in test:
            train.append(s)
    return train, sorted(test, key=lambda s: rng.random())


class CopyDataset(Dataset):
    def __init__(self, seqs):
        self.seqs = seqs

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        return self.seqs[i]


def collate(seqs):
    """src = x + PAD;  tgt_in = BOS + x;  tgt_out = x + EOS  (all padded)."""
    L = max(len(s) for s in seqs)
    src = torch.tensor([list(s) + [PAD] * (L - len(s)) for s in seqs])
    tgt_in = torch.tensor([[BOS] + list(s) + [PAD] * (L - len(s)) for s in seqs])
    tgt_out = torch.tensor([list(s) + [EOS] + [PAD] * (L - len(s)) for s in seqs])
    return src, tgt_in, tgt_out


# 7. Inference and evaluation -----------------------------------------------------
@torch.no_grad()
def greedy_decode(model, src, max_new=MAX_LEN + 1):
    """Autoregressive inference: feed the model its OWN previous outputs."""
    model.eval()
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)                              # encode once
    ys = torch.full((src.size(0), 1), BOS, dtype=torch.long)
    done = torch.zeros(src.size(0), dtype=torch.bool)
    for _ in range(max_new):
        next_id = model.decode(ys, memory, src_mask)[:, -1].argmax(-1)  # (B,)
        next_id = next_id.masked_fill(done, PAD)
        ys = torch.cat([ys, next_id[:, None]], dim=1)
        done |= next_id == EOS
        if done.all():
            break
    return ys[:, 1:]                                                  # drop BOS


def trim(ids):
    out = []
    for t in ids:
        if t in (EOS, PAD):
            break
        out.append(t)
    return out


def exact_accuracy(model, seqs):
    correct = 0
    for i in range(0, len(seqs), 200):
        batch = seqs[i:i + 200]
        preds = greedy_decode(model, collate(batch)[0]).tolist()
        correct += sum(trim(p) == list(s) for p, s in zip(preds, batch))
    return correct / len(seqs)


def show_samples(model, seqs):
    for s in seqs:
        pred = trim(greedy_decode(model, collate([s])[0])[0].tolist())
        print(f"  input  {list(s)}\n  output {pred}  {'OK' if pred == list(s) else 'WRONG'}")


def show_heatmap(weights, row_labels, col_labels):
    names = {BOS: "<s>", EOS: "</s>"}
    print("      " + "".join(f"{names.get(c, c):>5}" for c in col_labels))
    for label, row in zip(row_labels, weights.tolist()):
        print(f"{str(names.get(label, label)):>5} " + "".join(f"{w:5.2f}" for w in row))


# 8. Sanity checks --------------------------------------------------------------------
def run_checks():
    torch.manual_seed(0)
    pe = sinusoidal_encoding(4, 8)
    print("Positional encoding (4 positions, D=8):\n", pe.numpy().round(3))

    q, k, v = torch.randn(2, 3, 4), torch.randn(2, 5, 4), torch.randn(2, 5, 6)
    out, w = attention(q, k, v)
    assert out.shape == (2, 3, 6) and w.shape == (2, 3, 5)
    assert torch.allclose(w.sum(-1), torch.ones(2, 3))

    for d_k in (4, 64, 512):
        a, b = torch.randn(20000, d_k), torch.randn(20000, d_k)
        dots = (a * b).sum(-1)
        print(f"d_k={d_k:3d}: var(q.k)={dots.var().item():7.1f}  "
              f"after /sqrt(d_k)={(dots / math.sqrt(d_k)).var().item():.2f}")

    x = torch.randn(2, 5, 64)
    mha = MultiHeadAttention(64, 4)
    assert mha(x, x, x).shape == (2, 5, 64) and mha.last_weights.shape == (2, 4, 5, 5)

    # Changing a future target token must not change earlier predictions.
    model = Transformer().eval()
    src = torch.tensor([[1, 2, 3, 4]])
    t1 = torch.tensor([[BOS, 1, 2, 3]])
    t2 = torch.tensor([[BOS, 1, 2, 9]])
    with torch.no_grad():
        o1, o2 = model(src, t1), model(src, t2)
        assert o1.shape == (1, 4, VOCAB)
        assert torch.allclose(o1[:, :3], o2[:, :3]), "causal mask leaks the future"
        # Padding the source must not change the result.
        padded = torch.tensor([[1, 2, 3, 4, PAD, PAD]])
        assert torch.allclose(o1, model(padded, t1), atol=1e-5), "padding mask leaks"
    print("All shape and mask checks passed.\n")


# 9. Training ---------------------------------------------------------------------------
def main():
    run_checks()
    torch.manual_seed(42)
    train_seqs, test_seqs = make_splits(n_train=40000, n_test=1000)
    loader = DataLoader(CopyDataset(train_seqs), batch_size=64, shuffle=True, collate_fn=collate)

    model = Transformer()
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    samples = test_seqs[:3]
    print("\nBEFORE training:")
    show_samples(model, samples)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD)   # takes raw logits, skips padding
    d_model, warmup = 64, 400
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    # Paper eq. 3, with a shorter warmup. Base lr=1.0, so this value IS the lr.
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda n: d_model ** -0.5 * min((n + 1) ** -0.5, (n + 1) * warmup ** -1.5))

    step = 0
    print()
    for epoch in range(1, 9):
        model.train()
        for src, tgt_in, tgt_out in loader:
            logits = model(src, tgt_in)                               # teacher forcing
            loss = criterion(logits.reshape(-1, VOCAB), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 250 == 0:
                print(f"epoch {epoch}  step {step:5d}  loss {loss.item():.4f}")
        acc = exact_accuracy(model, test_seqs)
        print(f"== epoch {epoch}: exact-match accuracy on unseen sequences {acc:.1%}")
        if acc >= 0.999:
            break

    print("\nAFTER training:")
    show_samples(model, samples)
    print("  The example from the brief:")
    show_samples(model, [(3, 7, 2, 9, 4)])

    # Attention maps for one example, using teacher forcing on the true target.
    src, tgt_in, _ = collate([(3, 7, 2, 9, 4)])
    model.eval()
    with torch.no_grad():
        model(src, tgt_in)
    for n, block in enumerate(model.decoder, 1):
        print(f"\nDecoder layer {n} cross-attention, mean of heads "
              "(rows: decoder input, columns: source):")
        show_heatmap(block.cross_attn.last_weights[0].mean(0), tgt_in[0].tolist(), src[0].tolist())
    print("\nDecoder layer 1 masked self-attention, head 0 (upper triangle is zero):")
    show_heatmap(model.decoder[0].self_attn.last_weights[0, 0],
                 tgt_in[0].tolist(), tgt_in[0].tolist())


if __name__ == "__main__":
    main()
