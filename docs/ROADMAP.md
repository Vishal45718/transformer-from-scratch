# Transformer from Scratch: A Hands-on Walkthrough

A practical, step-by-step guide to understanding and implementing the Transformer architecture using PyTorch.

Companion to transformer_from_scratch.py and the research paper Attention Is All You Need (2017).

Date: 31 December 2026
Framework: PyTorch
Model: Encoder–Decoder Transformer
Task: Sequence Copying
Implementation: From scratch

## Overview

This tutorial builds a Transformer architecture from the ground up, explaining the mathematics, implementation, tensor shapes, and reasoning behind every major component.

The accompanying Python script achieves 100.0% exact-match accuracy on 1,000 unseen sequences after 4 epochs, taking approximately 80 seconds on one CPU core.

## Requirements
Python 3.9+
PyTorch
No additional dependencies

Run the implementation:

```bash
python transformer_from_scratch.py
```

## Tensor Shape Notation

Throughout this tutorial, the following symbols are used:

| Symbol | Meaning | Value |
| --- | --- | --- |
| B | Batch size | Variable |
| S | Source sequence length | Variable |
| T | Target sequence length | Variable |
| D | Model dimension | 64 |
| H | Number of attention heads | 4 |
| K | Dimension per attention head (D/H) | 16 |
| V | Vocabulary size | 13 |
| d_ff | Feed-forward hidden dimension | 128 |


Unless otherwise specified, tensor shapes follow the convention:

```text
(batch_size, sequence_length, features)
```

## 0. Roadmap and Transformer Architecture
### 0.1 What Are We Building?

We will construct a complete Transformer in the following order:

Positional Encoding
Scaled Dot-Product Attention
Multi-Head Attention
Feed-Forward Network
Residual Connections and Layer Normalization
Transformer Encoder
Transformer Decoder
Attention Masks
Dataset and Data Loading
Training and Optimization
Autoregressive Inference
Attention Visualization and Debugging

By the end, you will understand how all these components work together.

### 0.2 Why Do We Need Transformers?

Before Transformers, sequence-processing models commonly used Recurrent Neural Networks (RNNs).

An RNN processes a sequence one token at a time:

ht=f(ht−1,xt)

Where:

ht is the hidden state at time step t.
ht−1 is the previous hidden state.
xt is the current input.
f is the recurrent transformation.

This approach has three important limitations.

Problem 1: Sequential Computation

An RNN must process tokens sequentially.

The computation of the current hidden state depends on the previous state.

Therefore, sequence positions cannot be processed independently in parallel.

Problem 2: Long-Term Dependencies

Information from a distant token must travel through multiple recurrent steps.

During this process, gradients can become extremely small or large.

This creates the vanishing and exploding gradient problems.

LSTM networks help reduce these problems using gates, but they still retain sequential computation.

Problem 3: Fixed-Length Context

In a basic encoder-decoder RNN, the entire input sequence is compressed into one fixed-size context vector.

This can become a bottleneck when processing long sequences.

Attention was introduced to address this limitation.

### 0.3 The Transformer Solution

The Transformer removes recurrence entirely.

Instead of processing tokens one after another, it uses attention to allow every position to gather information from other positions.

The main advantage is parallel computation across sequence positions.

However, standard self-attention has a computational cost of:

O(n2)

with respect to sequence length n.

This is because every token can attend to every other token.

### 0.4 Encoder–Decoder Architecture

The original Transformer contains two major components:

Encoder: Processes the input sequence and produces contextual representations.
Decoder: Generates the output sequence using previously generated tokens and encoder representations.

The encoder output is commonly called memory.

#### Architecture Diagram
```text
                  SOURCE INPUT
                   IDs (B, S)
                       |
                       v
              Token Embedding
                       |
                  Scale by √D
                       |
              Positional Encoding
                       |
                       v
             +-------------------+
             |   ENCODER BLOCK   |
             |                   |
             | Self-Attention    |
             |                   |
             | Add & Norm        |
             |                   |
             | Feed-Forward      |
             |                   |
             | Add & Norm        |
             +-------------------+
                       |
                  Repeat x2
                       |
                       v
               ENCODER MEMORY
                  (B, S, D)
                       |
                       |
                       v
                  CROSS-ATTENTION
                       ^
                       |
                  +----------------------+
                  |    DECODER BLOCK     |
                  |                      |
                  | Masked Self-Attention|
                  |                      |
                  | Add & Norm           |
                  |                      |
                  | Cross-Attention      |
                  |                      |
                  | Add & Norm           |
                  |                      |
                  | Feed-Forward         |
                  |                      |
                  | Add & Norm           |
                  +----------------------+
                       ^
                       |
                TARGET INPUT (B, T)
                       |
                Token Embedding
                       |
                   Scale by √D
                       |
                Positional Encoding
                       |
                  Repeat x2
                       |
                       v
                 Linear Layer
                       |
                       v
                  LOGITS (B,T,V)
                       |
                    Softmax
                       |
                 OUTPUT TOKENS
```


The decoder receives the target sequence shifted right during training.

This allows it to predict the next token without accessing future target tokens.

## 1. Positional Encoding
### 1.1 Concept

Positional encoding is a vector added to each token embedding to communicate its position in a sequence.

### 1.2 Why Is It Necessary?

Attention operates on relationships between token representations.

However, attention itself does not inherently understand token order.

Consider:

```text
Sequence A: [3, 7]
Sequence B: [7, 3]
```


Without positional information, the model has no explicit representation of the difference between the first and second positions.

Positional encoding introduces this missing information.

### 1.3 Mathematical Definition

The original Transformer uses sinusoidal positional encoding.

For even dimensions:

PE(pos,2i)=sin⁡(pos⋅ωi)

For odd dimensions:

PE(pos,2i+1)=cos⁡(pos⋅ωi)

Where:

ωi=1100002i/D

Equivalently:

ωi=exp⁡(−ln⁡(10000)2iD)

Definitions:

| Symbol | Meaning |
| --- | --- |
| pos | Position of the token |
| i | Index of the sine/cosine pair |
| D | Model dimension |
| ωᵢ | Frequency associated with dimension pair i |

### 1.4 Why Sinusoidal Functions?

Sinusoidal encoding is a design choice.

The motivation is to provide position information using bounded, smooth functions with different frequencies.

The resulting properties are:

Values remain between -1 and 1.
Higher-frequency dimensions change rapidly.
Lower-frequency dimensions change slowly.
Different positions receive different positional patterns.

An additional useful property is that shifting a position by k can be expressed as a linear transformation.

For one frequency:

[sin⁡(ω(pos+k))
cos⁡(ω(pos+k))]=[cos⁡(ωk)	sin⁡(ωk)
−sin⁡(ωk)	cos⁡(ωk)][sin⁡(ωpos)
cos⁡(ωpos)]

This makes relative position information accessible to learned linear transformations.

### 1.5 Implementation
```python
pos = torch.arange(max_len).float().unsqueeze(1)

two_i = torch.arange(
    0, d_model, 2
).float()

div = torch.exp(
    -math.log(10000.0) * two_i / d_model
)

pe[:, 0::2] = torch.sin(pos * div)
pe[:, 1::2] = torch.cos(pos * div)
```

#### Understanding Each Operation

Step 1: Generate positions

```python
pos = torch.arange(max_len).float().unsqueeze(1)
```


Shape:

```text
(max_len,) -> (max_len, 1)
```


Step 2: Generate dimension indices

```python
two_i = torch.arange(0, d_model, 2).float()
```


Shape:

```text
(D/2,)
```


Step 3: Calculate frequencies

```python
div = torch.exp(
    -math.log(10000.0) * two_i / d_model
)
```


Shape:

```text
(D/2,)
```


Step 4: Calculate sine and cosine values

```python
pe[:, 0::2] = torch.sin(pos * div)
pe[:, 1::2] = torch.cos(pos * div)
```


Broadcasting combines:

```text
pos: (max_len, 1)
div: (D/2,)
```


Result:

```text
(max_len, D/2)
```


The complete positional encoding matrix has shape:

```text
(max_len, D)

Why Use register_buffer()?

In PyTorch, positional encoding is generally not a trainable parameter.

Instead, it is stored using:

python
self.register_buffer("pe", pe)
```


This ensures that:

It moves with the model between devices.
It is included in the model state.
It is not updated by the optimizer.
#### Why Multiply Embeddings by √D?

The original Transformer scales token embeddings:

Embedding(x)×D

This helps maintain an appropriate scale between token embeddings and positional encodings.

### 1.6 Tensor Shapes
```text
Token IDs:              (B, L)
Embedding:              (B, L, D)
Positional Encoding:    (L, D)
Final Representation:   (B, L, D)
```

### 1.7 Verification

For D=8, an example positional encoding matrix is:

```text
pos0  0.000  1.000  0.000  1.000  0.000  1.000  0.000  1.000
pos1  0.841  0.540  0.100  0.995  0.010  1.000  0.001  1.000
pos2  0.909 -0.416  0.199  0.980  0.020  1.000  0.002  1.000
pos3  0.141 -0.990  0.296  0.955  0.030  1.000  0.003  1.000
```


Notice how the first dimensions change quickly while the later dimensions change slowly.

## 2. Scaled Dot-Product Attention
### 2.1 Concept

Attention can be understood as a soft dictionary lookup.

It uses three components:

Query (Q): What information am I looking for?
Key (K): What information does each position advertise?
Value (V): What information should be returned?

The query is compared against all keys.

The resulting similarity scores determine how much information is collected from each value.

### 2.2 Mathematical Definition

The scaled dot-product attention equation is:

Attention(Q,K,V)=softmax(QKTdk)V

Where:

Q contains query vectors.
K contains key vectors.
V contains value vectors.
dk is the key dimension.

Suppose:

Q∈RLq×dk
K∈RLk×dk
V∈RLk×dv

Then:

QKT∈RLq×Lk

The resulting attention weights determine how values are combined.

### 2.3 Why Divide by √dₖ?

The dot product is:

q⋅k=∑i=1dkqiki

Assume that the query and key components are independent, have mean zero, and have variance one.

The variance of their dot product grows approximately with dk.

Therefore:

Var(q⋅k)=dk

Large attention scores can cause softmax to become extremely concentrated.

When softmax becomes nearly one-hot, its gradients can become very small.

Scaling by:

1dk

brings the variance of the scores approximately back to one.

#### Experimental Verification

The script measures:

| dₖ | Variance before scaling | Variance after scaling |
| --- | --- | --- |
| 4 | 4.0 | 1.00 |
| 64 | 63.7 | 1.00 |
| 512 | 504.3 | 0.99 |

### 2.4 Implementation
```python
def attention(q, k, v, mask=None):

    scores = (
        q @ k.transpose(-2, -1)
    ) / math.sqrt(q.size(-1))

    if mask is not None:
        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

    weights = F.softmax(scores, dim=-1)

    output = weights @ v

    return output, weights
```

### 2.5 Step-by-Step Explanation
Step 1: Calculate Similarity Scores
```python
scores = q @ k.transpose(-2, -1)
```


The transpose swaps the final two dimensions.

This allows the query and key matrices to perform matrix multiplication.

Step 2: Scale the Scores
```python
scores = scores / math.sqrt(q.size(-1))
```


This prevents the scores from becoming excessively large.

Step 3: Apply the Mask
```python
scores = scores.masked_fill(
    ~mask,
    float("-inf")
)
```


Disallowed positions receive negative infinity.

Since:

e−∞=0

those positions receive zero attention probability.

Step 4: Apply Softmax
```python
weights = F.softmax(scores, dim=-1)
```


Softmax converts scores into probabilities.

Each query's attention weights sum to one.

Step 5: Combine Values
```python
output = weights @ v
```


The values are combined using the attention probabilities.

### 2.6 Tensor Shapes
```text
Q:       (..., Lq, K)
K:       (..., Lk, K)

Kᵀ:      (..., K, Lk)

Q @ Kᵀ:  (..., Lq, Lk)

Weights: (..., Lq, Lk)

V:       (..., Lk, Kv)

Output:  (..., Lq, Kv)
```

### 2.7 Verification
```python
from transformer_from_scratch import *

q = torch.randn(2, 3, 4)
k = torch.randn(2, 5, 4)
v = torch.randn(2, 5, 6)

out, weights = attention(q, k, v)

print(out.shape)
print(weights.shape)
print(weights.sum(-1))
```


Expected output:

```text
torch.Size([2, 3, 6])
torch.Size([2, 3, 5])

tensor([
    [1., 1., 1.],
    [1., 1., 1.]
])
```

## 3. Multi-Head Attention
### 3.1 Concept

Multi-head attention runs multiple attention operations in parallel.

Each attention head operates in a smaller learned representation space.

The outputs are concatenated and projected back into the model dimension.

### 3.2 Why Multiple Heads?

A single attention operation produces one weighted combination of information for each query.

Multiple heads allow the model to learn different relationships simultaneously.

For example:

One head might focus on nearby tokens.
Another might identify matching tokens.
Another might capture longer-range dependencies.

These are possibilities, not fixed roles assigned to the heads.

### 3.3 Mathematical Definition

For each attention head:

headi=Attention(QWiQ,KWiK,VWiV)

The complete multi-head operation is:

MultiHead(Q,K,V)=Concat(head1,…,headH)WO

Where:

WiQ is the query projection.
WiK is the key projection.
WiV is the value projection.
WO is the output projection.

For the configuration used here:

D=64
H=4
K=D/H=16

Each head operates on 16-dimensional vectors.

### 3.4 Implementation

The core splitting operation:

```python
def split(self, x):

    B, L, _ = x.shape

    return x.view(
        B,
        L,
        self.h,
        self.k
    ).transpose(1, 2)
```


The attention projections:

```python
q = self.split(self.w_q(query))
k = self.split(self.w_k(key))
v = self.split(self.w_v(value))

out, weights = attention(q, k, v, mask)

out = out.transpose(1, 2).contiguous()

out = out.view(
    B,
    Lq,
    self.h * self.k
)

return self.w_o(out)
```

### 3.5 Understanding the Shape Transformations

Assume:

```text
B = 2
L = 5
D = 64
H = 4
K = 16
```


The transformations are:

| Operation | Shape |
| --- | --- |
| Input | (B, L, D) |
| After linear projection | (B, L, 64) |
| Split model dimension | (B, L, 4, 16) |
| Transpose | (B, 4, L, 16) |
| Attention weights | (B, 4, Lq, Lk) |
| Attention output | (B, 4, Lq, 16) |
| Transpose back | (B, Lq, 4, 16) |
| Concatenate heads | (B, Lq, 64) |
| Output projection | (B, Lq, 64) |

### 3.6 Why Use view() Followed by transpose()?

A common mistake is:

```python
x.view(B, H, L, K)
```


Although the resulting dimensions look correct, the memory layout does not represent the intended separation of tokens and heads.

The correct approach is:

```python
x.view(B, L, H, K).transpose(1, 2)
```


First divide the feature dimension into heads.

Then move the head dimension before the sequence dimension.

This allows the attention operation to process all heads in parallel.

### 3.7 Why contiguous()?

After transpose, tensor memory may no longer be contiguous.

Using:

```python
out = out.transpose(1, 2).contiguous()
```


ensures that the tensor can safely be reshaped using view().

### 3.8 Verification
```python
mha = MultiHeadAttention(64, 4)

x = torch.randn(2, 5, 64)

out = mha(x, x, x)

print(out.shape)
print(mha.last_weights.shape)
```


Expected:

```text
torch.Size([2, 5, 64])
torch.Size([2, 4, 5, 5])
```

## 4. Feed-Forward Network, Residual Connections and Layer Normalization
### 4.1 Feed-Forward Network

Attention moves information between different sequence positions.

The Feed-Forward Network (FFN) processes the representation at each position independently.

It introduces additional non-linearity and transformation capacity.

### 4.2 Mathematical Definition

The original Transformer uses a two-layer FFN:

FFN(x)=ReLU(xW1+b1)W2+b2

Where:

W1 expands the representation.
W2 projects it back to the original dimension.
b1,b2 are bias terms.

In this implementation:

```text
D = 64
d_ff = 128
```


Therefore:

```text
64 -> 128 -> 64
```

### 4.3 Implementation
```python
self.net = nn.Sequential(
    nn.Linear(d_model, d_ff),
    nn.ReLU(),
    nn.Linear(d_ff, d_model)
)
```


The same FFN is applied independently to every sequence position.

PyTorch's nn.Linear operates on the final tensor dimension.

Therefore:

```text
Input:       (B, L, 64)
Hidden:      (B, L, 128)
Output:      (B, L, 64)
```

### 4.4 Residual Connections

Residual connections add the original input to the output of a sublayer.

Mathematically:

y=x+Sublayer(x)

The Transformer also applies dropout and layer normalization:

Output=LayerNorm(x+Dropout(Sublayer(x)))

#### Why are residual connections important?

They provide a direct gradient path.
They help information survive multiple layers.
Each sublayer can learn a correction instead of reconstructing the entire representation.
### 4.5 Layer Normalization

Layer normalization normalizes the features of each token representation.

Its mathematical definition is:

LayerNorm(x)=γx−μσ2+ϵ+β

Where:

μ is the mean across features.
σ2 is the variance across features.
ϵ prevents division by zero.
γ is a learned scaling parameter.
β is a learned bias.

Unlike batch normalization, layer normalization does not depend on other examples in the batch.

### 4.6 Add & Norm Implementation
```python
return self.norm(
    x + self.drop(sub_out)
)
```


Input and sublayer output must have compatible shapes.

For example:

```text
x:       (B, L, 64)
sub_out: (B, L, 64)

Result:  (B, L, 64)
```

### 4.7 Verification
```python
ffn = FeedForward(64, 128)

x = torch.randn(2, 5, 64)

out = ffn(x)

print(out.shape)
```


Expected:

```text
torch.Size([2, 5, 64])
```

## 5. Transformer Encoder, Decoder and Attention Masks
### 5.1 Three Types of Attention

The Transformer uses three attention mechanisms.

| Attention Type | Query | Key and Value | Mask |
| --- | --- | --- | --- |
| Encoder self-attention | Source | Source | Source padding |
| Decoder masked self-attention | Target | Target | Causal and target padding |
| Cross-attention | Decoder | Encoder memory | Source padding |

### 5.2 Encoder Self-Attention

The encoder uses the source sequence as its query, key and value.

```python
x = self.an1(
    x,
    self.self_attn(x, x, x, src_mask)
)
```


Each source position can attend to other valid source positions.

Padding tokens are excluded.

### 5.3 Decoder Masked Self-Attention

The decoder uses the target sequence as its query, key and value.

However, it cannot access future positions.

```python
y = self.an1(
    y,
    self.self_attn(y, y, y, tgt_mask)
)
```

#### Why Is Causal Masking Necessary?

During training, the decoder receives the complete shifted target sequence.

Without causal masking, the decoder could access future target tokens.

That would allow it to see information it is supposed to predict.

For example:

```text
Target:       3  7  2  9
```


At the position predicting 7, the decoder must not access 2 or 9.

### 5.4 Causal Mask Mathematics

The allowed attention condition is:

allowed(i,j)=(j≤i)

Combined with padding:

allowed(i,j)=(j≤i)∧(tokenj≠PAD)

Disallowed positions receive negative infinity before softmax.

### 5.5 Cross-Attention

Cross-attention connects the decoder to encoder memory.

```python
y = self.an2(
    y,
    self.cross_attn(
        y,
        memory,
        memory,
        src_mask
    )
)
```


Here:

Query comes from the decoder.
Key comes from encoder memory.
Value comes from encoder memory.

This allows the decoder to retrieve relevant source information while generating output tokens.

### 5.6 Decoder Feed-Forward

After cross-attention:

```python
y = self.an3(y, self.ff(y))
```


The decoder now has three sublayers:

Masked self-attention.
Cross-attention.
Feed-forward network.

Each sublayer has its own residual connection and layer normalization.

### 5.7 Creating the Masks
Source Padding Mask
```python
src_mask = (
    src != PAD
)[:, None, None, :]
```


Shape:

```text
(B, 1, 1, S)

Causal Mask
python
causal = torch.ones(
    T,
    T,
    dtype=torch.bool
).tril()
```


Shape:

```text
(T, T)
```


Example:

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1

Target Mask
python
tgt_mask = (
    (tgt != PAD)[:, None, None, :]
    & causal
)
```


Shape:

```text
(B, 1, T, T)
```

### 5.8 Understanding Broadcasting

The masks are designed to broadcast across attention heads.

For example:

```text
Mask:       (B, 1, T, T)
Attention:  (B, H, T, T)
```


The singleton head dimension expands logically across all heads.

For cross-attention:

```text
Weights: (B, H, T, S)
```


Notice that the source length S and target length T do not need to be equal.

### 5.9 Full Shape Flow
```text
Source IDs:
(B, S)

Encoder memory:
(B, S, D)

Target IDs:
(B, T)

Decoder representations:
(B, T, D)

Output logits:
(B, T, V)
```

### 5.10 Verification

The script's run_checks() function verifies two important properties:

Changing a future target token does not change earlier decoder predictions.
Adding source padding does not change the valid output positions.

These tests help confirm that the masks are functioning correctly.

## 6. Training the Transformer on a Copy Task
### 6.1 The Learning Objective

We train the Transformer to copy an input sequence.

For example:

```text
Input:  [3, 7, 2, 9, 4]

Output: [3, 7, 2, 9, 4]
```


Although this is a simple task, it exercises the complete encoder-decoder architecture.

### 6.2 Dataset

The dataset contains random sequences of digits from 0 to 9.

Sequence lengths range from 3 to 10.

Special tokens:

| Token | ID | Meaning |
| --- | --- | --- |
| PAD | 10 | Padding |
| BOS | 11 | Beginning of sequence |
| EOS | 12 | End of sequence |


Vocabulary size:

V=13

The dataset contains:

40,000 training samples.
1,000 unseen test sequences.

The test sequences are excluded from training.

### 6.3 Teacher Forcing

The decoder input is shifted right.

Consider:

```text
Source:
3 7 2 9 4
```


The decoder receives:

```text
Target Input:
BOS 3 7 2 9 4
```


The expected predictions are:

```text
Target Output:
3 7 2 9 4 EOS
```


This is called teacher forcing.

During training, the decoder receives the correct previous token rather than its own previous prediction.

As a result, all target positions can be processed in one parallel forward pass.

### 6.4 Data Collation and Padding

Sequences in a batch may have different lengths.

The collate function pads them to a common length.

It constructs:

Source tensors.
Shifted target input tensors.
Target output tensors.

Padding tokens are ignored by the loss function.

### 6.5 Loss Function

The model produces raw logits:

zt∈RV

For each target position, cross-entropy measures the difference between the predicted distribution and the correct token.

The loss is:

Loss=−1N∑tlog⁡softmax(zt)[yt]

Where:

zt is the predicted logit vector.
yt is the correct target token.
N is the number of non-padding target positions.

Implementation:

```python
criterion = nn.CrossEntropyLoss(
    ignore_index=PAD
)
```


Important: CrossEntropyLoss applies the log-softmax operation internally.

Therefore, the model should return raw logits rather than softmax probabilities.

### 6.6 Adam Optimizer and Learning Rate Schedule

The implementation uses Adam with the learning-rate schedule from the original Transformer paper.

lr=D−0.5min⁡(step−0.5,step⋅warmup−1.5)

The schedule has two phases.

Warmup

The learning rate increases linearly during the warmup period.

Decay

After warmup, the learning rate decreases proportionally to the inverse square root of the training step.

Configuration:

```text
Model dimension: 64
Warmup steps:    400
Optimizer:       Adam
```

### 6.7 Training Loop
```python
logits = model(src, tgt_in)

loss = criterion(
    logits.reshape(-1, VOCAB),
    tgt_out.reshape(-1)
)

opt.zero_grad()

loss.backward()

torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    1.0
)

opt.step()

sched.step()

Explanation

Forward pass

python
logits = model(src, tgt_in)
```


Shape:

```text
(B, T, V)
```


Calculate loss

```python
loss = criterion(
    logits.reshape(-1, VOCAB),
    tgt_out.reshape(-1)
)
```


The tensors are reshaped to:

```text
Logits:  (B*T, V)
Targets: (B*T,)
```


Clear old gradients

```python
opt.zero_grad()
```


Calculate gradients

```python
loss.backward()
```


Clip gradients

```python
torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    1.0
)
```


Gradient clipping helps prevent excessively large gradients.

Update parameters

```python
opt.step()
```


Update learning rate

```python
sched.step()
```

### 6.8 Autoregressive Inference

During inference, the correct target sequence is unavailable.

Therefore, the decoder generates tokens one at a time.

The process:

Start with BOS.
Run the decoder.
Select the next token.
Append it to the target sequence.
Repeat until EOS is generated.

Example:

```text
Initial:
BOS

Step 1:
BOS -> 3

Step 2:
BOS 3 -> 7

Step 3:
BOS 3 7 -> 2

Step 4:
BOS 3 7 2 -> 9

Step 5:
BOS 3 7 2 9 -> 4

Step 6:
BOS 3 7 2 9 4 -> EOS
```


This is called autoregressive generation.

An early incorrect prediction can influence every subsequent prediction.

For this reason, the script evaluates complete sequences rather than individual token accuracy.

### 6.9 Experimental Results

Actual reported run:

```text
Total parameters: 169,933
Training samples: 40,000
Test samples:      1,000
Epochs:            4
Device:            CPU
```

| Epoch | Exact-Match Accuracy |
| --- | --- |
| 1 | 98.7% |
| 2 | 97.5% |
| 3 | 99.4% |
| 4 | 100.0% |


The decrease during epoch 2 is ordinary training variation.

Exact results may differ slightly depending on the machine and random seed.

Before Training
```text
Input:
[0, 8, 4, 3, 5]

Output:
[11, 11, 11, 9, 9, 9, 9, 9, 9, 9, 9]

After Training
text
Input:
[0, 8, 4, 3, 5]

Output:
[0, 8, 4, 3, 5]
```


Another example:

```text
Input:
[3, 7, 2, 9, 4]

Output:
[3, 7, 2, 9, 4]
```


The model has learned the sequence-copying task.

## 7. Attention Maps and Debugging
### 7.1 Understanding Attention Maps

Attention maps visualize how strongly one position attends to another.

Consider the cross-attention map from decoder layer 2, averaged across attention heads.

Rows represent decoder input positions.

Columns represent source tokens.

```text
          3     7     2     9     4

  <s>   1.00  0.00  0.00  0.00  0.00

    3   0.03  0.97  0.01  0.00  0.00

    7   0.01  0.13  0.84  0.01  0.00

    2   0.00  0.00  0.00  0.83  0.16

    9   0.00  0.00  0.00  0.02  0.97

    4   0.38  0.07  0.24  0.26  0.06
```

### 7.2 What Does the Diagonal Mean?

The attention pattern suggests a learned copying algorithm.

After receiving the first k source tokens as decoder input, the decoder should predict source token k+1.

Therefore, it learns to attend to the next relevant source position.

The final decoder position predicts EOS.

Since EOS does not exist in the source sequence, there is no corresponding source token to copy.

This explains why the final attention row is more distributed.

### 7.3 Understanding the Causal Mask

The decoder's masked self-attention should contain zeros above the diagonal.

For example:

```text
1.0  0.0  0.0  0.0
0.4  0.6  0.0  0.0
0.2  0.3  0.5  0.0
0.1  0.2  0.3  0.4
```


Future positions cannot receive attention.

### 7.4 Important Limitation of Attention Maps

Attention weights show where information is retrieved.

However, they do not completely explain the model's output.

The final prediction is also influenced by:

Value projections.
Residual connections.
Feed-forward networks.
Layer normalization.
Output projections.

Therefore, attention visualization should be treated as a debugging and interpretation tool, not a complete explanation of model behavior.

### 7.5 Debugging Shape Errors

Shape mismatches are among the most common problems when implementing Transformers.

Use the following practices.

## 1. Print Shapes
```python
print(x.shape)
```


Print shapes before and after:

view()
transpose()
Matrix multiplication
Concatenation
## 2. Use Different Dimensions

Test with:

```text
B = 2
S = 5
T = 7
D = 64
H = 4
```


Using different source and target lengths makes swapped dimensions easier to identify.

## 3. Check Matrix Multiplication

For:

```python
a @ b
```


The last dimension of a must match the second-to-last dimension of b.

## 4. Check Mask Shapes

Print:

```python
print(mask.shape)
```


Compare the mask against:

```text
(B, H, Lq, Lk)
```


Remember that broadcasting aligns dimensions from the right.

### 7.6 Common Problems and Solutions
| Symptom | Likely Cause |
| --- | --- |
| view() raises a stride error | Missing .contiguous() after transpose |
| Training loss approaches zero, but inference fails | Missing causal mask or incorrectly shifted target |
| NaN loss | Entire attention row contains negative infinity |
| Correct tokens but incorrect order | Missing positional encoding |
| Different results across repeated calls | Model is still in training mode with dropout |
| Loss remains high | Incorrect learning rate or missing zero_grad() |

Important: NaN Attention Scores

If an attention row contains only negative infinity:

softmax(−∞,…,−∞)

the result is undefined and can produce NaNs.

Make sure every query position that participates in the computation has at least one valid key.

Important: model.eval()

During evaluation:

```python
model.eval()
```


This disables dropout behavior.

For inference, use:

```python
with torch.no_grad():
    output = model(src, tgt)
```


This prevents unnecessary gradient tracking.

### 7.7 Overfitting One Batch

When debugging a new model, first try to overfit a single training batch.

The model should be able to drive the loss close to zero.

If it cannot, investigate:

Mask construction.
Target shifting.
Tensor dimensions.
Learning rate.
Gradient updates.

This is a useful way to separate implementation problems from generalization problems.

## 8. Putting Everything Together
### 8.1 Complete Forward Pass

Let's summarize the complete data flow.

Step 1: Source Embedding

Source token IDs:

```text
(B, S)
```


They are converted into embeddings:

```text
(B, S, D)
```


The embeddings are scaled and positional encoding is added.

Step 2: Encoder Processing

Each encoder block performs:

Self-attention.
Residual connection and layer normalization.
Feed-forward transformation.
Residual connection and layer normalization.

The final encoder output becomes memory:

```text
(B, S, D)

Step 3: Target Embedding
```

The shifted target sequence is embedded:

```text
(B, T)
```


After embedding and positional encoding:

```text
(B, T, D)

Step 4: Decoder Processing
```

Each decoder block performs:

Masked self-attention.
Residual connection and layer normalization.
Cross-attention with encoder memory.
Residual connection and layer normalization.
Feed-forward transformation.
Residual connection and layer normalization.
Step 5: Output Projection

A final linear layer projects the decoder representation into vocabulary space.

```text
(B, T, D)
      |
      v
Linear(D, V)
      |
      v
(B, T, V)
```


Each position produces a score for every vocabulary token.

Position t predicts the token following the first t+1 decoder input tokens.

### 8.2 Comparison with the Original Transformer

The implementation is intentionally smaller than the base model described in the original paper.

| Configuration | Original Transformer Base | This Implementation |
| --- | --- | --- |
| Encoder layers | 6 | 2 |
| Decoder layers | 6 | 2 |
| Model dimension | 512 | 64 |
| Attention heads | 8 | 4 |
| FFN dimension | 2048 | 128 |
| Dropout | 0.1 | 0 |
| Label smoothing | 0.1 | None |
| Embedding/output weight sharing | Yes | No |
| Warmup steps | 4,000 | 400 |
| Decoding | Beam search | Greedy |


The smaller configuration makes the architecture easier to understand and faster to train.

### 8.3 Connection to GPT-Style Models

GPT-style models use a decoder-only Transformer architecture.

To understand the relationship, consider removing two components from the encoder-decoder Transformer:

Remove the encoder.
Remove cross-attention.

Keep:

Masked self-attention.
Feed-forward networks.
Residual connections.
Layer normalization.

Stack multiple decoder blocks.

The resulting architecture can process a prompt and predict the next token at each position.

Generation uses the same autoregressive principle described earlier.

Modern language models commonly introduce additional improvements, including:

Pre-Layer Normalization

Layer normalization is applied before attention and feed-forward sublayers rather than after them.

Rotary Position Embeddings (RoPE)

Rotary embeddings introduce positional information through rotations of query and key representations.

Gated Feed-Forward Networks

Architectures may use gated activations such as SwiGLU instead of the original ReLU-based FFN.

Key-Value Caching

Previously computed keys and values are cached during autoregressive generation.

This avoids recomputing attention projections for the entire generated sequence at every step.

The exact design varies between modern model families.

## 9. Three Experiments to Deepen Your Understanding

#### Understanding the implementation is important.

Experimenting with it is even more valuable.

Try the following modifications.

Experiment 1: Remove Positional Encoding

Remove the positional encoding addition.

For example, remove:

```python
+ self.pe[:L]

Questions
Can the model still learn the copy task?
Does token ordering become harder to learn?
How does the cross-attention map change?
Why does attention need positional information?
```

Predict the outcome before running the experiment.

Experiment 2: Remove the Causal Mask

Modify the target mask so that it only contains padding information.

Remove the causal component:

```python
tgt_mask = (
    tgt != PAD
)[:, None, None, :]

Questions
Does training loss decrease faster?
Does the model still perform correctly during autoregressive inference?
Why might training accuracy and inference accuracy differ?
What information can the decoder access during training that it should not have?

Important: Skip the causality check in run_checks() for this experiment because the experiment deliberately violates causal masking.

Experiment 3: Test Longer Sequences
```

Train the model on sequence lengths between 3 and 10.

Then evaluate on sequences between 11 and 20.

Increase the decoding limit using the appropriate max_new parameter.

Questions
Can the model generalize to longer sequences?
Does sinusoidal positional encoding help?
Where does performance begin to degrade?
Is the model learning a general copying algorithm or memorizing sequence patterns?

This experiment explores one of the motivations behind sinusoidal positional encoding: supporting positions beyond those encountered during training.

## 10. Final Self-Test

Before considering the implementation complete, try answering the following questions without looking at the code.

Conceptual Questions
#### Why do Transformers need positional encoding?
#### Why is the attention score divided by the square root of the key dimension?
What is the difference between query, key and value?
#### Why do we use multiple attention heads?
What is the purpose of the feed-forward network?
#### Why are residual connections important?
What does layer normalization do?
What is the difference between self-attention and cross-attention?
#### Why does the decoder need a causal mask?
What is teacher forcing?
#### Why is autoregressive inference sequential?
#### Why does the model return logits instead of softmax probabilities?
Implementation Questions
What happens to tensor shapes when splitting attention heads?
#### Why do we use transpose() after view()?
#### Why is .contiguous() sometimes necessary?
How does broadcasting work in attention masks?
#### Why can source and target sequence lengths be different?
#### Why do we ignore PAD tokens in the loss?
What is the difference between model.train() and model.eval()?
#### Why does removing causal masking create information leakage?
Practical Challenge

Try implementing the following two components from memory:

Scaled dot-product attention.
Multi-head attention.

Then annotate every tensor shape.

If you can implement these components independently and explain how the two main attention masks work, you have understood the central mechanics of the Transformer.

Conclusion

You have now built a complete encoder-decoder Transformer from scratch.

The implementation demonstrates how a relatively small collection of mathematical operations combines to create a powerful sequence-processing architecture.

The essential components are:

| Component | Primary Responsibility |
| --- | --- |
| Positional Encoding | Provides sequence-order information |
| Self-Attention | Exchanges information between positions |
| Multi-Head Attention | Learns multiple relationships in parallel |
| Feed-Forward Network | Processes individual token representations |
| Residual Connections | Preserve information and improve gradient flow |
| Layer Normalization | Stabilizes representations |
| Encoder | Builds contextual source representations |
| Decoder | Generates target representations |
| Attention Masks | Control which positions can be accessed |
| Training Loop | Optimizes the model |
| Autoregressive Inference | Generates output tokens sequentially |


The most important idea to remember is:

Attention determines what information a token should retrieve. The feed-forward network transforms that information. Positional encoding tells the model where tokens belong, and masking controls what information they are allowed to access.

Together, these components form the foundation of the original Transformer architecture and many modern large language models.

References
Vaswani et al. (2017). Attention Is All You Need.
PyTorch Official Documentation.
PyTorch Transformer Documentation.

Companion implementation: transformer_from_scratch.py

Run:

```bash
python transformer_from_scratch.py
```


Dependency:

```bash
pip install torch
```

