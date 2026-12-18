# Model definition copied from the gpt-reimplementation notebook, minus training.
# Keep this in sync with the notebook if you change the architecture.

import torch
import torch.nn as nn
import torch.nn.functional as F

# hyperparameters (must match the run that produced model.pt)
block_size = 256
d_model = 384
num_heads = 6
n_layers = 6
d_ff = 4 * d_model

# tokenizer: built from input.txt exactly as in the notebook
with open('input.txt', 'r', encoding='utf-8') as file:
    file_content = file.read()

sorted_chars = sorted(set(file_content))
vocab_size = len(sorted_chars)
stoi = {c: i for i, c in enumerate(sorted_chars)}
itos = {i: c for i, c in enumerate(sorted_chars)}
encoder = lambda s: [stoi[c] for c in s]
decoder = lambda l: ''.join(itos[i] for i in l)


class Head(nn.Module):
    def __init__(self, d_model, d_k, d_v):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_k, bias=False)
        self.W_K = nn.Linear(d_model, d_k, bias=False)
        self.W_V = nn.Linear(d_model, d_v, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        Q, K, V = self.W_Q(x), self.W_K(x), self.W_V(x)
        scores = Q @ K.transpose(-2, -1) / (Q.shape[-1] ** 0.5)
        T = scores.shape[-1]
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # type: ignore
        weights = F.softmax(scores, dim=-1)
        self.attn = weights.detach()  # (B, T, T) attention pattern
        return weights @ V


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        d_k = d_model // num_heads
        self.heads = nn.ModuleList([Head(d_model, d_k, d_k) for _ in range(num_heads)])
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))


class Block(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward_network = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward_network(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, block_size, num_heads, n_layers, d_ff):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.blocks = nn.Sequential(*[Block(d_model, num_heads, d_ff) for _ in range(n_layers)])
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding(idx) + self.position_embedding(torch.arange(T, device=idx.device))
        x = self.ln_final(self.blocks(x))
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss
