# Summarizes what each attention head does on a passage, so you know which heads to inspect in attn.html.
# Run: python head_summary.py

import torch

from model import GPT, vocab_size, d_model, block_size, num_heads, n_layers, d_ff, encoder, file_content

model = GPT(vocab_size, d_model, block_size, num_heads, n_layers, d_ff)
model.load_state_dict(torch.load("model-2.pt", map_location="cpu"))
model.eval()

# Same passage as attn_viz.py
start = int(0.9 * len(file_content)) + 1000
text = file_content[start : start + 250]

idx = torch.tensor([encoder(text)])
with torch.no_grad():
    model(idx)

T = idx.shape[1]
i = torch.arange(T).unsqueeze(1)                 # destination position
j = torch.arange(T).unsqueeze(0)                 # source position
dist = i - j                                     # how far back the source is

chars = list(text)
is_newline = torch.tensor([c == "\n" for c in chars], dtype=torch.float)
is_space = torch.tensor([c == " " for c in chars], dtype=torch.float)
rows = slice(30, T)                              # skip early positions with little history

def mass(a, mask):
    """Average attention per destination that lands on sources where mask is True."""
    return (a * mask).sum(-1)[rows].mean().item()

cols = ["self", "prev", "local", "far", "newline", "space", "peak"]
print(f"{'button':>6} {'head':>5} " + " ".join(f"{c:>7}" for c in cols) + "  type")
for L, blk in enumerate(model.blocks):
    for H, h in enumerate(blk.attention.heads):
        a = h.attn[0]
        s = {
            "self": mass(a, dist == 0),
            "prev": mass(a, dist == 1),
            "local": mass(a, (dist >= 1) & (dist <= 5)),
            "far": mass(a, dist > 20),
            "newline": mass(a, is_newline.unsqueeze(0).expand(T, T)),
            "space": mass(a, is_space.unsqueeze(0).expand(T, T)),
            "peak": a.max(-1).values[rows].mean().item(),   # how sharp: 1 = one source, ~0.01 = spread evenly
        }
        # rough label by the dominant pattern
        if s["peak"] < 0.15:
            kind = "broad (averages over many chars)"
        elif s["prev"] > 0.5:
            kind = "previous-token"
        elif s["self"] > 0.5:
            kind = "self"
        elif s["local"] > 0.6:
            kind = "local window"
        elif s["newline"] > 0.4:
            kind = "newline / line-start"
        elif s["space"] > 0.4:
            kind = "word boundary"
        elif s["far"] > 0.5:
            kind = "long-range  <- check for name lookback"
        else:
            kind = "mixed / broad"
        print(f"{L*num_heads + H:>6} {f'{L}:{H}':>5} " +
              " ".join(f"{v:7.2f}" for v in s.values()) + f"  {kind}")

