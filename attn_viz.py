# Attention-pattern viewer for the TinyShakespeare GPT.
# Needs model.py, model-2.pt and input.txt in this folder, and `pip install circuitsvis`.
# Run: python attn_viz.py  -> writes attn.html and opens it in your browser.

import webbrowser
from pathlib import Path

import torch
from circuitsvis.utils.render import render

from model import GPT, vocab_size, d_model, block_size, num_heads, n_layers, d_ff, encoder, itos, file_content

# Load trained weights
model = GPT(vocab_size, d_model, block_size, num_heads, n_layers, d_ff)
model.load_state_dict(torch.load("model-2.pt", map_location="cpu"))
model.eval()

# Real Shakespeare from the validation split (text the model never trained on).
# Max length is block_size = 256 characters. Change `start` to see a different passage.
start = int(0.9 * len(file_content)) + 1000
text = file_content[start : start + 250]

# Alternative: invented names, to see which heads attend back to earlier occurrences.
# text = ("ZORVAN:\nWhere is Melkith? I seek Melkith.\n\n"
#         "MELKITH:\nHere, Zorvan. What news?\n\n"
#         "ZORVAN:\nMelkith, the king hath sent for Zorvan.\n")

print(text)

# Forward pass stores each head's attention pattern in h.attn
idx = torch.tensor([encoder(text)])
with torch.no_grad():
    model(idx)

pattern = torch.cat([
    torch.stack([h.attn[0] for h in blk.attention.heads])   # (num_heads, T, T)
    for blk in model.blocks
])                                                          # (n_layers*num_heads, T, T)

tokens = [itos[i].replace("\n", "\\n") for i in idx[0].tolist()]

# Head buttons + one large pattern + hoverable token text.
# headLabels makes the buttons read "layer:head" (e.g. "1:2") instead of "Head 8".
names = [f"{L}:{H}" for L in range(n_layers) for H in range(num_heads)]
html = render("AttentionPatterns", tokens=tokens, attention=pattern, headLabels=names)

out = Path("attn.html")
out.write_text(str(html))
webbrowser.open(out.resolve().as_uri())
print(f"Wrote {out.resolve()}")
