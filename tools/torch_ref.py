"""torch_ref.py - llama2.c's own PyTorch model (ref/llama2.c/model.py) as the
oracle for the training pieces, which run.c does not compute.

    python tools/torch_ref.py loss <checkpoint.bin> <sequences.txt>

prints what `llamada_dump loss` prints, for scripts/check.ps1 to compare
within bounds rather than bit for bit:

  xent <name> n <n> <loss>   the exact cross-entropy, in float64, of the
                             same float32 inputs Cross_Entropy gets
  seq <n> length <n>         then, from model.py on the same weights and
  logits.p<t>[<i>] ...       tokens: the logits at the first and last
  loss.p<t> <loss>           position, F.cross_entropy at each position,
  loss mean <loss>           and model.py's own loss (their mean)

Needs torch and numpy. One thread, eval mode, no autograd, float32.
"""
import math
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref", "llama2.c"))
from model import ModelArgs, Transformer  # noqa: E402


def load(path):
    """model.py's Transformer holding a llama2.c checkpoint's weights: run.c's
    format, a 7-int header and then the tensors in run.c's order. Every float
    of the file must be used."""
    with open(path, "rb") as f:
        data = f.read()
    dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len = struct.unpack("<7i", data[:28])
    shared = vocab > 0  # a negative vocab_size means a separate classifier
    vocab = abs(vocab)
    head_size = dim // n_heads
    kv_dim = dim * n_kv_heads // n_heads
    if (len(data) - 28) % 4:
        sys.exit(f"{path}: not a whole number of floats")
    floats = np.frombuffer(data, dtype="<f4", offset=28)
    at = 0

    def take(*shape):
        nonlocal at
        n = int(np.prod(shape))
        if at + n > len(floats):
            sys.exit(f"{path}: truncated")
        t = torch.from_numpy(floats[at:at + n].copy()).view(*shape)
        at += n
        return t

    emb = take(vocab, dim)
    rms_att = take(n_layers, dim)
    wq = take(n_layers, dim, dim)
    wk = take(n_layers, kv_dim, dim)
    wv = take(n_layers, kv_dim, dim)
    wo = take(n_layers, dim, dim)
    rms_ffn = take(n_layers, dim)
    w1 = take(n_layers, hidden, dim)
    w2 = take(n_layers, dim, hidden)
    w3 = take(n_layers, hidden, dim)
    rms_final = take(dim)
    take(seq_len, head_size // 2)  # the RoPE tables of old checkpoints,
    take(seq_len, head_size // 2)  # which run.c skips too
    wcls = emb if shared else take(vocab, dim)
    if at != len(floats):
        sys.exit(f"{path}: {len(floats) - at} floats left over")

    args = ModelArgs(dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads,
                     vocab_size=vocab, hidden_dim=hidden, max_seq_len=seq_len, dropout=0.0)
    torch.manual_seed(0)  # model.py initialises every weight randomly first
    model = Transformer(args)
    with torch.no_grad():
        # copy_ refuses a tensor of the wrong shape
        model.tok_embeddings.weight.copy_(emb)  # tied to model.output.weight
        if not shared:
            model.output.weight = torch.nn.Parameter(wcls.clone())  # untied
        for l, layer in enumerate(model.layers):
            layer.attention_norm.weight.copy_(rms_att[l])
            layer.attention.wq.weight.copy_(wq[l])
            layer.attention.wk.weight.copy_(wk[l])
            layer.attention.wv.weight.copy_(wv[l])
            layer.attention.wo.weight.copy_(wo[l])
            layer.ffn_norm.weight.copy_(rms_ffn[l])
            layer.feed_forward.w1.weight.copy_(w1[l])
            layer.feed_forward.w2.weight.copy_(w2[l])
            layer.feed_forward.w3.weight.copy_(w3[l])
        model.norm.weight.copy_(rms_final)
    model.eval()
    return model, emb.numpy(), w1.numpy()


def exact_xent(x32, target):
    """-log softmax(x)[target] in float64 from float32 inputs: max, then the
    exponentials' sum by math.fsum (correctly rounded), then the log."""
    x = x32.astype(np.float64)
    m = x.max()
    return (m - x[target]) + math.log(math.fsum(np.exp(x - m).tolist()))


def read_sequences(path):
    """The token file: "seq <n>" and its ids, over any number of lines; lines
    starting with # are comments."""
    seqs, current = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            words = line.split()
            while words:
                w = words.pop(0)
                if w == "seq":
                    current = (int(words.pop(0)), [])
                    seqs.append(current)
                else:
                    current[1].append(int(w))
    return seqs


def put_row(name, row):
    for i in range(0, len(row), 8):
        print(f"{name}[{i}] " + " ".join(f"{float(v):.8E}" for v in row[i:i + 8]))


def loss(checkpoint, sequences):
    model, emb, w1 = load(checkpoint)
    vocab, dim = emb.shape

    def case(name, row, target):
        print(f"xent {name} n {len(row)} {float(exact_xent(row, target))!r}")

    # as llamada_dump: rows of the token embedding read as one flat array,
    # scaled by 1, 2**8 and 2**12 (exact in float32)
    flat = emb.ravel()
    for k in range(2):
        for s in (0, 8, 12):
            row = flat[k * vocab:(k + 1) * vocab] * np.float32(2.0 ** s)
            prefix = f"slice{k}.x{2 ** s}"
            case(prefix + ".first", row, 0)
            case(prefix + ".last", row, vocab - 1)
            case(prefix + ".middle", row, vocab // 2)
            case(prefix + ".argmin", row, int(np.argmin(row)))  # the first, as in Ada
            case(prefix + ".argmax", row, int(np.argmax(row)))
    row = np.zeros(vocab, dtype=np.float32)
    case("equal.first", row, 0)
    case("equal.last", row, vocab - 1)
    row[7] = 100.0
    case("dominant.hit", row, 7)
    case("dominant.miss", row, 8)
    row[7] = 0.0
    row[3] = row[9] = 50.0
    case("tie.first", row, 3)
    case("tie.second", row, 9)
    case("tie.other", row, 0)
    case("natural.single", np.array([3.5], dtype=np.float32), 0)
    case("natural.w1row", w1[0][0] * np.float32(256.0), 3)

    with torch.no_grad():
        for n, ids in read_sequences(sequences):
            x = torch.tensor(ids[:-1]).unsqueeze(0)
            y = torch.tensor(ids[1:]).unsqueeze(0)
            logits = model(x, y)[0]  # (positions, vocab)
            losses = F.cross_entropy(logits, y[0], reduction="none")
            length = len(ids) - 1
            print(f"seq {n} length {length}")
            put_row("logits.p0", logits[0].tolist())
            put_row(f"logits.p{length - 1}", logits[length - 1].tolist())
            for t in range(length):
                print(f"loss.p{t} {float(losses[t]):.8E}")
            print(f"loss mean {float(model.last_loss):.8E}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) != 4 or sys.argv[1] != "loss":
        sys.exit("usage: python tools/torch_ref.py loss <checkpoint.bin> <sequences.txt>")
    loss(sys.argv[2], sys.argv[3])
