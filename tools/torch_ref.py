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

    python tools/torch_ref.py backward <checkpoint.bin>

prints, for each case `llamada_dump backward` prints, the exact gradient
(autograd in float64 on the same float32 inputs) and a bound per element:

  case <name> length <n>     as llamada_dump prints it
  bound <name> k <k>         the kernel's rounding steps (see put_array)
  <name>[<i>] ...            the exact values, eight a line
  <name>|abs[<i>] ...        the magnitudes their error is bounded by
  fd <name> <n> worst <r>    finite differences against autograd, and
  check <name> worst <r>     model.py's float32 RMSNorm against float64:
                             each ratio must be at most 1

Needs torch and numpy. One thread, eval mode, float32 (float64 for the
backward pass's exact values).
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
    weights = dict(emb=emb.numpy(), wcls=wcls.numpy(), wq=wq.numpy(), wk=wk.numpy(),
                   w1=w1.numpy(), w2=w2.numpy(), rms_att=rms_att.numpy(),
                   rms_ffn=rms_ffn.numpy())
    return model, weights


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
    model, w = load(checkpoint)
    emb, w1 = w["emb"], w["w1"]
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


# ---------------------------------------------------------------- backward

U = 2.0 ** -24  # float32's unit roundoff


def put_array(name, k, exact, mag):
    """One output array of a backward kernel: its exact value (float64) and,
    per element, the magnitude its rounding error is bounded by. check.ps1
    allows |llamada - exact| <= gamma_k * magnitude + 2**-147, with
    gamma_k = k u / (1 - k u): k the rounding steps the kernel's float32
    arithmetic takes to that element (see each kernel below)."""
    exact = np.asarray(exact, dtype=np.float64).ravel()
    mag = np.asarray(mag, dtype=np.float64).ravel()
    print(f"case {name} length {len(exact)}")
    print(f"bound {name} k {k}")
    for i in range(0, len(exact), 8):
        print(f"{name}[{i}] " + " ".join(repr(float(v)) for v in exact[i:i + 8]))
        print(f"{name}|abs[{i}] " + " ".join(repr(float(v)) for v in mag[i:i + 8]))


def fd_check(name, f, x, grad, points):
    """Central differences of the float64 scalar function f at x, in the
    elements points (flat indices), against grad, the float64 autograd
    gradient: |fd - grad| <= 1e-7 (|f (x)| + |grad|) + 1e-12, fixed before
    the first run. Checks the oracle's derivative, not llamada."""
    worst = 0.0
    fx = f(x)
    for p in points:
        old = x.flat[p]
        h = 2.0 ** -20 * max(1.0, abs(old))
        x.flat[p] = old + h
        up, hi = f(x), x.flat[p]
        x.flat[p] = old - h
        down, lo = f(x), x.flat[p]
        x.flat[p] = old
        fd = (up - down) / (hi - lo)
        g = float(grad.flat[p])
        worst = max(worst, abs(fd - g) / (1e-7 * (abs(fx) + abs(g)) + 1e-12))
    print(f"fd {name} {len(points)} worst {float(worst)!r}")


def t64(a):
    return torch.tensor(np.asarray(a, dtype=np.float64))


def backward(checkpoint):
    """What `llamada_dump backward` prints, with the exact values: each
    backward kernel on inputs taken from the weights, through PyTorch's
    autograd in float64 of model.py's operations (F.linear, model.py's
    RMSNorm formula, F.cross_entropy), with finite differences beside."""
    model, w = load(checkpoint)
    flat = w["emb"].ravel()
    vocab, dim = w["emb"].shape

    def E(off, n, scale):
        """n floats of the token embedding read flat from off, times scale
        (a power of two, exact in float32): as llamada_dump builds them."""
        return flat[off:off + n] * np.float32(scale)

    # Matmul_Backward_Input: DX = W' g, each element a sum of D products,
    # rounded in order: gamma_D times the sum of |W (i, j) g (i)|.
    def mbi(name, W, g):
        W64, g64 = t64(W), t64(g)
        x = torch.zeros(W.shape[1], dtype=torch.float64, requires_grad=True)
        (F.linear(x, W64) * g64).sum().backward()
        put_array(name, W.shape[0], x.grad.numpy(), np.abs(W64.numpy()).T @ np.abs(g64.numpy()))
        fd_check(name, lambda v: float(g64.numpy() @ (W64.numpy() @ v)), np.zeros(W.shape[1]),
                 x.grad.numpy(), [0, W.shape[1] // 2, W.shape[1] - 1])

    mbi("mbi.nat", w["wq"][0], E(1000, dim, 64))
    mbi("mbi.wq", w["wq"][0], E(6000, dim, 64))
    mbi("mbi.wk", w["wk"][0], E(2000, w["wk"].shape[1], 64))
    mbi("mbi.w1", w["w1"][0], E(3000, w["w1"].shape[1], 64))
    mbi("mbi.w2", w["w2"][0], E(4000, dim, 64))
    mbi("mbi.cls", w["wcls"], E(5000, vocab, 64))

    # Matmul_Backward_Weights, twice from W0: DW = (W0 + g1 x1') + g2 x2',
    # each element two products and two sums: gamma_3 of the magnitudes.
    def mbw(name, W0, g1, x1, g2, x2, rows):
        W = t64(W0).requires_grad_()
        (F.linear(t64(x1), W) * t64(g1)).sum().backward()
        (F.linear(t64(x2), W) * t64(g2)).sum().backward()
        grad = W.grad.numpy()
        exact = W0.astype(np.float64) + grad
        mag = (np.abs(W0.astype(np.float64)) + np.outer(np.abs(g1), np.abs(x1))
               + np.outer(np.abs(g2), np.abs(x2)))
        for r in rows:
            put_array(f"{name}.r{r}", 3, exact[r], mag[r])
        Wf = W0.astype(np.float64)
        n0, n1 = W0.shape
        fd_check(name, lambda m: float(g1 @ (m @ x1) + g2 @ (m @ x2)), Wf, grad,
                 [0, 1 * n1 + n1 // 2, n0 * n1 - 1])

    mbw("mbw.wq", w["wq"][0], E(7000, dim, 64), E(8000, dim, 16), E(9000, dim, 64),
        E(10000, dim, 16), [0, 1, dim - 1])
    hidden = w["w2"].shape[2]
    mbw("mbw.w2", w["w2"][0], E(11000, dim, 64), E(13000, hidden, 16), E(12000, dim, 64),
        E(14000, hidden, 16), [0, dim - 1])
    mbw("mbw.cls", w["wcls"], E(20000, vocab, 64), E(15000, dim, 16), E(60000, vocab, 64),
        E(16000, dim, 16), [0, 1, vocab - 1])
    mbw("mbw.nat", w["wq"][0][0:4, 0:8], E(17000, 4, 64), E(17100, 8, 16), E(17200, 4, 64),
        E(17300, 8, 16), [0, 1, 2, 3])

    # RMS_Norm_Backward. s, the inverse RMS, has relative error up to
    # gamma_(n+4); D, a sum of n three-factor products, gamma_(n+1); so
    # DX (j) = s (w g) - x (s^3 D / n) is within gamma_(4n+23) of
    #   |s w g| + |x| s^3 sum |g w x| / n,
    # and each DWeight (j), accumulated over calls, within gamma_(n+7) of
    #   |DWeight0| + sum over calls of |g s x|.
    eps = float(np.float32(1e-5))  # run.c's 1e-5f, which RMS_Norm adds

    def rms(x, wt):
        return wt * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))

    def rmsb(name, X, Wt, douts, dw0):
        n = len(X)
        x64, w64 = t64(X), t64(Wt)
        s = 1.0 / math.sqrt(float((x64 ** 2).mean()) + eps)
        dw = dw0.astype(np.float64)
        dw_mag = np.abs(dw)
        for c, g in enumerate(douts, start=1):
            x = x64.clone().requires_grad_()
            wv = w64.clone().requires_grad_()
            (rms(x, wv) * t64(g)).sum().backward()
            g64 = np.asarray(g, dtype=np.float64)
            dx_mag = (np.abs(s * w64.numpy() * g64)
                      + np.abs(x64.numpy()) * s ** 3 * np.sum(np.abs(g64 * w64.numpy() * x64.numpy())) / n)
            label = f"{name}.dx{c}" if len(douts) > 1 else f"{name}.dx"
            put_array(label, 4 * n + 23, x.grad.numpy(), dx_mag)
            dw = dw + wv.grad.numpy()
            dw_mag = dw_mag + np.abs(g64 * s * x64.numpy())
            xa = x64.numpy().copy()
            fd_check(label, lambda v: float(g64 @ rms(torch.tensor(v), w64).numpy()), xa,
                     x.grad.numpy(), [0, n // 2, n - 1])
            wa = w64.numpy().copy()
            fd_check(label.replace(".dx", ".dw"), lambda v: float(g64 @ rms(x64, torch.tensor(v)).numpy()),
                     wa, wv.grad.numpy(), [0, n // 2, n - 1])
        put_array(f"{name}.dw", n + 7, dw, dw_mag)
        # model.py's own RMSNorm (it computes in float32) against the
        # float64 formula above, on these inputs
        module = model.layers[0].attention_norm
        with torch.no_grad():
            saved = module.weight.clone()
            module.weight.copy_(torch.tensor(Wt))
            m = module(torch.tensor(X)).double().numpy()
            module.weight.copy_(saved)
        f64 = rms(x64, w64).detach().numpy()
        print(f"check {name}.module worst {float(np.max(np.abs(m - f64)) / (2.0 ** -20 * np.max(np.abs(f64)))) !r}")

    rmsb("rmsb.dim", E(18000, dim, 16), w["rms_att"][0], [E(18500, dim, 64), E(19000, dim, 64)],
         w["rms_ffn"][0])
    rmsb("rmsb.small", E(19500, dim, 2.0 ** -12), w["rms_att"][0], [E(20000, dim, 64)],
         np.zeros(dim, dtype=np.float32))
    rmsb("rmsb.nat", E(21000, dim, 16), w["rms_ffn"][0], [E(21500, dim, 64)], w["rms_att"][0])

    # Cross_Entropy_Backward: G (i) = (p (i) - [i = t]) / N. p (i) = e / S
    # with e = expf (z (i) - max) (an ulp, plus |z (i) - max| u from the
    # subtraction) and S summed in Long_Float (relative error at most
    # (2 + ln n) u, as for the loss), divided in Long_Float and rounded:
    # within p (5 + |d| + ln n) u; then p - 1 and / N round once each.
    # So k = 1 and the magnitude is (p (5 + |d| + ln n) + 2 |p - [i = t]|) / N.
    def ceb(name, z, t, count):
        z64 = t64(z).requires_grad_()
        (F.cross_entropy(z64.unsqueeze(0), torch.tensor([t])) / count).backward()
        zz = z.astype(np.float64)
        d = zz - zz.max()
        p = np.exp(d) / math.fsum(np.exp(d).tolist())
        onehot = np.zeros(len(z))
        onehot[t] = 1.0
        mag = (p * (5 + np.abs(d) + math.log(len(z))) + 2 * np.abs(p - onehot)) / count
        put_array(name, 1, z64.grad.numpy(), mag)

        def f(v):
            m = v.max()
            return ((m - v[t]) + math.log(math.fsum(np.exp(v - m).tolist()))) / count
        fd_check(name, f, zz.copy(), z64.grad.numpy(),
                 sorted({0, t, len(z) - 1, int(np.argmax(z))}))

    ceb("ceb.x1.first", E(0, vocab, 1), 0, 256)
    ceb("ceb.x256.last", E(0, vocab, 256), vocab - 1, 37)
    z = E(vocab, vocab, 4096)
    ceb("ceb.x4096.argmax", z, int(np.argmax(z)), 256)
    z = np.zeros(vocab, dtype=np.float32)
    z[3] = z[9] = 50.0
    ceb("ceb.tie", z, 3, 37)
    ceb("ceb.nat", w["w1"][0][0] * np.float32(256.0), 3, 1)
    ceb("ceb.single", np.array([3.5], dtype=np.float32), 0, 1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 4 and sys.argv[1] == "loss":
        loss(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "backward":
        backward(sys.argv[2])
    else:
        sys.exit("usage: python tools/torch_ref.py loss <checkpoint.bin> <sequences.txt>\n"
                 "       python tools/torch_ref.py backward <checkpoint.bin>")
