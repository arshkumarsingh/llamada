"""torch_ref.py - llama2.c's own PyTorch model (ref/llama2.c/model.py) as the
oracle for the training pieces, which run.c does not compute. Its lifted
get_lr is llama2.c's (train.py), under its MIT license (see
LICENSE-llama2.c).

    python tools/torch_ref.py loss <checkpoint.bin> <sequences.txt>

prints what `llamada_dump loss` prints, for scripts/check.ps1 to compare
within bounds rather than bit for bit:

  xent <name> n <n> <loss>   the exact cross-entropy, in float64, of the
                             same float32 inputs Cross_Entropy gets
  seq <n> length <n>         then, from model.py on the same weights and
  logits.p<t>[<i>] ...       tokens: the logits at the first and last
  loss.p<t> <loss>           position, F.cross_entropy at each position,
  loss mean <loss>           and model.py's own loss (their mean)

    python tools/torch_ref.py backward <checkpoint.bin> <rope_coefficients.txt>

prints, for each case `llamada_dump backward` prints, the exact gradient
(autograd in float64 on the same float32 inputs) and a bound per element;
the second file is `ref_dump rope_coefficients`, run.c's RoPE cosines and
sines, which Python can't compute bit for bit:

  case <name> length <n>     as llamada_dump prints it
  bound <name> k <k>         the kernel's rounding steps (see put_array)
  <name>[<i>] ...            the exact values, eight a line
  <name>|abs[<i>] ...        the magnitudes their error is bounded by
  fd <name> <n> worst <r>    finite differences against autograd, and
  check <name> worst <r>     model.py's own code against what the exact
                             values use (its float32 RMSNorm, its RoPE
                             lines and cosines): each ratio at most 1

    python tools/torch_ref.py training <checkpoint.bin> <rope_coefficients.txt>
        <shard.bin> <windows.txt> <llamada's output> <dump dir> [--key=value ...]

prints, for each iteration `llamada_train train -dump` ran with the same
settings, each window's loss and the gradient's error against model.py in
float64 (train.py's micro-steps at llamada's weights), the norm, how far
the step moved the gradient, then clipping, the learning rate and the
AdamW step against torch in float64 from llamada's own state (as for
`optimizer` below).

    python tools/torch_ref.py validation <checkpoint.bin> <shard.bin> <windows.txt>

prints what `llamada_train eval` prints, but the standard error: model.py's
loss on each window of a pretokenized shard, as train.py's estimate_loss
computes it, then their mean.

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
from model import (ModelArgs, Transformer, precompute_freqs_cis,  # noqa: E402
                   repeat_kv, reshape_for_broadcast)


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


def read_rope(path):
    """run.c's RoPE cosines and sines, as `ref_dump rope_coefficients`
    prints them (float bit patterns in hex): (head size, position) ->
    (cosines, sines), float32, one per pair of a head."""
    table = {}
    with open(path) as f:
        for line in f:
            words = line.split()
            _, hs, pos = words[0].split("[")[0].split(".")  # rope.hs48.p7
            bits = np.array([int(h, 16) for h in words[1:]], dtype=np.uint32)
            table.setdefault((int(hs[2:]), int(pos[1:])), []).append(bits.view(np.float32))
    return {key: (np.concatenate(v)[0::2], np.concatenate(v)[1::2]) for key, v in table.items()}


def rotary64(x, freqs_cos, freqs_sin):
    """model.py's apply_rotary_emb for one tensor, its lines kept in float64:
    without xq.float(), which would round to float32."""
    x_r, x_i = x.reshape(x.shape[:-1] + (-1, 2)).unbind(-1)
    freqs_cos = reshape_for_broadcast(freqs_cos, x_r)
    freqs_sin = reshape_for_broadcast(freqs_sin, x_r)
    out_r = x_r * freqs_cos - x_i * freqs_sin
    out_i = x_r * freqs_sin + x_i * freqs_cos
    return torch.stack([out_r, out_i], dim=-1).flatten(3)


def backward(checkpoint, coefficients):
    """What `llamada_dump backward` prints, with the exact values: each
    backward kernel on inputs taken from the weights, through PyTorch's
    autograd in float64 of model.py's operations (F.linear, model.py's
    RMSNorm formula, F.cross_entropy, F.silu), with finite differences
    beside; RoPE's with run.c's cosines and sines, read from coefficients
    (`ref_dump rope_coefficients`), checked through model.py's rotation;
    attention's from its backward formula with the weights given, checked
    against autograd through model.py's attention lines."""
    model, w = load(checkpoint)
    flat = w["emb"].ravel()
    vocab, dim = w["emb"].shape

    def E(off, n, scale):
        """n floats of the token embedding read flat from off, times scale
        (a power of two, exact in float32): as llamada_dump builds them."""
        return flat[off:off + n] * np.float32(scale)

    # Matmul_Backward_Input: DX = W' g, each element a sum of n products,
    # each exact in Long_Float, summed there (n 2**-53 relative to the sum
    # of |W (i, j) g (i)|, below 2**-37 for n up to 2**16) and rounded once
    # to float (u): within gamma_2 of that sum of magnitudes.
    def mbi(name, W, g):
        W64, g64 = t64(W), t64(g)
        x = torch.zeros(W.shape[1], dtype=torch.float64, requires_grad=True)
        (F.linear(x, W64) * g64).sum().backward()
        put_array(name, 2, x.grad.numpy(), np.abs(W64.numpy()).T @ np.abs(g64.numpy()))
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

    # SwiGLU_Backward. s = 1 / (1 + expf (-x)): expf within an ulp (2u),
    # which reaches s scaled by e / (1 + e) <= 1, then u for the sum and u
    # for the division: s within 4u of the exact sigmoid, relatively, and
    # within 2**-126 absolutely, for where expf (-x) overflows (s = 0) or s
    # is subnormal. Counting each leaf's errors along its path to the result
    # (Higham):
    #   DHb2 = g (x s):                       k = 4 + 2 over |g x| s
    #   DHb  = (g up) (s (1 + x (1 - s))):    k = 4 + 5 over
    #                                         |g up| s (1 + |x| (1 + s))
    # s's absolute 2**-126 adds |g x| 2**-126 and |g up| (1 + 2 |x|) 2**-126
    # (through both of DHb's s), given as magnitudes over gamma_k, since
    # check.ps1 multiplies the magnitude by gamma_k.
    eta = 2.0 ** -126

    def gamma(k):
        return k * U / (1 - k * U)

    def silu64(v):
        with np.errstate(over="ignore"):
            return v / (1.0 + np.exp(-v))

    def swb(name, x, up, g):
        x64, u64 = t64(x).requires_grad_(), t64(up).requires_grad_()
        (F.silu(x64) * u64 * t64(g)).sum().backward()
        xs, us, gs = (a.astype(np.float64) for a in (x, up, g))
        with np.errstate(over="ignore"):
            s = 1.0 / (1.0 + np.exp(-xs))
        k_hb, k_hb2 = 9, 6
        put_array(f"{name}.dhb", k_hb, x64.grad.numpy(),
                  np.abs(gs * us) * (s * (1 + np.abs(xs) * (1 + s))
                                     + (1 + 2 * np.abs(xs)) * eta / gamma(k_hb)))
        put_array(f"{name}.dhb2", k_hb2, u64.grad.numpy(),
                  np.abs(gs * xs) * (s + eta / gamma(k_hb2)))
        n = len(x)
        fd_check(f"{name}.dhb", lambda v: float(gs @ (silu64(v) * us)), xs.copy(),
                 x64.grad.numpy(), [0, n // 2, n - 1])
        fd_check(f"{name}.dhb2", lambda v: float(gs @ (silu64(xs) * v)), us.copy(),
                 u64.grad.numpy(), [0, n // 2, n - 1])

    hidden = w["w1"].shape[1]
    swb("swb.x16", E(22000, hidden, 16), E(23000, hidden, 16), E(24000, hidden, 64))
    swb("swb.x256", E(22000, hidden, 256), E(23000, hidden, 16), E(24000, hidden, 64))
    gates = np.array([-1000.0, -150.0, -103.5, -100.0, -88.8, -88.7, -87.5, -50.0,
                      -20.0, -5.0, -1.0, -1.0e-7, 0.0, 1.0e-30, 0.5, 1.0, 5.0, 20.0,
                      50.0, 88.7, 88.8, 100.0, 150.0, 1000.0], dtype=np.float32)
    swb("swb.nat", gates, E(26000, 24, 16), E(26100, 24, 64))

    # Rope_Backward: each pair turned by minus run.c's angle, with run.c's
    # own cosine and sine (from ref_dump, exact):
    #   (g0 c + g1 s, g1 c - g0 s): two products and a sum, k = 2.
    rope = read_rope(coefficients)

    def rb(name, d, hs, pos):
        c32, s32 = rope[(hs, pos)]
        n = len(d)
        c, s = np.tile(c32, n // hs), np.tile(s32, n // hs)
        g0, g1 = d[0::2].astype(np.float64), d[1::2].astype(np.float64)
        exact, mag = np.empty(n), np.empty(n)
        exact[0::2], exact[1::2] = g0 * c + g1 * s, g1 * c - g0 * s
        mag[0::2], mag[1::2] = np.abs(g0 * c) + np.abs(g1 * s), np.abs(g0 * s) + np.abs(g1 * c)
        put_array(name, 2, exact, mag)
        # the same through model.py's rotation lines in float64, by autograd
        x = torch.zeros(1, 1, n // hs, hs, dtype=torch.float64, requires_grad=True)
        cos, sin = t64(c32).view(1, hs // 2), t64(s32).view(1, hs // 2)
        (rotary64(x, cos, sin) * t64(d).view(1, 1, n // hs, hs)).sum().backward()
        worst = np.max(np.abs(x.grad.numpy().ravel() - exact)) / (2.0 ** -50 * np.max(mag) + 1e-300)
        print(f"check {name}.model_py worst {float(worst)!r}")

    dim = w["emb"].shape[1]
    kv_dim = w["wk"].shape[1]
    head_size = dim // model.params.n_heads
    seq_len = model.params.max_seq_len
    for pos in (0, 1, 7, seq_len - 1):
        rb(f"rb.p{pos}.dq", E(27000, dim, 64), head_size, pos)
        rb(f"rb.p{pos}.dk", E(28000, kv_dim, 64), head_size, pos)
    for pos in (3, seq_len - 1):
        rb(f"rb.nat.p{pos}.dq", E(29000, 32, 64), 8, pos)
        rb(f"rb.nat.p{pos}.dk", E(29100, 16, 64), 8, pos)

    # model.py's own cosines and sines (precompute_freqs_cis, float32)
    # against run.c's: its frequency's pow may differ from powf by an ulp,
    # moving the angle by up to angle 2**-23, and each cos and sin may be
    # an ulp off, so within 2**-22 (1 + angle), fixed before the first run.
    for hs in (head_size, 8):
        cos_m, sin_m = (a.numpy().astype(np.float64) for a in precompute_freqs_cis(hs, seq_len))
        worst = 0.0
        for pos in range(seq_len):
            c32, s32 = rope[(hs, pos)]
            angle = pos * 10000.0 ** (-np.arange(0, hs, 2) / hs)
            dev = np.maximum(np.abs(cos_m[pos] - c32), np.abs(sin_m[pos] - s32))
            worst = max(worst, float(np.max(dev / (2.0 ** -22 * (1 + angle)))))
        print(f"check rope.hs{hs}.model_py worst {worst!r}")

    # Attention_Backward, per query head h (key/value head h // m), with the
    # weights a given, r = Attention's float32 sqrt (head size), P = Pos + 1
    # terms over t and hs the head size; each leaf's errors counted along
    # its path:
    #   da (t) = dxb . v (t)                gamma_hs over A (t) = sum |dxb v (t)|
    #   c = sum of a (t) da (t)             gamma_(P+hs) over C = sum a (t) A (t)
    #   ds (t) = a (t) (da (t) - c) / r     gamma_(P+hs+3) over
    #                                       S (t) = a (t) (A (t) + C) / r
    #   dq = sum of ds (t) k (t), from 0    gamma_(2P+hs+3) over sum S (t) |k (t)|
    #   dk (t) += ds (t) q and dv (t) += a (t) dxb, n times over the calls
    #   and the heads sharing the row: the start plus n terms,
    #   gamma_(n+1+the largest ds k) and gamma_(n+1), over |start| plus the
    #   terms' S (t) |q| and a (t) |dxb|.
    def attb(q, kc, vc, att, dxb, pos, hs, m, r, dk, dv, dk_mag, dv_mag):
        """That formula in float64 for one call: dq and ds with their
        magnitudes; dk, dv and theirs updated in place. The exact values and
        the check against autograd both come from here."""
        heads, seq = len(q) // hs, kc.shape[0]
        dq, dq_mag = np.zeros(len(q)), np.zeros(len(q))
        ds_all, ds_mag = [], []
        for h in range(heads):
            cols, span = slice((h // m) * hs, (h // m + 1) * hs), slice(h * hs, (h + 1) * hs)
            a = att[h * seq:h * seq + pos + 1]
            K, V, g, qh = kc[:pos + 1, cols], vc[:pos + 1, cols], dxb[span], q[span]
            da, A = V @ g, np.abs(V) @ np.abs(g)
            c, C = a @ da, a @ A
            ds, S = a * (da - c) / r, a * (A + C) / r
            dq[span], dq_mag[span] = ds @ K, S @ np.abs(K)
            dk[:pos + 1, cols] += np.outer(ds, qh)
            dk_mag[:pos + 1, cols] += np.outer(S, np.abs(qh))
            dv[:pos + 1, cols] += np.outer(a, g)
            dv_mag[:pos + 1, cols] += np.outer(a, np.abs(g))
            ds_all.append(ds)
            ds_mag.append(S)
        return dq, dq_mag, np.concatenate(ds_all), np.concatenate(ds_mag)

    def weights(off, heads, seq, pos):
        """llamada_dump's weights, by its float32 operations in its order:
        per head, squares of embedding values times 16 plus 1/64, over their
        running sum (a loop, as np.sum adds pairwise); 1000 past pos."""
        att = np.full(heads * seq, 1000.0, dtype=np.float32)
        for h in range(heads):
            e = E(off + h * seq, pos + 1, 16)
            u = e * e + np.float32(1.0 / 64.0)
            s = np.float32(0.0)
            for v in u:
                s = np.float32(s + v)
            att[h * seq:h * seq + pos + 1] = u / s
        return att

    def attb_check(name, q, kc, vc, dxb, pos, hs, m, r):
        """The formula against autograd through model.py's attention lines
        (its path without flash, repeat_kv included), in float64, with the
        weights its softmax gives; within 2**-40 of each gradient's
        largest, fixed before the first run."""
        heads, kv_heads, p = len(q) // hs, kc.shape[1] // hs, pos + 1
        xq = t64(q).view(1, 1, heads, hs).requires_grad_()
        xk = t64(kc[:p]).view(1, p, kv_heads, hs).requires_grad_()
        xv = t64(vc[:p]).view(1, p, kv_heads, hs).requires_grad_()
        keys, values = repeat_kv(xk, m).transpose(1, 2), repeat_kv(xv, m).transpose(1, 2)
        scores = F.softmax(torch.matmul(xq.transpose(1, 2), keys.transpose(2, 3)) / r, dim=-1)
        out = torch.matmul(scores, values).transpose(1, 2).reshape(-1)
        (out * t64(dxb)).sum().backward()
        seq = kc.shape[0]
        att = np.zeros(heads * seq)
        for h, row in enumerate(scores.detach().numpy().reshape(heads, p)):
            att[h * seq:h * seq + p] = row
        dk, dv = np.zeros(kc.shape), np.zeros(vc.shape)
        dq, *_ = attb(q, kc, vc, att, dxb, pos, hs, m, r, dk, dv, np.zeros(kc.shape),
                      np.zeros(vc.shape))
        worst = 0.0
        for grad, ours in ((xq.grad.numpy().ravel(), dq), (xk.grad.numpy().reshape(p, -1), dk[:p]),
                           (xv.grad.numpy().reshape(p, -1), dv[:p])):
            worst = max(worst, float(np.max(np.abs(grad - ours)) / (2.0 ** -40 * np.max(np.abs(grad)))))
        print(f"check {name}.model_py worst {worst!r}")

    def attb_run(name, hs, m, seq, cache_offs, calls, rows):
        """llamada_dump's calls into one pair of gradient caches: offsets of
        the keys, values and their gradients' starts; per call its position
        and the offset of its query (gradient at +1000 or +100, weights at
        +2000 or +200); then the rows to print."""
        width = kv_heads_of(hs, m) * hs
        kc, vc, dk0, dv0 = (E(o, seq * width, s).reshape(seq, width).astype(np.float64)
                            for o, s in zip(cache_offs, (16, 16, 1, 1)))
        dk, dv, dk_mag, dv_mag = dk0.copy(), dv0.copy(), np.abs(dk0), np.abs(dv0)
        r = float(np.sqrt(np.float32(hs)))
        k_ds = 0
        for pos, off, step in calls:
            q, dxb = E(off, heads_of(hs) * hs, 16), E(off + step, heads_of(hs) * hs, 64)
            att = weights(off + 2 * step, heads_of(hs), seq, pos)
            dq, dq_mag, ds, ds_mag = attb(q.astype(np.float64), kc, vc, att.astype(np.float64),
                                          dxb.astype(np.float64), pos, hs, m, r,
                                          dk, dv, dk_mag, dv_mag)
            put_array(f"{name}.p{pos}.dq", 2 * (pos + 1) + hs + 3, dq, dq_mag)
            put_array(f"{name}.p{pos}.ds", pos + 1 + hs + 3, ds, ds_mag)
            k_ds = max(k_ds, pos + 1 + hs + 3)
            if pos > 0:
                attb_check(f"{name}.p{pos}", q, kc, vc, dxb, pos, hs, m, r)
        n = len(calls) * m
        for row in rows:
            put_array(f"{name}.dk.r{row}", n + 1 + k_ds, dk[row], dk_mag[row])
            put_array(f"{name}.dv.r{row}", n + 1, dv[row], dv_mag[row])

    n_heads = model.params.n_heads
    kv_heads = kv_dim // head_size

    def heads_of(hs):
        return n_heads if hs == head_size else 4

    def kv_heads_of(hs, m):
        return kv_heads if hs == head_size else 4 // m

    attb_run("atb", head_size, n_heads // kv_heads, seq_len,
             (300_000, 400_000, 500_000, 600_000),
             [(seq_len - 1, 700_000, 1000), (7, 710_000, 1000), (0, 720_000, 1000)],
             (0, 7, 8, seq_len - 1))
    attb_run("atb.nat", 8, 2, 12, (800_000, 800_300, 800_600, 800_900),
             [(5, 801_200, 100), (0, 802_200, 100)], (0, 5, 6, 11))


# --------------------------------------------------------------- gradients

def grad_tensors(model, n_layers, shared):
    """The model's parameters' gradients, float64 numpy, in the checkpoint's
    order, split per layer: (name, array) pairs."""
    out = [("emb", model.tok_embeddings.weight.grad)]
    for name, get in (("rms_att", lambda l: l.attention_norm), ("wq", lambda l: l.attention.wq),
                      ("wk", lambda l: l.attention.wk), ("wv", lambda l: l.attention.wv),
                      ("wo", lambda l: l.attention.wo), ("rms_ffn", lambda l: l.ffn_norm),
                      ("w1", lambda l: l.feed_forward.w1), ("w2", lambda l: l.feed_forward.w2),
                      ("w3", lambda l: l.feed_forward.w3)):
        for i, layer in enumerate(model.layers):
            out.append((f"{name}.l{i}", get(layer).weight.grad))
    out.append(("rms_final", model.norm.weight.grad))
    if not shared:
        out.append(("cls", model.output.weight.grad))
    return [(n, g.detach().double().numpy()) for n, g in out]


def read_gradients(path, model, shared):
    """llamada_dump's gradient file: float32, the checkpoint's order; split
    as grad_tensors splits the model's."""
    flat = np.fromfile(path, dtype="<f4").astype(np.float64)
    shapes = [("emb", tuple(model.tok_embeddings.weight.shape))]
    for name, shape in (("rms_att", (model.params.dim,)),
                        ("wq", tuple(model.layers[0].attention.wq.weight.shape)),
                        ("wk", tuple(model.layers[0].attention.wk.weight.shape)),
                        ("wv", tuple(model.layers[0].attention.wv.weight.shape)),
                        ("wo", tuple(model.layers[0].attention.wo.weight.shape)),
                        ("rms_ffn", (model.params.dim,)),
                        ("w1", tuple(model.layers[0].feed_forward.w1.weight.shape)),
                        ("w2", tuple(model.layers[0].feed_forward.w2.weight.shape)),
                        ("w3", tuple(model.layers[0].feed_forward.w3.weight.shape))):
        shapes += [(f"{name}.l{i}", shape) for i in range(len(model.layers))]
    shapes.append(("rms_final", (model.params.dim,)))
    if not shared:
        shapes.append(("cls", tuple(model.output.weight.shape)))
    out, at = [], 0
    for name, shape in shapes:
        n = int(np.prod(shape))
        out.append((name, flat[at:at + n].reshape(shape)))
        at += n
    if at != len(flat):
        sys.exit(f"{path}: {len(flat)} floats, the model has {at}")
    return out


class Patched:
    """model.py with the two float32 casts of its float64 run taken out
    (apply_rotary_emb's xq.float (), RMSNorm's x.float ()), so a float64
    model computes in float64 throughout; inside a with block only."""

    def __enter__(self):
        import model as m
        self.m, self.rotary, self.norm = m, m.apply_rotary_emb, m.RMSNorm.forward
        m.apply_rotary_emb = lambda xq, xk, c, s: (rotary64(xq, c, s), rotary64(xk, c, s))
        m.RMSNorm.forward = lambda self, x: self._norm(x) * self.weight
        return self

    def __exit__(self, *exc):
        self.m.apply_rotary_emb, self.m.RMSNorm.forward = self.rotary, self.norm


def gradients(checkpoint, sequences, coefficients, ours_text, prefix):
    """What `llamada_dump gradients` computes, from model.py: its float64
    run, made to compute llamada's forward (run.c's RoPE cosines and sines
    and 1e-5f, the two float32 casts taken out), gives the exact values;
    its float32 run, with the same coefficients, PyTorch's own float32
    result; its float64 run as it is shows what the changes change. Each
    sequence adds into the same gradients, as llamada's do. Prints the
    errors; scripts/check.ps1 holds the tolerances."""
    import copy
    model32, w = load(checkpoint)
    shared = model32.output.weight is model32.tok_embeddings.weight
    unpatched64 = copy.deepcopy(model32).double()
    rope = read_rope(coefficients)
    hs, seq_len = model32.params.dim // model32.params.n_heads, model32.params.max_seq_len
    with torch.no_grad():
        model32.freqs_cos.copy_(torch.tensor(np.stack([rope[(hs, p)][0] for p in range(seq_len)])))
        model32.freqs_sin.copy_(torch.tensor(np.stack([rope[(hs, p)][1] for p in range(seq_len)])))
    for module in model32.modules():
        if type(module).__name__ == "RMSNorm":
            module.eps = float(np.float32(1e-5))
    model64 = copy.deepcopy(model32).double()
    for m in (model32, model64, unpatched64):
        m.zero_grad(set_to_none=False)

    # llamada's logits and mean losses, from its output
    ours_logits, ours_loss = {}, {}
    with open(ours_text) as f:
        for line in f:
            words = line.split()
            if words[0] == "seq":
                ours_loss[int(words[1])] = float(words[5])
            elif words[0].startswith("logits."):
                key = words[0].split("[")[0]
                ours_logits.setdefault(key, []).extend(float(v) for v in words[1:])

    def relerr(ours, exact):
        scale_2, scale_max = np.linalg.norm(exact), np.max(np.abs(exact))
        return (np.linalg.norm(ours - exact) / scale_2 if scale_2 else 0.0,
                np.max(np.abs(ours - exact)) / scale_max if scale_max else 0.0)

    last = None
    for n, ids in read_sequences(sequences):
        x = torch.tensor(ids[:-1]).unsqueeze(0)
        y = torch.tensor(ids[1:]).unsqueeze(0)
        length = len(ids) - 1
        with Patched():
            logits64 = model64(x, y)[0].detach().numpy()
            model64.last_loss.backward()
        model32(x, y)
        model32.last_loss.backward()
        un = unpatched64(x, y)[0].detach().numpy()
        unpatched64.last_loss.backward()
        worst_p = effect = 0.0
        for t in (0, length - 1):
            ours = np.array(ours_logits[f"logits.s{n}.p{t}"])
            worst_p = max(worst_p, float(np.max(np.abs(ours - logits64[t]))))
            effect = max(effect, float(np.max(np.abs(logits64[t] - un[t]))))
        # patched: llamada's float32 logits against the exact run's;
        # changes: what the changes to model.py change, which must be > 0
        print(f"logits {n} patched {worst_p!r} changes {effect!r}")
        print(f"loss {n} ours {ours_loss[n]!r} exact {float(model64.last_loss.detach())!r}")
        ours = read_gradients(f"{prefix}.seq{n}.bin", model32, shared)
        exact = grad_tensors(model64, len(model64.layers), shared)
        pt32 = grad_tensors(model32, len(model32.layers), shared)
        for (name, o), (_, e), (_, p) in zip(ours, exact, pt32):
            l2, mx = relerr(o, e)
            p_l2, p_mx = relerr(p, e)
            print(f"grad {n} {name} l2 {float(l2)!r} max {float(mx)!r} "
                  f"model32_l2 {float(p_l2)!r} model32_max {float(p_mx)!r}")
        last = (x, y)

    # finite differences of the float64 run, for the last sequence alone,
    # at each tensor's largest gradient: |fd - grad| <= 1e-5 |grad| + 1e-8,
    # fixed before the first run
    x, y = last
    model64.zero_grad(set_to_none=False)
    with Patched():
        model64(x, y)
        model64.last_loss.backward()
        params = dict(model64.named_parameters())
        for name, p in params.items():
            g = p.grad.detach().numpy()
            k = int(np.argmax(np.abs(g)))
            old = float(p.data.view(-1)[k])
            h = 1e-6 * max(1.0, abs(old))
            with torch.no_grad():
                p.data.view(-1)[k] = old + h
                model64(x, y)
                up = float(model64.last_loss)
                p.data.view(-1)[k] = old - h
                model64(x, y)
                down = float(model64.last_loss)
                p.data.view(-1)[k] = old
            fd = (up - down) / (2 * h)
            gk = float(g.reshape(-1)[k])
            print(f"fd {name} {k} worst {abs(fd - gk) / (1e-5 * abs(gk) + 1e-8)!r}")


# --------------------------------------------------------------- optimizer

def lifted_get_lr(it, learning_rate=5e-4, warmup_iters=1000, lr_decay_iters=100000, min_lr=0.0):
    """train.py's get_lr, its lines lifted (train.py trains when imported),
    with its defaults (lr_decay_iters = max_iters)."""
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)


def named_params(model):
    """The model's parameters under read_gradients' names."""
    out = {"emb": model.tok_embeddings.weight, "rms_final": model.norm.weight}
    for i, layer in enumerate(model.layers):
        out.update({f"rms_att.l{i}": layer.attention_norm.weight, f"wq.l{i}": layer.attention.wq.weight,
                    f"wk.l{i}": layer.attention.wk.weight, f"wv.l{i}": layer.attention.wv.weight,
                    f"wo.l{i}": layer.attention.wo.weight, f"rms_ffn.l{i}": layer.ffn_norm.weight,
                    f"w1.l{i}": layer.feed_forward.w1.weight, f"w2.l{i}": layer.feed_forward.w2.weight,
                    f"w3.l{i}": layer.feed_forward.w3.weight})
    if model.output.weight is not model.tok_embeddings.weight:
        out["cls"] = model.output.weight
    return out


BETA1, BETA2, EPS, WD = 0.9, 0.95, 1e-8, 0.1  # train.py's AdamW; torch's default eps


def bound_gamma(k):
    return k * U / (1 - k * U)


def worst(ours, exact, k, mag):
    """The largest |ours - exact| / (gamma_k mag + 2^-147), and how many
    elements are over 1."""
    r = np.abs(ours - exact) / (bound_gamma(k) * mag + 2.0 ** -147)
    return float(np.max(r)), int(np.sum(r > 1))


def set_grads(params, grads, dtype):
    for n, p in params.items():
        p.grad = torch.tensor(grads[n], dtype=dtype)


def clip_exact(params64, raw, max_norm):
    """torch.nn.utils.clip_grad_norm_ in float64 on llamada's gradient
    raw: the norm before, the clipped gradients, the coefficient."""
    set_grads(params64, raw, torch.float64)
    total = float(torch.nn.utils.clip_grad_norm_(list(params64.values()), max_norm))
    c = min(1.0, max_norm / (total + 1e-6))
    return total, {n: p.grad.numpy() for n, p in params64.items()}, c


# AdamW, from the state before (p, m, v) and llamada's clipped g, with
# t the step, s = lr / (1 - beta1 ** t), r = (1 - beta2 ** t) ** 0.5,
# d = 1 - lr wd: each leaf's roundings along its path (the constants
# rounded once from double count as one each):
#   m' = m + (1 - beta1)(g - m)        k = 4 over |m| + (1 - beta1)(|g| + |m|)
#   v' = v beta2 + ((1 - beta2) g) g   k = 4 over beta2 v + (1 - beta2) g^2
#   den = sqrt (v') / r + eps          (v' within gamma_4: den within gamma_6)
#   p' = p d + (-s m') / den           k = 14 over s |m'|_mag / den, and
#                                      k = 3 over |p| d, given apart
def step_bounds(step, lr, before, g, after, beta1=BETA1, beta2=BETA2, eps=EPS, wd=WD):
    p, m, v = before
    t = step
    s, r = lr / (1 - beta1 ** t), (1 - beta2 ** t) ** 0.5
    for n in p:
        dec = 1 - lr * (wd if p[n].ndim >= 2 else 0.0)
        mag_m = np.abs(m[n]) + (1 - beta1) * (np.abs(g[n]) + np.abs(m[n]))
        mag_v = beta2 * np.abs(v[n]) + (1 - beta2) * g[n] * g[n]
        den = np.sqrt(after["v"][n]) / r + eps
        mag_p = bound_gamma(3) / bound_gamma(14) * np.abs(p[n]) * dec + s * mag_m / den
        for which, k, mag in (("p", 14, mag_p), ("m", 4, mag_m), ("v", 4, mag_v)):
            yield n, which, k, mag


def run_adamw(model, params, dtype, start, g, lr, step, beta1=BETA1, beta2=BETA2, wd=WD):
    """torch.optim.AdamW from model.py's configure_optimizers, from the
    state start (zero moments for the first step), one step on g."""
    import contextlib
    import io
    with torch.no_grad():
        for n, prm in params.items():
            prm.copy_(torch.tensor(start["p"][n], dtype=dtype))
    set_grads(params, g, dtype)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = model.configure_optimizers(wd, lr, (beta1, beta2), "cpu")
    if step > 1:
        for n, prm in params.items():
            opt.state[prm] = {"step": torch.tensor(float(step - 1)),
                              "exp_avg": torch.tensor(start["m"][n], dtype=dtype),
                              "exp_avg_sq": torch.tensor(start["v"][n], dtype=dtype)}
    opt.step()
    return {"p": {n: prm.detach().double().numpy() for n, prm in params.items()},
            "m": {n: opt.state[prm]["exp_avg"].double().numpy() for n, prm in params.items()},
            "v": {n: opt.state[prm]["exp_avg_sq"].double().numpy() for n, prm in params.items()}}


def optimizer(checkpoint, ours_text, d):
    """What `llamada_dump optimizer` computes, from torch itself: the
    schedule from train.py's get_lr; clipping from clip_grad_norm_ and the
    steps from torch.optim.AdamW as model.py's configure_optimizers builds
    it (its groups decide what decays), both in float64 on llamada's own
    float32 inputs, step 2 from llamada's step-1 state. Each element of
    llamada's results within gamma_k times a magnitude (above) of torch's
    float64 one; torch's float32 AdamW within the same bounds (a check on
    the oracle). Prints the worst ratio per tensor; scripts/check.ps1
    requires at most 1."""
    lines = [l.split() for l in open(ours_text)]

    # the schedule: train.py's own value, against llamada's double
    for w in (w for w in lines if w[0] == "lr" and len(w) == 4):
        ours = struct.unpack(">d", bytes.fromhex(w[3]))[0]
        theirs = lifted_get_lr(int(w[2]), min_lr=5e-5 if w[1] == "min_lr" else 0.0)
        print(f"lr {w[1]} {w[2]} ours {ours!r} theirs {theirs!r}")
    hexval = {(w[0], w[1]): struct.unpack(">d", bytes.fromhex(w[-1]))[0]
              for w in lines if w[0] in ("clip", "step")}

    model64 = load(checkpoint)[0].double()
    model32 = load(checkpoint)[0]
    shared = model64.output.weight is model64.tok_embeddings.weight
    p64, p32 = named_params(model64), named_params(model32)

    def files(name):
        return dict(read_gradients(f"{d}/{name}.bin", model32, shared))

    # Clipping: k = 2 over |g| c (the coefficient, rounded once from
    # double, and the product). The norm, summed in double, within 1e-12.
    def clip(step, max_norm):
        raw, ours = files(f"g{step}_raw"), files(f"g{step}")
        total, exact, c = clip_exact(p64, raw, max_norm)
        print(f"clip {step} ours {hexval[('clip', str(step))]!r} exact {total!r}")
        for n in p64:
            r, over = worst(ours[n], exact[n], 2, np.abs(raw[n]) * c)
            print(f"bound clip{step} {n} worst {r!r} over {over}")
        return ours

    weights = {n: prm.detach().double().numpy().copy() for n, prm in p64.items()}
    zeros = {n: np.zeros_like(a) for n, a in weights.items()}
    start = {"p": weights, "m": zeros, "v": zeros}
    for step, max_norm in ((1, 1.0), (2, 1000.0)):
        g = clip(step, max_norm)
        lr = hexval[("step", str(step))]
        exact = run_adamw(model64, p64, torch.float64, start, g, lr, step)
        pt32 = run_adamw(model32, p32, torch.float32, start, g, lr, step)
        ours = {w: files(f"step{step}.{w}") for w in ("p", "m", "v")}
        for n, which, k, mag in step_bounds(step, lr, (start["p"], start["m"], start["v"]), g, exact):
            r, over = worst(ours[which][n], exact[which][n], k, mag)
            print(f"adamw {step} {n} {which} worst {r!r} over {over}")
            r, over = worst(pt32[which][n], exact[which][n], k, mag)
            print(f"torch32 {step} {n} {which} worst {r!r} over {over}")
        # step 2 starts from llamada's own step-1 state
        start = {w: {n: a.astype(np.float64) for n, a in ours[w].items()} for w in ("p", "m", "v")}


# ---------------------------------------------------------------- training

def train_config(overrides):
    """The settings train.py's loop and evaluation use (lines 39-72),
    with lr_decay_iters = max_iters and min_lr = 0.0 as lines 82-83 fix
    them, overridden as configurator.py overrides them (lines 28-47):
    --key=value, the value through literal_eval, its type the default's."""
    from ast import literal_eval
    config = dict(batch_size=128, gradient_accumulation_steps=4, learning_rate=5e-4,
                  max_iters=100000, weight_decay=1e-1, beta1=0.9, beta2=0.95,
                  grad_clip=1.0, decay_lr=True, warmup_iters=1000,
                  eval_interval=2000, eval_iters=100, eval_only=False,
                  always_save_checkpoint=False)
    for arg in overrides:
        assert arg.startswith('--')
        key, val = arg.split('=')
        key = key[2:]
        if key in config:
            try:
                attempt = literal_eval(val)
            except (SyntaxError, ValueError):
                attempt = val
            assert type(attempt) == type(config[key])
            config[key] = attempt
        else:
            raise ValueError(f"Unknown config key: {key}")
    config["lr_decay_iters"] = config["max_iters"]
    config["min_lr"] = 0.0
    return config


def relerr(ours, exact):
    """|ours - exact| over |exact|, in L2 and at the largest element."""
    scale_2, scale_max = np.linalg.norm(exact), np.max(np.abs(exact))
    return (float(np.linalg.norm(ours - exact) / scale_2) if scale_2 else 0.0,
            float(np.max(np.abs(ours - exact)) / scale_max) if scale_max else 0.0)


def training(checkpoint, coefficients, shard, windows_file, val_shard, val_windows,
             ours_text, d, *overrides):
    """What `llamada_train train -dump` computes, iteration by iteration,
    each from llamada's own state before it (its weights and moments, as
    llamada wrote them): train.py's micro-steps (lines 268-282) on model.py
    in float64, made to compute llamada's forward as in gradients(), on
    the windows PretokDataset yields in that order (lines 210-223), give
    the exact gradient before clipping and each window's loss; clipping
    and the AdamW step as in optimizer(), on llamada's own gradient; the
    learning rate from train.py's get_lr. With the validation split
    (val_shard, val_windows), its evaluation (lines 240-266): where it
    evaluates, estimate_loss on the same model in float64, and whether it
    saves. The settings are train.py's with the --key=value overrides,
    read as its configurator reads them. Prints the errors; scripts/
    check.ps1 holds the tolerances."""
    import copy
    cfg = train_config(overrides)
    batch_size, accum = cfg["batch_size"], cfg["gradient_accumulation_steps"]
    model32, w = load(checkpoint)
    shared = model32.output.weight is model32.tok_embeddings.weight
    rope = read_rope(coefficients)
    hs, seq_len = model32.params.dim // model32.params.n_heads, model32.params.max_seq_len
    with torch.no_grad():
        model32.freqs_cos.copy_(torch.tensor(np.stack([rope[(hs, p)][0] for p in range(seq_len)])))
        model32.freqs_sin.copy_(torch.tensor(np.stack([rope[(hs, p)][1] for p in range(seq_len)])))
    for module in model32.modules():
        if type(module).__name__ == "RMSNorm":
            module.eps = float(np.float32(1e-5))
    model64 = copy.deepcopy(model32).double()
    p64 = named_params(model64)

    # the windows, as PretokDataset cuts them, and train.py's batches of them
    def read_windows(path, shard_path):
        """The windows file's max_seq_len and starts, all in the shard at
        shard_path: any "shard" line must name it."""
        with open(path, encoding="ascii") as f:
            lines = f.read().split("\n")
        for s in lines[1:]:
            if s.startswith("shard "):
                assert s[len("shard "):] == os.path.basename(shard_path), (path, s)
        return (int(lines[0].split()[1]),
                [int(s) for s in lines[1:] if s and not s.startswith("shard ")])

    max_seq_len, starts = read_windows(windows_file, shard)
    m = np.memmap(shard, dtype=np.uint16, mode="r")
    val_seq_len, val_starts = read_windows(val_windows, val_shard)
    assert val_seq_len == max_seq_len
    vm = np.memmap(val_shard, dtype=np.uint16, mode="r")

    def cut(mm, st, k):
        start = st[k]
        end = start + max_seq_len + 1
        chunk = torch.from_numpy((mm[start:end]).astype(np.int64))
        return chunk[:-1], chunk[1:]

    def iter_batches(mm=m, st=starts):  # Task.iter_batches: batch_size windows stacked
        k = 0
        while True:
            xs, ys = zip(*(cut(mm, st, k + b) for b in range(batch_size)))
            yield torch.stack(xs), torch.stack(ys)
            k += batch_size

    train_batch_iter = iter_batches()

    def estimate_loss(params):
        """train.py's estimate_loss (lines 216-231) at the weights params,
        in float64: for each split an iterator from its first batch,
        eval_iters batches, model.py's loss on each (raw_model.last_loss),
        their mean (math.fsum)."""
        with torch.no_grad():
            for n, prm in p64.items():
                prm.copy_(torch.tensor(params[n], dtype=torch.float64))
        out = {}
        for split, mm, st in (("train", m, starts), ("val", vm, val_starts)):
            batch_iter = iter_batches(mm, st)
            losses = []
            for k in range(cfg["eval_iters"]):
                X, Y = next(batch_iter)
                with torch.no_grad(), Patched():
                    model64(X, Y)
                losses.append(float(model64.last_loss))
            out[split] = math.fsum(losses) / len(losses)
        return out

    ours = [l.split() for l in open(ours_text)]
    # "iter <it> window <k> start <s> loss <l>", keyed by (it, k)
    ours_start = {(int(w[1]), int(w[3])): int(w[5]) for w in ours if w[:1] == ["iter"] and w[2] == "window"}
    ours_loss = {(int(w[1]), int(w[3])): float(w[7]) for w in ours if w[:1] == ["iter"] and w[2] == "window"}
    ours_step = {int(w[1]): w for w in ours if w[:1] == ["iter"] and w[2] == "lr"}

    def hexval(h):
        return struct.unpack(">d", bytes.fromhex(h))[0]

    # "iter <it> eval train <hex> val <hex>", and whether a "saving
    # checkpoint to" line came after it
    ours_eval, ours_saved, last = {}, set(), None
    for w in ours:
        if w[:1] == ["iter"] and w[2] == "eval":
            last = int(w[1])
            ours_eval[last] = {"train": hexval(w[4]), "val": hexval(w[6])}
        elif w[:2] == ["saving", "checkpoint"]:
            ours_saved.add(last)
    best_val_loss = 1e9  # train.py's, line 145

    def files(name):
        return dict(read_gradients(f"{d}/{name}.bin", model32, shared))

    def gradient_at(params, micro_batches):
        """train.py's micro-steps at the weights params: the gradient they
        leave, and each window's loss."""
        with torch.no_grad():
            for n, prm in p64.items():
                prm.copy_(torch.tensor(params[n], dtype=torch.float64))
        model64.zero_grad(set_to_none=True)
        losses = []
        for X, Y in micro_batches:
            with Patched():
                logits = model64(X, Y)
                loss = model64.last_loss
                loss = loss / accum
            loss.backward()
            for b in range(len(X)):
                losses.append(float(F.cross_entropy(logits[b].detach(), Y[b])))
        return {n: p.grad.detach().numpy().copy() for n, p in p64.items()}, losses

    weights = {n: prm.detach().double().numpy().copy() for n, prm in p64.items()}
    zeros = {n: np.zeros_like(a) for n, a in weights.items()}
    start = {"p": weights, "m": zeros, "v": zeros}
    first_window = 1
    for it in sorted(ours_step):
        # the evaluation, at the top of the iteration (lines 240-266)
        evaluates = it % cfg["eval_interval"] == 0
        print(f"evaluated {it} ours {int(it in ours_eval)} theirs {int(evaluates)}")
        if evaluates and it in ours_eval:
            losses = estimate_loss(start["p"])
            for split in ("train", "val"):
                print(f"eval {it} {split} ours {ours_eval[it][split]!r} exact {losses[split]!r}")
            # train.py's line (line 244), its losses llamada's: Python's formatting
            print(f"format {it} step {it}: train loss {ours_eval[it]['train']:.4f}, "
                  f"val loss {ours_eval[it]['val']:.4f}")
            better = losses["val"] < best_val_loss
            saved = (better or cfg["always_save_checkpoint"]) and it > 0
            print(f"saved {it} ours {int(it in ours_saved)} theirs {int(saved)} "
                  f"better {int(better)} gap {abs(losses['val'] - best_val_loss)!r}")
            if better or cfg["always_save_checkpoint"]:
                best_val_loss = losses["val"]
        micro = [next(train_batch_iter) for _ in range(accum)]
        exact, losses = gradient_at(start["p"], micro)
        for j, l in enumerate(losses):
            k = first_window + j
            # where llamada's window k of this iteration started (-1: it
            # read no window k), and where train.py's does
            print(f"start {it} {k} ours {ours_start.get((it, k), -1)} theirs {starts[k - 1]}")
            if (it, k) in ours_loss:
                print(f"loss {it} {k} ours {ours_loss[(it, k)]!r} exact {l!r}")
        first_window += len(losses)
        raw = files(f"iter{it}.g_raw")
        for n in p64:
            l2, mx = relerr(raw[n], exact[n])
            print(f"grad {it} {n} l2 {l2!r} max {mx!r}")
        exact_norm = math.sqrt(math.fsum(float(np.sum(e * e)) for e in exact.values()))
        ours_norm = hexval(ours_step[it][5])
        print(f"norm {it} ours {ours_norm!r} exact {exact_norm!r}")
        if it > 0:
            # what the step changed: the same micro-steps at the checkpoint's
            # weights, against the exact gradient at llamada's
            before, _ = gradient_at(weights, micro)
            diff = math.sqrt(math.fsum(float(np.sum((exact[n] - before[n]) ** 2)) for n in p64))
            print(f"moved {it} {diff / exact_norm!r}")

        # clipping, on llamada's own gradient
        if cfg["grad_clip"] != 0.0:
            total, clipped, c = clip_exact(p64, raw, cfg["grad_clip"])
            print(f"clip {it} ours {ours_norm!r} exact {total!r} coefficient {c!r} "
                  f"ours_clipped {ours_step[it][7]}")
            g = files(f"iter{it}.g")
            for n in p64:
                r, over = worst(g[n], clipped[n], 2, np.abs(raw[n]) * c)
                print(f"bound clip{it} {n} worst {r!r} over {over}")
        else:
            g = raw

        # the learning rate, train.py's get_lr (or learning_rate)
        lr = hexval(ours_step[it][3])
        theirs = (lifted_get_lr(it, cfg["learning_rate"], cfg["warmup_iters"],
                                cfg["lr_decay_iters"], cfg["min_lr"])
                  if cfg["decay_lr"] else cfg["learning_rate"])
        print(f"lr {it} ours {lr!r} theirs {theirs!r}")

        # AdamW from llamada's state before, on its clipped gradient
        after = run_adamw(model64, p64, torch.float64, start, g, lr, it + 1,
                          cfg["beta1"], cfg["beta2"], cfg["weight_decay"])
        ours_after = {x: files(f"iter{it}.{x}") for x in ("p", "m", "v")}
        for n, which, k, mag in step_bounds(it + 1, lr, (start["p"], start["m"], start["v"]), g, after,
                                            cfg["beta1"], cfg["beta2"], EPS, cfg["weight_decay"]):
            r, over = worst(ours_after[which][n], after[which][n], k, mag)
            print(f"adamw {it} {n} {which} worst {r!r} over {over}")
        start = {x: {n: a.astype(np.float64) for n, a in ours_after[x].items()} for x in ("p", "m", "v")}


# -------------------------------------------------------------- validation


def validation(checkpoint, shard, windows_file):
    """train.py's estimate_loss on the windows `llamada_train eval` reads:
    each window as tinystories.py's PretokDataset cuts it (lines 210-222:
    the shard as np.uint16, x = chunk[:-1], y = chunk[1:]) and model.py's
    loss on it, raw_model.last_loss, one window to a batch; then their
    mean."""
    model, _ = load(checkpoint)
    with open(windows_file, encoding="ascii") as f:
        lines = f.read().split("\n")
    max_seq_len = int(lines[0].split()[1])
    starts = [int(s) for s in lines[1:] if s]
    m = np.memmap(shard, dtype=np.uint16, mode="r")
    losses = []
    with torch.no_grad():
        for k, start in enumerate(starts, 1):
            end = start + max_seq_len + 1
            chunk = torch.from_numpy((m[start:end]).astype(np.int64))
            x = chunk[:-1]
            y = chunk[1:]
            model(x.unsqueeze(0), y.unsqueeze(0))
            losses.append(float(model.last_loss))
            print(f"window {k} start {start} loss {losses[-1]:.8E}")
    mean = math.fsum(losses) / len(losses)
    print(f"mean {mean:.8E} windows {len(losses)}")


# ------------------------------------------------------------ the windows


def pretok(folder, count):
    """The first `count` windows train.py's training batches read, as
    tinystories.py's own PretokDataset yields them (split "train", no
    DataLoader workers, no DDP), from the shards in folder, which must be
    named TinyStories_all_data as tinystories.py names it: "window <k>
    ids ..." with x's ids and y's last, the window's max_seq_len + 1 ids.
    tinystories.py imports requests, tqdm and sentencepiece, which
    PretokDataset doesn't use; stand-ins take the place of those not
    installed."""
    import contextlib
    import types
    for name in ("requests", "tqdm", "sentencepiece"):
        try:
            __import__(name)
        except ImportError:
            stub = types.ModuleType(name)
            stub.tqdm = lambda *args, **kwargs: None
            stub.SentencePieceProcessor = object
            sys.modules[name] = stub
    import tinystories
    folder = os.path.abspath(folder)
    assert os.path.basename(folder) == "TinyStories_all_data"
    tinystories.DATA_CACHE_DIR = os.path.dirname(folder)
    ds = tinystories.PretokDataset("train", 256, 32000, "llama2")
    it = iter(ds)
    for k in range(1, count + 1):
        with contextlib.redirect_stdout(sys.stderr):  # its "Created a PretokDataset"
            x, y = next(it)
        ids = [int(v) for v in x] + [int(y[-1])]
        print(f"window {k} ids " + " ".join(str(v) for v in ids))


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 4 and sys.argv[1] == "loss":
        loss(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "backward":
        backward(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 7 and sys.argv[1] == "gradients":
        gradients(*sys.argv[2:])
    elif len(sys.argv) == 5 and sys.argv[1] == "optimizer":
        optimizer(*sys.argv[2:])
    elif len(sys.argv) == 5 and sys.argv[1] == "validation":
        validation(*sys.argv[2:])
    elif len(sys.argv) >= 10 and sys.argv[1] == "training":
        training(*sys.argv[2:])
    elif len(sys.argv) == 4 and sys.argv[1] == "pretok":
        pretok(sys.argv[2], int(sys.argv[3]))
    else:
        sys.exit("usage: python tools/torch_ref.py loss <checkpoint.bin> <sequences.txt>\n"
                 "       python tools/torch_ref.py backward <checkpoint.bin> <rope_coefficients.txt>\n"
                 "       python tools/torch_ref.py validation <checkpoint.bin> <shard.bin> <windows.txt>")
