/* ref_dump.c - print run.c's results as exact bit patterns, one subcommand
 * per piece of the port.
 *
 * Output matches `llamada_dump <piece> <ckpt>` line for line, so each Ada
 * piece can be checked against run.c itself (scripts/check.ps1). run.c is
 * included unmodified; its main() is renamed so this file can supply its
 * own, and the dumps call run.c's own functions with the same arguments
 * forward() passes. The lines it lifts from run.c are llama2.c's, under
 * its MIT license (see LICENSE-llama2.c).
 */
#define __USE_MINGW_ANSI_STDIO 1 /* C99 printf on MinGW */
#define main llama2c_main
#include "../ref/llama2.c/run.c"
#undef main

#include <inttypes.h>
#include <stdint.h>

static uint32_t bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

/* ---------------------------------------------------------------- weights */

/* first and last element, plus the wrap-around sum of all bit patterns */
static void tensor(const char *name, const float *p, size_t n) {
    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++) sum += bits(p[i]);
    printf("tensor %s first=%08" PRIX32 " last=%08" PRIX32 " bitsum=%" PRIu64 "\n",
           name, bits(p[0]), bits(p[n - 1]), sum);
}

/* element (l, r, c) of a stack of row-major (rows, cols) matrices */
static void probe(const char *name, const float *p, size_t rows, size_t cols,
                  unsigned l, unsigned r, unsigned c) {
    printf("probe %s[%u][%u][%u]=%08" PRIX32 "\n", name, l, r, c,
           bits(p[(size_t)l * rows * cols + (size_t)r * cols + c]));
}

static void dump_weights(Transformer *t) {
    Config *p = &t->config;
    TransformerWeights *w = &t->weights;
    size_t L = p->n_layers, D = p->dim, H = p->hidden_dim, V = p->vocab_size;
    size_t KV = (size_t)p->dim * p->n_kv_heads / p->n_heads;
    int shared = w->wcls == w->token_embedding_table;

    printf("config dim=%d hidden_dim=%d n_layers=%d n_heads=%d n_kv_heads=%d"
           " vocab_size=%d seq_len=%d shared=%d\n",
           p->dim, p->hidden_dim, p->n_layers, p->n_heads, p->n_kv_heads,
           p->vocab_size, p->seq_len, shared);

    /* same order as the file, per-layer tensors across all layers */
    tensor("token_embedding", w->token_embedding_table, V * D);
    tensor("rms_att", w->rms_att_weight, L * D);
    tensor("wq", w->wq, L * D * D);
    tensor("wk", w->wk, L * KV * D);
    tensor("wv", w->wv, L * KV * D);
    tensor("wo", w->wo, L * D * D);
    tensor("rms_ffn", w->rms_ffn_weight, L * D);
    tensor("w1", w->w1, L * H * D);
    tensor("w2", w->w2, L * D * H);
    tensor("w3", w->w3, L * H * D);
    tensor("rms_final", w->rms_final_weight, D);
    tensor("wcls", w->wcls, V * D);

    /* shapes are (rows, cols) = (outputs, inputs), as in forward()'s
     * matmul calls; probing both (1,0) and (0,1) catches a transpose */
    unsigned l = L > 1 ? 1 : 0;
    probe("token_embedding", w->token_embedding_table, V, D, 0, 1, 0);
    probe("token_embedding", w->token_embedding_table, V, D, 0, 0, 1);
    probe("wq", w->wq, D, D, l, 1, 0);   probe("wq", w->wq, D, D, l, 0, 1);
    probe("wk", w->wk, KV, D, l, 1, 0);  probe("wk", w->wk, KV, D, l, 0, 1);
    probe("wv", w->wv, KV, D, l, 1, 0);  probe("wv", w->wv, KV, D, l, 0, 1);
    probe("wo", w->wo, D, D, l, 1, 0);   probe("wo", w->wo, D, D, l, 0, 1);
    probe("w1", w->w1, H, D, l, 1, 0);   probe("w1", w->w1, H, D, l, 0, 1);
    probe("w2", w->w2, D, H, l, 1, 0);   probe("w2", w->w2, D, H, l, 0, 1);
    probe("w3", w->w3, H, D, l, 1, 0);   probe("w3", w->w3, H, D, l, 0, 1);

    /* the Ada side repeats the fingerprints through its typed loader
     * (Llamada.Engine.Load); C prints its own again under those names */
    printf("typed shared=%d\n", shared);
    tensor("typed_token_embedding", w->token_embedding_table, V * D);
    tensor("typed_rms_att", w->rms_att_weight, L * D);
    tensor("typed_wq", w->wq, L * D * D);
    tensor("typed_wk", w->wk, L * KV * D);
    tensor("typed_wv", w->wv, L * KV * D);
    tensor("typed_wo", w->wo, L * D * D);
    tensor("typed_rms_ffn", w->rms_ffn_weight, L * D);
    tensor("typed_w1", w->w1, L * H * D);
    tensor("typed_w2", w->w2, L * D * H);
    tensor("typed_w3", w->w3, L * H * D);
    tensor("typed_rms_final", w->rms_final_weight, D);
    tensor("typed_wcls", w->wcls, V * D);
}

/* -------------------------------------------------------- math, kernels */

/* every element's bits, eight per line */
static void vec(const char *name, const float *v, int n) {
    for (int i = 0; i < n; i += 8) {
        printf("%s[%d]", name, i);
        for (int j = i; j < n && j < i + 8; j++) printf(" %08" PRIX32, bits(v[j]));
        printf("\n");
    }
}

/* the same for doubles */
static void vec64(const char *name, const double *v, int n) {
    for (int i = 0; i < n; i += 8) {
        printf("%s[%d]", name, i);
        for (int j = i; j < n && j < i + 8; j++) {
            uint64_t u;
            memcpy(&u, &v[j], 8);
            printf(" %016" PRIX64, u);
        }
        printf("\n");
    }
}

static const char *tag(char *buf, size_t size, int token, const char *what) {
    snprintf(buf, size, "tok%d.%s", token, what);
    return buf;
}

static void dump_math(Transformer *t) {
    TransformerWeights *w = &t->weights;
    int dim = t->config.dim;
    float *in = calloc(3 * dim, sizeof(float));
    float *out = calloc(3 * dim, sizeof(float));

    /* positive values spanning several magnitudes: an embedding row,
     * norm weights and a w1 row (layer 0, row 0) */
    for (int k = 0; k < dim; k++) {
        in[k] = fabsf(w->token_embedding_table[1 * dim + k]);
        in[dim + k] = fabsf(w->rms_att_weight[k]);
        in[2 * dim + k] = fabsf(w->w1[k]);
    }
    for (int k = 0; k < 3 * dim; k++) out[k] = sqrtf(in[k]);
    vec("sqrt", out, 3 * dim);

    /* the other functions take inputs built from integers by exact
     * operations (dividing by powers of two), identical on both sides */

    /* exp over [-32, 32) in steps of 1/64 */
    float *r = calloc(5120, sizeof(float));
    for (int k = 0; k < 4096; k++) r[k] = expf((float)(k - 2048) / 64.0f);
    vec("exp", r, 4096);

    /* exp over [80, 128) in steps of 1/16, across the overflow at ~88.72 */
    for (int k = 0; k < 768; k++) r[k] = expf((float)(1280 + k) / 16.0f);
    vec("exp_edge", r, 768);

    /* sigmoid as SwiGLU computes it, over [-128, 128) in steps of 1/4 */
    for (int k = 0; k < 1024; k++) {
        float x = (float)(k - 512) / 4.0f;
        r[k] = 1.0f / (1.0f + expf(-x));
    }
    vec("sigmoid", r, 1024);

    /* pow as RoPE uses it, 10000 ** (hd / hs), head sizes 32, 48, 64, 128 */
    int sizes[4] = {32, 48, 64, 128}, n = 0;
    for (int s = 0; s < 4; s++)
        for (int hd = 0; hd < sizes[s]; hd += 2)
            r[n++] = powf(10000.0f, hd / (float)sizes[s]);
    vec("pow", r, n);

    /* cos and sin on three grids: k / 2^20 and k / 2^14 (512 each),
     * then k / 16 up to 256 */
    float *a = calloc(5120, sizeof(float));
    for (int k = 0; k < 512; k++) {
        a[k] = (float)k / 1048576.0f;
        a[512 + k] = (float)k / 16384.0f;
    }
    for (int k = 0; k < 4096; k++) a[1024 + k] = (float)k / 16.0f;
    for (int k = 0; k < 5120; k++) r[k] = cosf(a[k]);
    vec("cos", r, 5120);
    for (int k = 0; k < 5120; k++) r[k] = sinf(a[k]);
    vec("sin", r, 5120);

    /* C's (float) conversion of a double, for -t and -p (llamada's
     * To_Real), on doubles it can represent: ties to even, FLT_MAX, the
     * largest double that still rounds to FLT_MAX, subnormals, underflow.
     * Beyond that C gives infinity and To_Real FLT_MAX, by design. */
    double dbl[14] = {1.0, 1.0 + 0x1p-24, 1.0 + 3 * 0x1p-24, 0.1, 0.9,
                      1.0 / 3.0, 0x1.fffffep127, 0x1p128 - 0x1p103 - 0x1p102,
                      0x1p-149, 0x1p-150, 0x1.8p-150, 1e-46, -0.9,
                      -0x1.fffffep127};
    for (int k = 0; k < 14; k++) r[k] = (float)dbl[k];
    vec("to_real", r, 14);

    /* whether x / y is finite in float (llamada's Quotient_Is_Finite),
     * around the overflow point, as bit patterns: 1.0 for finite */
    uint32_t qx[9] = {0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF, 0x3F800000, 0x3F800000,
                      0xFF7FFFFF, 0x00000000, 0x41A00000, 0xC0400000};
    uint32_t qy[9] = {0x3F800000, 0x3F7FFFFF, 0x3F000000, 0x00400000, 0x00200000,
                      0x3F000000, 0x00000001, 0x000116C2, 0x006CE3EE};
    for (int k = 0; k < 9; k++) {
        float x, y;
        memcpy(&x, &qx[k], 4);
        memcpy(&y, &qy[k], 4);
        r[k] = isfinite(x / y) ? 1.0f : 0.0f;
    }
    vec("quotient_finite", r, 9);

    /* RoPE's angle as forward() computes it, pos * (1 / powf (10000,
     * head_dim / head_size)) (llamada's Math.Rope_Angle), for the head
     * sizes above and positions 1, 7, 255 and 4095 */
    {
        int poss[4] = {1, 7, 255, 4095};
        n = 0;
        for (int s = 0; s < 4; s++)
            for (int hd = 0; hd < sizes[s]; hd += 2)
                for (int q = 0; q < 4; q++) {
                    float freq = 1.0f / powf(10000.0f, hd / (float)sizes[s]);
                    r[n++] = poss[q] * freq;
                }
        vec("rope_angle", r, n);
    }

    /* logf (llamada's Math.Log, for the loss), on float bit patterns:
     * [1, 32768) in steps of 30720 patterns, the 256 floats from 1.0 up and
     * the 256 below it, and (0, 1) from the smallest normal float in steps
     * of 0x3F0000 */
    {
        uint32_t u[4864];
        n = 0;
        for (int k = 0; k < 4096; k++) u[n++] = 0x3F800000u + (uint32_t)k * 30720u;
        for (int k = 0; k < 256; k++) u[n++] = 0x3F800000u + (uint32_t)k;
        for (int k = 0; k < 256; k++) u[n++] = 0x3F7FFFFFu - (uint32_t)k;
        for (int k = 0; k < 256; k++) u[n++] = 0x00800000u + (uint32_t)k * 0x3F0000u;
        for (int k = 0; k < n; k++) {
            float x;
            memcpy(&x, &u[k], 4);
            r[k] = logf(x);
        }
        vec("log", r, n);
    }

    /* pow and cos in double (llamada's Math.Long_Pow and Long_Cos, for the
     * optimizer): AdamW's beta ** step for four betas and ten steps, then
     * (1 - 0.95 ** step) ** 0.5 for the same steps; train.py's
     * cos (pi * ratio) for ratios k / 4096 from 0 to 1 */
    {
        double betas[4] = {0.9, 0.95, 0.99, 0.999};
        double steps[10] = {1, 2, 3, 4, 5, 10, 100, 1000, 10000, 100000};
        double d[4097];
        n = 0;
        for (int b = 0; b < 4; b++)
            for (int s = 0; s < 10; s++) d[n++] = pow(betas[b], steps[s]);
        for (int s = 0; s < 10; s++) d[n++] = pow(1.0 - pow(0.95, steps[s]), 0.5);
        vec64("long_pow", d, n);
        for (int k = 0; k <= 4096; k++) d[k] = cos(3.14159265358979323846 * (k / 4096.0));
        vec64("long_cos", d, 4097);
        /* sqrt in double (Math.Long_Sqrt, clipping's norm), on k ** 3 / 7
         * for k from 0 to 1023 */
        for (int k = 0; k < 1024; k++) d[k] = sqrt((double)k * k * k / 7.0);
        vec64("long_sqrt", d, 1024);
    }

    free(in);
    free(out);
    free(r);
    free(a);
}

/* RoPE exactly as forward() does it inline (run.c lines 264-279), lifted
 * into a function: s->q and s->k became the q and k parameters, and the
 * convenience variables forward() declares became the other ones. */
static void rope(float *q, float *k, int pos, int dim, int kv_dim, int head_size) {
    for (int i = 0; i < dim; i+=2) {
        int head_dim = i % head_size;
        float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
        float val = pos * freq;
        float fcr = cosf(val);
        float fci = sinf(val);
        int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
        for (int v = 0; v < rotn; v++) {
            float* vec = v == 0 ? q : k; // the vector to rotate (query or key)
            float v0 = vec[i];
            float v1 = vec[i+1];
            vec[i]   = v0 * fcr - v1 * fci;
            vec[i+1] = v0 * fci + v1 * fcr;
        }
    }
}

/* RoPE's cosines and sines as forward() computes them, for the backward
 * piece's oracle (tools/torch_ref.py), which can't reproduce powf, cosf and
 * sinf bit for bit. rope() above turns pairs (1, 0) into (1 fcr - 0 fci,
 * 1 fci + 0 fcr), which is (fcr, fci) exactly. For the model's head size
 * and 8 (llamada_dump's hand-built case), at every position. */
static void dump_rope_coefficients(Transformer *t) {
    Config *p = &t->config;
    int sizes[2] = {p->dim / p->n_heads, 8};
    for (int s = 0; s < 2; s++) {
        int hs = sizes[s];
        float *v = malloc(hs * sizeof(float));
        for (int pos = 0; pos < p->seq_len; pos++) {
            for (int i = 0; i < hs; i += 2) {
                v[i] = 1.0f;
                v[i + 1] = 0.0f;
            }
            rope(v, v, pos, hs, 0, hs);  /* kv_dim 0: only q turns */
            char name[64];
            snprintf(name, sizeof name, "rope.hs%d.p%d", hs, pos);
            vec(name, v, hs);
        }
        free(v);
    }
}

/* Multihead attention exactly as forward() does it inline (run.c lines
 * 281-319), lifted into a function: s->q, s->att, s->xb, s->key_cache and
 * s->value_cache became parameters, and so did p->n_heads, p->seq_len and
 * forward()'s convenience variables. */
static void attention(float *s_q, float *s_att, float *s_xb,
                      float *key_cache, float *value_cache, int pos,
                      int n_heads, int seq_len, int kv_dim, int kv_mul,
                      int head_size, int loff) {
        // multihead attention. iterate over all heads
        int h;
        #pragma omp parallel for private(h)
        for (h = 0; h < n_heads; h++) {
            // get the query vector for this head
            float* q = s_q + h * head_size;
            // attention scores for this head
            float* att = s_att + h * seq_len;
            // iterate over all timesteps, including the current one
            for (int t = 0; t <= pos; t++) {
                // get the key vector for this head and at this timestep
                float* k = key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // calculate the attention score as the dot product of q and k
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score /= sqrtf(head_size);
                // save the score to the attention buffer
                att[t] = score;
            }

            // softmax the scores to get attention weights, from 0..pos inclusively
            softmax(att, pos + 1);

            // weighted sum of the values, store back into xb
            float* xb = s_xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                // get the value vector for this head and at this timestep
                float* v = value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // get the attention weight for this timestep
                float a = att[t];
                // accumulate the weighted value into xb
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }
}

/* SwiGLU exactly as forward() does it inline (run.c lines 337-345),
 * lifted into a function: s->hb and s->hb2 became parameters. */
static void swiglu(float *s_hb, float *s_hb2, int hidden_dim) {
        // SwiGLU non-linearity
        for (int i = 0; i < hidden_dim; i++) {
            float val = s_hb[i];
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= (1.0f / (1.0f + expf(-val)));
            // elementwise multiply with w3(x)
            val *= s_hb2[i];
            s_hb[i] = val;
        }
}

static void dump_kernels(Transformer *t) {
    Config *p = &t->config;
    TransformerWeights *w = &t->weights;
    /* the same convenience variables forward() declares */
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int hidden_dim = p->hidden_dim;
    unsigned long long l = p->n_layers > 1 ? 1 : 0;

    float *x = calloc(dim, sizeof(float));
    float *xb = calloc(dim, sizeof(float));
    float *y = calloc(dim, sizeof(float));
    float *q = calloc(dim, sizeof(float));
    float *k = calloc(kv_dim, sizeof(float));
    float *hb = calloc(hidden_dim, sizeof(float));
    float *logits = calloc(p->vocab_size, sizeof(float));
    float *big_x = calloc(dim + 10, sizeof(float));
    float *big_out = calloc(dim + 12, sizeof(float));
    float *hb2 = calloc(hidden_dim, sizeof(float));
    int tokens[2] = {1, p->vocab_size - 1};
    char name[64];

    int seq = p->seq_len;
    int head_size = dim / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    float *keys = calloc((size_t)seq * kv_dim, sizeof(float));
    float *values = calloc((size_t)seq * kv_dim, sizeof(float));
    float *att = calloc((size_t)p->n_heads * seq, sizeof(float));

    /* key and value caches from embedding rows: keys from row 100 + t
     * times 16 (exact), values from row 1000 + t */
    for (int t = 0; t < seq; t++)
        for (int k2 = 0; k2 < kv_dim; k2++) {
            keys[(size_t)t * kv_dim + k2] =
                w->token_embedding_table[(size_t)((100 + t) % p->vocab_size) * dim + k2] * 16.0f;
            values[(size_t)t * kv_dim + k2] =
                w->token_embedding_table[(size_t)((1000 + t) % p->vocab_size) * dim + k2];
        }

    for (int i = 0; i < 2; i++) {
        int token = tokens[i];
        memcpy(x, w->token_embedding_table + token * dim, dim * sizeof(*x));

        /* each kernel fed from the (already verified) weights */
        rmsnorm(xb, x, w->rms_att_weight + l*dim, dim);
        vec(tag(name, sizeof name, token, "rmsnorm_att"), xb, dim);

        memcpy(y, x, dim * sizeof(*y));
        rmsnorm(y, y, w->rms_final_weight, dim);
        vec(tag(name, sizeof name, token, "rmsnorm_final_inplace"), y, dim);

        matmul(q, x, w->wq + l*dim*dim, dim, dim);
        vec(tag(name, sizeof name, token, "matmul_wq"), q, dim);
        matmul(k, x, w->wk + l*dim*kv_dim, dim, kv_dim);
        vec(tag(name, sizeof name, token, "matmul_wk"), k, kv_dim);
        matmul(hb, x, w->w1 + l*dim*hidden_dim, dim, hidden_dim);
        vec(tag(name, sizeof name, token, "matmul_w1"), hb, hidden_dim);
        matmul(logits, x, w->wcls, p->dim, p->vocab_size);
        vec(tag(name, sizeof name, token, "matmul_wcls"), logits, p->vocab_size);

        /* chained, as in forward(): the attention norm feeds wq */
        matmul(q, xb, w->wq + l*dim*dim, dim, dim);
        vec(tag(name, sizeof name, token, "chain_wq"), q, dim);

        /* inputs and outputs away from index 0; each must equal its
         * plain case above */
        memcpy(big_x + 5, x, dim * sizeof(*x));
        matmul(big_out + 7, big_x + 5, w->wq + l*dim*dim, dim, dim);
        vec(tag(name, sizeof name, token, "slice_wq"), big_out + 7, dim);
        rmsnorm(big_out + 7, big_x + 5, w->rms_att_weight + l*dim, dim);
        vec(tag(name, sizeof name, token, "slice_rmsnorm_att"), big_out + 7, dim);
        rmsnorm(big_x + 5, big_x + 5, w->rms_final_weight, dim);
        vec(tag(name, sizeof name, token, "slice_rmsnorm_final_inplace"), big_x + 5, dim);

        /* softmax over the row scaled by 256 (exact) */
        for (int j = 0; j < dim; j++) y[j] = x[j] * 256.0f;
        softmax(y, dim);
        vec(tag(name, sizeof name, token, "softmax_row"), y, dim);

        /* one score, as at position 0, away from index 0; must be 1.0 */
        big_x[5] = x[0];
        softmax(big_x + 5, 1);
        vec(tag(name, sizeof name, token, "softmax_one"), big_x + 5, 1);

        /* chained, as in sampling: softmax over the logits above */
        softmax(logits, p->vocab_size);
        vec(tag(name, sizeof name, token, "chain_softmax_logits"), logits, p->vocab_size);

        /* RoPE at several positions, each from fresh inputs: q is the row,
         * k the first kv_dim values of embedding row 2 */
        int positions[6] = {0, 1, 2, 3, 100, p->seq_len - 1};
        for (int j = 0; j < 6; j++) {
            char what[32];
            memcpy(q, x, dim * sizeof(*q));
            memcpy(k, w->token_embedding_table + 2 * dim, kv_dim * sizeof(*k));
            rope(q, k, positions[j], dim, kv_dim, dim / p->n_heads);
            snprintf(what, sizeof what, "rope_q.p%d", positions[j]);
            vec(tag(name, sizeof name, token, what), q, dim);
            snprintf(what, sizeof what, "rope_k.p%d", positions[j]);
            vec(tag(name, sizeof name, token, what), k, kv_dim);
        }

        /* softmax and RoPE on slices away from index 0; each must equal
         * its plain case above (softmax_row, rope_q.p2 and rope_k.p2) */
        for (int j = 0; j < dim; j++) big_x[5 + j] = x[j] * 256.0f;
        softmax(big_x + 5, dim);
        vec(tag(name, sizeof name, token, "slice_softmax_row"), big_x + 5, dim);

        memcpy(big_x + 5, x, dim * sizeof(*x));
        memcpy(big_out + 7, w->token_embedding_table + 2 * dim, kv_dim * sizeof(float));
        rope(big_x + 5, big_out + 7, 2, dim, kv_dim, dim / p->n_heads);
        vec(tag(name, sizeof name, token, "slice_rope_q.p2"), big_x + 5, dim);
        vec(tag(name, sizeof name, token, "slice_rope_k.p2"), big_out + 7, kv_dim);

        /* attention at several positions, q the row times 16; prints the
         * output and each head's softmaxed weights */
        for (int j = 0; j < dim; j++) q[j] = x[j] * 16.0f;
        int apos[4] = {0, 1, 7, seq - 1};
        for (int j = 0; j < 4; j++) {
            char what[48];
            attention(q, att, xb, keys, values, apos[j], p->n_heads, seq,
                      kv_dim, kv_mul, head_size, 0);
            snprintf(what, sizeof what, "attn_out.p%d", apos[j]);
            vec(tag(name, sizeof name, token, what), xb, dim);
            for (int h = 0; h < p->n_heads; h++) {
                snprintf(what, sizeof what, "attn_w.p%d.h%d", apos[j], h);
                vec(tag(name, sizeof name, token, what), att + h * seq, apos[j] + 1);
            }
        }

        /* SwiGLU chained as in forward(): gate w1 x, up w3 x */
        matmul(hb, x, w->w1 + l*dim*hidden_dim, dim, hidden_dim);
        matmul(hb2, x, w->w3 + l*dim*hidden_dim, dim, hidden_dim);
        swiglu(hb, hb2, hidden_dim);
        vec(tag(name, sizeof name, token, "chain_swiglu"), hb, hidden_dim);
    }

    /* w2 takes hidden_dim inputs; use row 0 of w2 itself as the input */
    float *xh = w->w2 + l*dim*hidden_dim;
    matmul(y, xh, w->w2 + l*dim*hidden_dim, hidden_dim, dim);
    vec("matmul_w2", y, dim);

    /* softmax at vocabulary size: embedding column 0, times 64 */
    for (int t = 0; t < p->vocab_size; t++)
        logits[t] = w->token_embedding_table[(size_t)t * dim] * 64.0f;
    softmax(logits, p->vocab_size);
    vec("softmax_vocab", logits, p->vocab_size);

    /* RoPE with fewer key heads than query heads (multi-query): k covers
     * two heads, so the rest of q is rotated alone. x still holds the
     * last token's row. */
    if (p->n_heads >= 2) {
        int head_size = dim / p->n_heads;
        float *k2 = calloc(2 * head_size, sizeof(float));
        memcpy(q, x, dim * sizeof(*q));
        memcpy(k2, w->token_embedding_table + 2 * dim, 2 * head_size * sizeof(*k2));
        rope(q, k2, 7, dim, 2 * head_size, head_size);
        vec("rope_mqa_q.p7", q, dim);
        vec("rope_mqa_k.p7", k2, 2 * head_size);
        free(k2);
    }

    /* SwiGLU fed from the weights: gate is w2 row 0 times 256 (exact),
     * up is w2 row 1 */
    for (int j = 0; j < hidden_dim; j++) {
        hb[j] = w->w2[l*dim*hidden_dim + j] * 256.0f;
        hb2[j] = w->w2[l*dim*hidden_dim + hidden_dim + j];
    }
    swiglu(hb, hb2, hidden_dim);
    vec("swiglu", hb, hidden_dim);

    /* the Ada side repeats this on slices away from index 0; C has no
     * bounds to move, so the same call is printed under that name */
    for (int j = 0; j < hidden_dim; j++) {
        hb[j] = w->w2[l*dim*hidden_dim + j] * 256.0f;
        hb2[j] = w->w2[l*dim*hidden_dim + hidden_dim + j];
    }
    swiglu(hb, hb2, hidden_dim);
    vec("slice_swiglu", hb, hidden_dim);

    /* SwiGLU over [-128, 128) in steps of 1/4 with up = 1: silu itself,
     * through the overflow of expf(-x) below about -88.72 */
    {
        float *gate = calloc(1024, sizeof(float));
        float *up = calloc(1024, sizeof(float));
        for (int j = 0; j < 1024; j++) {
            gate[j] = (float)(j - 512) / 4.0f;
            up[j] = 1.0f;
        }
        swiglu(gate, up, 1024);
        vec("swiglu_grid", gate, 1024);
        free(gate);
        free(up);
    }

    /* grouped-query attention: two key/value heads shared by all query
     * heads (columns 0 .. 2*head_size-1 of the caches above) */
    if (p->n_heads % 2 == 0) {
        int kv2 = 2 * head_size;
        float *keys2 = calloc((size_t)seq * kv2, sizeof(float));
        float *values2 = calloc((size_t)seq * kv2, sizeof(float));
        for (int t = 0; t < seq; t++)
            for (int j = 0; j < kv2; j++) {
                keys2[(size_t)t * kv2 + j] = keys[(size_t)t * kv_dim + j];
                values2[(size_t)t * kv2 + j] = values[(size_t)t * kv_dim + j];
            }
        for (int j = 0; j < dim; j++) q[j] = x[j] * 16.0f;
        attention(q, att, xb, keys2, values2, 7, p->n_heads, seq, kv2,
                  p->n_heads / 2, head_size, 0);
        vec("attn_gqa_out.p7", xb, dim);
        for (int h = 0; h < p->n_heads; h++) {
            char what[32];
            snprintf(what, sizeof what, "attn_gqa_w.p7.h%d", h);
            vec(what, att + h * seq, 8);
        }
        free(keys2);
        free(values2);
    }

    /* the Ada side repeats attention at position 7 (last token) with
     * every array away from index 0; C prints the same call under that
     * name */
    for (int j = 0; j < dim; j++) q[j] = x[j] * 16.0f;
    attention(q, att, xb, keys, values, 7, p->n_heads, seq, kv_dim, kv_mul,
              head_size, 0);
    vec("slice_attn_out.p7", xb, dim);
    for (int h = 0; h < p->n_heads; h++) {
        char what[32];
        snprintf(what, sizeof what, "slice_attn_w.p7.h%d", h);
        vec(what, att + h * seq, 8);
    }

    /* The Ada side runs the next calls through Llamada.Shapes' typed
     * kernels, instantiated for this checkpoint and, for RoPE and
     * attention, for a grouped-query shape of it (two key/value heads),
     * at the last position and through the last head; C prints the same
     * calls under those names. x is the last token's row. */
    rmsnorm(xb, x, w->rms_att_weight + l*dim, dim);
    vec("typed_rmsnorm_att", xb, dim);
    memcpy(y, x, dim * sizeof(*y));
    rmsnorm(y, y, w->rms_final_weight, dim);
    vec("typed_rmsnorm_final_inplace", y, dim);
    matmul(q, xb, w->wq + l*dim*dim, dim, dim);
    vec("typed_matmul_wq", q, dim);
    matmul(k, xb, w->wk + l*dim*kv_dim, dim, kv_dim);
    vec("typed_matmul_wk", k, kv_dim);
    rope(q, k, seq - 1, dim, kv_dim, head_size);
    vec("typed_rope_q", q, dim);
    vec("typed_rope_k", k, kv_dim);
    matmul(hb, xb, w->w1 + l*dim*hidden_dim, dim, hidden_dim);
    matmul(hb2, xb, w->w3 + l*dim*hidden_dim, dim, hidden_dim);
    swiglu(hb, hb2, hidden_dim);
    vec("typed_swiglu", hb, hidden_dim);
    matmul(y, hb, w->w2 + l*dim*hidden_dim, hidden_dim, dim);
    vec("typed_matmul_w2", y, dim);
    matmul(logits, x, w->wcls, dim, p->vocab_size);
    vec("typed_matmul_wcls", logits, p->vocab_size);
    softmax(logits, p->vocab_size);
    vec("typed_softmax_logits", logits, p->vocab_size);
    for (int j = 0; j < dim; j++) q[j] = x[j] * 16.0f;
    attention(q, att, xb, keys, values, seq - 1, p->n_heads, seq, kv_dim,
              kv_mul, head_size, 0);
    vec("typed_attn_out", xb, dim);
    vec("typed_attn_w.last_head", att + (p->n_heads - 1) * seq, seq);
    if (p->n_heads % 2 == 0) {
        int kv2 = 2 * head_size;
        float *k2 = calloc(kv2, sizeof(float));
        float *keys2 = calloc((size_t)seq * kv2, sizeof(float));
        float *values2 = calloc((size_t)seq * kv2, sizeof(float));
        for (int t = 0; t < seq; t++)
            for (int j = 0; j < kv2; j++) {
                keys2[(size_t)t * kv2 + j] = keys[(size_t)t * kv_dim + j];
                values2[(size_t)t * kv2 + j] = values[(size_t)t * kv_dim + j];
            }
        memcpy(q, x, dim * sizeof(*q));
        memcpy(k2, w->token_embedding_table + 2 * dim, kv2 * sizeof(*k2));
        rope(q, k2, seq - 1, dim, kv2, head_size);
        vec("typed_gqa_rope_q", q, dim);
        vec("typed_gqa_rope_k", k2, kv2);
        for (int j = 0; j < dim; j++) q[j] = x[j] * 16.0f;
        attention(q, att, xb, keys2, values2, seq - 1, p->n_heads, seq, kv2,
                  p->n_heads / 2, head_size, 0);
        vec("typed_gqa_attn_out", xb, dim);
        vec("typed_gqa_attn_w.last_head", att + (p->n_heads - 1) * seq, seq);
        free(k2); free(keys2); free(values2);
    }

    free(x); free(xb); free(y); free(q); free(k); free(hb); free(logits);
    free(big_x); free(big_out); free(hb2); free(keys); free(values); free(att);
}

/* ---------------------------------------------------------------- forward */

/* an order-sensitive hash of every element's bits (FNV-1a over 32-bit
 * words), the same as Fnv in llamada-diagnostics.adb */
static uint64_t fnv(const float *v, int n) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int i = 0; i < n; i++) {
        h ^= bits(v[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

/* run.c's own forward() over every position of a fixed token sequence */
static void dump_forward(Transformer *t) {
    Config *p = &t->config;
    for (int pos = 0; pos < p->seq_len; pos++) {
        /* integer arithmetic, identical in Ada; pos 0 gets token 1 (BOS) */
        int token = (pos * 7919 + 1) % p->vocab_size;
        float *logits = forward(t, token, pos);
        printf("pos %d token %d argmax %d fnv %016" PRIX64 "\n", pos, token,
               sample_argmax(logits, p->vocab_size), fnv(logits, p->vocab_size));
        if (pos <= 2 || pos == p->seq_len - 1) {
            char what[32];
            snprintf(what, sizeof what, "logits.p%d", pos);
            vec(what, logits, p->vocab_size);
        }
    }
}

/* --------------------------------------------------------------- sequence */

/* What Llamada.Training keeps of each layer at every position, in the
 * order forward() computes it */
enum { ACT_X, ACT_XB_ATT, ACT_Q, ACT_K, ACT_V, ACT_ATT, ACT_XB_OUT,
       ACT_X_MID, ACT_XB_FFN, ACT_HB, ACT_HB2, ACT_H, N_ACTS };
static const char *act_names[N_ACTS] = {
    "x", "xb_att", "q", "k", "v", "att", "xb_out", "x_mid", "xb_ffn",
    "hb", "hb2", "h"};
#define MAX_LAYERS 64
/* fnv() continued over each activation's rows, position by position */
static uint64_t act_hash[MAX_LAYERS][N_ACTS], x_out_hash, x_norm_hash;

static void fnv_add(uint64_t *h, const float *v, int n) {
    for (int i = 0; i < n; i++) {
        *h ^= bits(v[i]);
        *h *= 0x100000001B3ULL;
    }
}

static void rec(unsigned long long l, int what, const float *v, int n) {
    fnv_add(&act_hash[l][what], v, n);
}

/* run.c's forward() (lines 231-362), lifted verbatim except for the
 * plumbing: the RunState is a parameter, and rec() records each
 * activation Llamada.Training keeps (attention weights per head, 0 .. pos).
 * dump_sequence checks its logits against the real forward()'s. */
static float* forward_recorded(Transformer* transformer, RunState* s, int token, int pos) {

    // a few convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int hidden_dim =  p->hidden_dim;
    int head_size = dim / p->n_heads;

    // copy the token embedding into x
    float* content_row = w->token_embedding_table + token * dim;
    memcpy(x, content_row, dim*sizeof(*x));

    // forward all the layers
    for(unsigned long long l = 0; l < p->n_layers; l++) {
        rec(l, ACT_X, x, dim);

        // attention rmsnorm
        rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);
        rec(l, ACT_XB_ATT, s->xb, dim);

        // key and value point to the kv cache
        int loff = l * p->seq_len * kv_dim; // kv cache layer offset for convenience
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        // qkv matmuls for this position
        matmul(s->q, s->xb, w->wq + l*dim*dim, dim, dim);
        matmul(s->k, s->xb, w->wk + l*dim*kv_dim, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l*dim*kv_dim, dim, kv_dim);

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        for (int i = 0; i < dim; i+=2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
            for (int v = 0; v < rotn; v++) {
                float* vec = v == 0 ? s->q : s->k; // the vector to rotate (query or key)
                float v0 = vec[i];
                float v1 = vec[i+1];
                vec[i]   = v0 * fcr - v1 * fci;
                vec[i+1] = v0 * fci + v1 * fcr;
            }
        }
        rec(l, ACT_Q, s->q, dim);
        rec(l, ACT_K, s->k, kv_dim);
        rec(l, ACT_V, s->v, kv_dim);

        // multihead attention. iterate over all heads
        int h;
        #pragma omp parallel for private(h)
        for (h = 0; h < p->n_heads; h++) {
            // get the query vector for this head
            float* q = s->q + h * head_size;
            // attention scores for this head
            float* att = s->att + h * p->seq_len;
            // iterate over all timesteps, including the current one
            for (int t = 0; t <= pos; t++) {
                // get the key vector for this head and at this timestep
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // calculate the attention score as the dot product of q and k
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score /= sqrtf(head_size);
                // save the score to the attention buffer
                att[t] = score;
            }

            // softmax the scores to get attention weights, from 0..pos inclusively
            softmax(att, pos + 1);

            // weighted sum of the values, store back into xb
            float* xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                // get the value vector for this head and at this timestep
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // get the attention weight for this timestep
                float a = att[t];
                // accumulate the weighted value into xb
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }
        for (h = 0; h < p->n_heads; h++) rec(l, ACT_ATT, s->att + h * p->seq_len, pos + 1);
        rec(l, ACT_XB_OUT, s->xb, dim);

        // final matmul to get the output of the attention
        matmul(s->xb2, s->xb, w->wo + l*dim*dim, dim, dim);

        // residual connection back into x
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }
        rec(l, ACT_X_MID, x, dim);

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l*dim, dim);
        rec(l, ACT_XB_FFN, s->xb, dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        matmul(s->hb, s->xb, w->w1 + l*dim*hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l*dim*hidden_dim, dim, hidden_dim);
        rec(l, ACT_HB, s->hb, hidden_dim);
        rec(l, ACT_HB2, s->hb2, hidden_dim);

        // SwiGLU non-linearity
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= (1.0f / (1.0f + expf(-val)));
            // elementwise multiply with w3(x)
            val *= s->hb2[i];
            s->hb[i] = val;
        }
        rec(l, ACT_H, s->hb, hidden_dim);

        // final matmul to get the output of the ffn
        matmul(s->xb, s->hb, w->w2 + l*dim*hidden_dim, hidden_dim, dim);

        // residual connection
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
    }
    fnv_add(&x_out_hash, x, dim);

    // final rmsnorm
    rmsnorm(x, x, w->rms_final_weight, dim);
    fnv_add(&x_norm_hash, x, dim);

    // classifier into logits
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);
    return s->logits;
}

/* Sequence seq: length tokens, (pos * mul + 1) % vocab_size at position
 * pos, through the lifted copy (on rs) and the real forward() (on the
 * Transformer's own state), which must agree on every logit. Prints the
 * activation hashes, then the "forward" piece's lines for the logits. */
static void run_sequence(Transformer *t, RunState *rs, int seq, int length, int mul) {
    Config *p = &t->config;
    int n = p->vocab_size;
    int *tokens = malloc(length * sizeof(int));
    int *argmax = malloc(length * sizeof(int));
    uint64_t *hash = malloc(length * sizeof(uint64_t));
    float *shown = malloc(4 * (size_t)n * sizeof(float)); /* p0, p1, p2, last */
    for (int l = 0; l < p->n_layers; l++)
        for (int a = 0; a < N_ACTS; a++) act_hash[l][a] = 0xCBF29CE484222325ULL;
    x_out_hash = x_norm_hash = 0xCBF29CE484222325ULL;

    for (int pos = 0; pos < length; pos++) {
        int token = (pos * mul + 1) % n;
        float *lifted = forward_recorded(t, rs, token, pos);
        float *logits = forward(t, token, pos);
        if (memcmp(lifted, logits, n * sizeof(float)) != 0) {
            fprintf(stderr, "ref_dump: the lifted forward() differs from run.c's"
                    " (sequence %d, position %d)\n", seq, pos);
            exit(1);
        }
        tokens[pos] = token;
        argmax[pos] = sample_argmax(logits, n);
        hash[pos] = fnv(logits, n);
        if (pos <= 2) memcpy(shown + (size_t)pos * n, logits, n * sizeof(float));
        if (pos == length - 1) memcpy(shown + 3 * (size_t)n, logits, n * sizeof(float));
    }

    printf("seq %d length %d\n", seq, length);
    for (int l = 0; l < p->n_layers; l++)
        for (int a = 0; a < N_ACTS; a++)
            printf("act %d layer %d %s fnv %016" PRIX64 "\n", seq, l, act_names[a],
                   act_hash[l][a]);
    printf("act %d final x_out fnv %016" PRIX64 "\n", seq, x_out_hash);
    printf("act %d final x_norm fnv %016" PRIX64 "\n", seq, x_norm_hash);
    for (int pos = 0; pos < length; pos++) {
        printf("pos %d token %d argmax %d fnv %016" PRIX64 "\n", pos, tokens[pos],
               argmax[pos], hash[pos]);
        if (pos <= 2 || pos == length - 1) {
            char what[32];
            snprintf(what, sizeof what, "logits.p%d", pos);
            vec(what, shown + (size_t)(pos == length - 1 ? 3 : pos) * n, n);
        }
    }
    free(tokens); free(argmax); free(hash); free(shown);
}

/* the "forward" piece's sequence, then a shorter one through the same
 * state */
static void dump_sequence(Transformer *t) {
    Config *p = &t->config;
    if (p->n_layers > MAX_LAYERS) {
        fprintf(stderr, "ref_dump: more than %d layers\n", MAX_LAYERS);
        exit(1);
    }
    RunState rs;
    malloc_run_state(&rs, p);
    run_sequence(t, &rs, 1, p->seq_len, 7919);
    run_sequence(t, &rs, 2, p->seq_len < 37 ? p->seq_len : 37, 104729);
    free_run_state(&rs);
}

/* --------------------------------------------------------------- generate */

/* A stand-in for tokenizer.bin whose pieces are the token ids followed by
 * a newline ("9038\n"). With it, run.c's real generate() prints one id per
 * line: encode("") gives just BOS, decode() finds no leading space to strip
 * and no <0xHH> byte token, and safe_printf() prints every piece, since
 * none is a single character. Only usable for an empty prompt, since
 * encode() would run BPE merges over these strings. */
static void build_id_tokenizer(Tokenizer *t, int vocab_size) {
    t->vocab_size = vocab_size;
    t->vocab = malloc(vocab_size * sizeof(char *));
    t->vocab_scores = calloc(vocab_size, sizeof(float));
    t->sorted_vocab = NULL;
    t->max_token_length = 16;
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    for (int i = 0; i < vocab_size; i++) {
        t->vocab[i] = malloc(16);
        snprintf(t->vocab[i], 16, "%d\n", i);
    }
}

/* generate()'s main loop (run.c lines 742-773) for prompts given as token
 * ids, since the encoder arrives in milestone 4. Unchanged except: the
 * prompt arrives as ids, each step prints "prev next" instead of decoding
 * and printing a piece, the timer is gone, and the final pos is printed.
 * forward() and sample() are run.c's own. */
static void generate_ids(Transformer *transformer, Sampler *sampler,
                         int *prompt_tokens, int num_prompt_tokens, int steps) {
    // start the main loop
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence
    while (pos < steps) {

        // forward the transformer to get logits for the next token
        float* logits = forward(transformer, token, pos);

        // advance the state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            // otherwise sample the next token from the logits
            next = sample(sampler, logits);
        }
        pos++;

        // data-dependent terminating condition: the BOS (=1) token delimits sequences
        if (next == 1) { break; }

        printf("%d %d\n", token, next);   /* in place of decode + safe_printf */
        token = next;
    }
    printf("end pos %d\n", pos);
}

static void run_ids(Transformer *t, Sampler *sampler, const char *name,
                    int *prompt, int n, int steps) {
    printf("case %s steps %d prompt ", name, steps);
    for (int i = 0; i < n; i++) printf(i ? ",%d" : "%d", prompt[i]);
    printf("\n");
    generate_ids(t, sampler, prompt, n, steps);
}

static void dump_generate(Transformer *t) {
    Config *p = &t->config;
    Tokenizer tokenizer;
    Sampler sampler;
    build_id_tokenizer(&tokenizer, p->vocab_size);
    /* temperature 0: sample() is sample_argmax, topp and seed unused */
    build_sampler(&sampler, p->vocab_size, 0.0f, 0.9f, 1);

    /* an empty prompt (just BOS), through run.c's own generate() */
    int bos_steps[2] = {p->seq_len, 1};
    for (int i = 0; i < 2; i++) {
        printf("case bos steps %d\n", bos_steps[i]);
        fflush(stdout);
        generate(t, &tokenizer, &sampler, NULL, bos_steps[i]);
        fflush(stdout);
    }

    int once_upon_a_time[5] = {1, 9038, 2501, 263, 931};
    int reversed[5] = {1, 931, 263, 2501, 9038};
    int bos_inside[4] = {1, 9038, 1, 2501};
    run_ids(t, &sampler, "once_upon_a_time", once_upon_a_time, 5, 64);
    /* greedy from BOS writes " Once upon a time" by itself, so the case
     * above cannot tell forcing from sampling; reversed, it can */
    run_ids(t, &sampler, "reversed_prompt", reversed, 5, 16);
    run_ids(t, &sampler, "prompt_longer_than_steps", once_upon_a_time, 5, 3);
    run_ids(t, &sampler, "bos_inside_prompt", bos_inside, 4, 10);

    /* sampled: run.c's real generate() from an empty prompt, with top-p
     * and (topp 1) with sample_mult; then a prompt through the lifted loop,
     * where no coin may be drawn while the prompt is forced */
    Sampler sampled;
    build_sampler(&sampled, p->vocab_size, 1.0f, 0.9f, 42);
    printf("case bos_sampled temperature 1 topp 0.9 seed 42 steps %d\n", p->seq_len);
    fflush(stdout);
    generate(t, &tokenizer, &sampled, NULL, p->seq_len);
    fflush(stdout);
    free_sampler(&sampled);
    build_sampler(&sampled, p->vocab_size, 1.0f, 1.0f, 7);
    printf("case bos_sampled temperature 1 topp 1 seed 7 steps 64\n");
    fflush(stdout);
    generate(t, &tokenizer, &sampled, NULL, 64);
    fflush(stdout);
    free_sampler(&sampled);
    build_sampler(&sampled, p->vocab_size, 1.0f, 0.9f, 42);
    run_ids(t, &sampled, "once_upon_a_time_sampled", once_upon_a_time, 5, 40);
    free_sampler(&sampled);

    /* ties, which real logits almost never produce: the first of equal
     * maxima must win */
    float t1[6] = {0, 3, 1, 3, 2, 3}, t2[3] = {2, 2, 2}, t3[3] = {-1, -2, -1},
          t4[1] = {5};
    printf("argmax ties %d %d %d %d\n", sample_argmax(t1, 6),
           sample_argmax(t2, 3), sample_argmax(t3, 3), sample_argmax(t4, 1));

    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
}

/* ----------------------------------------------------------------- decode */

static const char *tokenizer_path = "tokenizer.bin";  /* run.c's default */

/* the bytes as two hex digits each, "-" for none (C strings end at NUL) */
static void hex_bytes(const char *s) {
    if (!*s) { printf(" -"); return; }
    printf(" ");
    for (const unsigned char *c = (const unsigned char *)s; *c; c++) printf("%02X", *c);
}

/* safe_printf()'s test (run.c lines 431-443), lifted: 1 if it prints the
 * piece, 0 if it skips it. The test itself is unchanged. */
static int safe_prints(char *piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece == NULL) { return 0; }
    if (piece[0] == '\0') { return 0; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return 0; // bad byte, don't print it
        }
    }
    return 1;
}

/* run.c's real decode() for every token id, after a non-BOS token and
 * after BOS */
static void dump_decode(Transformer *t) {
    Tokenizer tok;
    build_tokenizer(&tok, (char *)tokenizer_path, t->config.vocab_size);
    for (int id = 0; id < t->config.vocab_size; id++) {
        char *a = decode(&tok, 0, id);
        char *b = decode(&tok, 1, id);
        printf("%d", id);
        hex_bytes(a); printf(" %d", safe_prints(a));
        hex_bytes(b); printf(" %d", safe_prints(b));
        printf("\n");
    }
    free_tokenizer(&tok);
}

/* ----------------------------------------------------------------- sample */

/* FNV-1a over a probindex buffer's 32-bit words, prob then index */
static uint64_t fnv_probindex(const ProbIndex *b, int n) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int i = 0; i < n; i++) {
        h ^= bits(b[i].prob);
        h *= 0x00000100000001B3ULL;
        h ^= (uint32_t)b[i].index;
        h *= 0x00000100000001B3ULL;
    }
    return h;
}

/* The coins every distribution below is sampled with: 16 from the
 * generator seeded 2024, then exact edges (0, quarters, the float just
 * below 1), where a coin can equal a running sum. */
#define N_COINS 21
static float coins[N_COINS];
static void make_coins(void) {
    unsigned long long state = 2024;
    for (int i = 0; i < 16; i++) coins[i] = random_f32(&state);
    float edges[5] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f - 0x1p-24f};
    for (int i = 0; i < 5; i++) coins[16 + i] = edges[i];
}

/* sample_mult with every coin, then for each top-p: sample_topp with
 * every coin on a zero-filled buffer, with the buffer's hash after the
 * first call (candidates and their sorted order, ties included) */
static void put_draws(const char *label, float *probs, int n,
                      const float *topps, int n_topps) {
    printf("%s fnv %016" PRIX64 " mult:", label, fnv(probs, n));
    for (int c = 0; c < N_COINS; c++) printf(" %d", sample_mult(probs, n, coins[c]));
    printf("\n");
    ProbIndex *buffer = malloc(n * sizeof(ProbIndex));
    for (int k = 0; k < n_topps; k++) {
        memset(buffer, 0, n * sizeof(ProbIndex));
        printf("%s topp %08" PRIX32 ":", label, bits(topps[k]));
        for (int c = 0; c < N_COINS; c++) {
            printf(" %d", sample_topp(probs, n, topps[k], buffer, coins[c]));
            if (c == 0) printf(" [%016" PRIX64 "]", fnv_probindex(buffer, n));
        }
        printf("\n");
    }
    free(buffer);
}

/* column k of the token embedding table, times scale: a vocab-sized
 * vector straight from the weights */
static void column(Transformer *t, int k, float scale, float *out) {
    Config *p = &t->config;
    for (int i = 0; i < p->vocab_size; i++)
        out[i] = t->weights.token_embedding_table[(size_t)i * p->dim + k] * scale;
}

static void dump_sample(Transformer *t) {
    Config *p = &t->config;
    int n = p->vocab_size;
    float *logits = malloc(n * sizeof(float));
    make_coins();

    /* the generator: 8 random_u32, then 8 random_f32 (as bits) */
    unsigned long long seeds[5] = {1, 42, 0xFFFFFFFFFFFFFFFBULL /* -s -5 */,
                                   0xFFFFFFFFFFFFFFFFULL, 0x123456789ABCDEF0ULL};
    for (int s = 0; s < 5; s++) {
        unsigned long long state = seeds[s];
        printf("rng %016llX u32:", seeds[s]);
        for (int i = 0; i < 8; i++) printf(" %08" PRIX32, (uint32_t)random_u32(&state));
        printf(" f32:");
        for (int i = 0; i < 8; i++) printf(" %08" PRIX32, bits(random_f32(&state)));
        printf("\n");
    }

    /* distributions from the weights: a scaled embedding column through
     * run.c's softmax, then every coin through sample_mult and sample_topp */
    int cols[3] = {0, 5, 100};
    float scales[3] = {1.0f, 30.0f, 200.0f};
    float topps[4] = {0.1f, 0.5f, 0.9f, 0.99f};
    for (int c = 0; c < 3; c++) {
        char label[64];
        column(t, cols[c], scales[c], logits);
        softmax(logits, n);
        snprintf(label, sizeof label, "dist %d %g", cols[c], scales[c]);
        put_draws(label, logits, n, topps, 4);
    }

    /* run.c's sample() itself: temperature, softmax, one coin, then
     * sample_mult or sample_topp; 6 calls per sampler, each on fresh
     * logits, with the hash of what sample() leaves in them. Temperature
     * 1e30 flattens the distribution to 32000 equal probabilities, so the
     * top-p choice rests on qsort's order of ties alone. */
    struct { float temperature, topp; unsigned long long seed; } cfgs[8] = {
        {0.0f, 0.9f, 1}, {1.0f, 0.9f, 42}, {1.0f, 1.0f, 42}, {1.0f, 0.0f, 42},
        {0.5f, 0.5f, 7}, {2.0f, 0.95f, 0xFFFFFFFFFFFFFFFBULL},
        {0.01f, 0.9f, 3}, {1e30f, 0.9f, 11}};
    for (int g = 0; g < 8; g++) {
        for (int c = 0; c < 2; c++) {
            Sampler sampler;
            build_sampler(&sampler, n, cfgs[g].temperature, cfgs[g].topp, cfgs[g].seed);
            printf("sample t %08" PRIX32 " p %08" PRIX32 " seed %016llX col %d:",
                   bits(cfgs[g].temperature), bits(cfgs[g].topp), cfgs[g].seed, cols[c]);
            for (int call = 0; call < 6; call++) {
                column(t, cols[c], scales[c], logits);
                int next = sample(&sampler, logits);
                printf(" %d/%016" PRIX64, next, fnv(logits, n));
            }
            printf("\n");
            free_sampler(&sampler);
        }
    }

    /* hand-built: ties of every size from a few to a few dozen (in case
     * the C library sorts short runs differently), and exact boundaries
     * in powers of two: a probability equal to the cutoff, a running sum
     * equal to top-p, coins equal to running sums, sums short of 1 */
    int sizes[5] = {4, 7, 12, 30, 50};
    float hand[64], tie_topp[2] = {0.5f, 0.9f};
    for (int s = 0; s < 5; s++) {
        int m = sizes[s];
        char label[64];
        for (int i = 0; i < m; i++) hand[i] = 1.0f / (float)m;
        snprintf(label, sizeof label, "ties %d equal", m);
        put_draws(label, hand, m, tie_topp, 2);
        float x = 1.0f / (float)(m + (m + 2) / 3);
        for (int i = 0; i < m; i++) hand[i] = (i % 3 == 0) ? 2.0f * x : x;
        snprintf(label, sizeof label, "ties %d mixed", m);
        put_draws(label, hand, m, tie_topp, 2);
    }
    float at_cutoff[5] = {0.125f, 0.5f, 0.25f, 0.0625f, 0.0625f}, p_half = 0.5f;
    put_draws("cutoff_equal", at_cutoff, 5, &p_half, 1);
    float sum_equal[4] = {0.5f, 0.25f, 0.125f, 0.125f}, p_3q = 0.75f;
    put_draws("sum_equal_topp", sum_equal, 4, &p_3q, 1);
    float coin_equal[3] = {0.25f, 0.25f, 0.5f}, coin_equal2[3] = {0.5f, 0.25f, 0.25f}, p_9 = 0.9f;
    put_draws("coin_equal_cdf", coin_equal, 3, &p_9, 1);
    put_draws("coin_equal_cdf_topp", coin_equal2, 3, &p_9, 1);
    float short_sum[3] = {0.3f, 0.3f, 0.3f}, p_95 = 0.95f;
    put_draws("sum_short_of_1", short_sum, 3, &p_95, 1);

    /* sample() at temperature 2^-127, where the negative logits divided
     * by it overflow to -infinity but the largest (2^127) does not:
     * softmax turns those into exactly 0 */
    float over[4] = {1.0f, -3.0f, 0.5f, -2.0f};
    Sampler tiny;
    build_sampler(&tiny, 4, 0x1p-127f, 0.9f, 5);
    printf("sample_negative_overflow:");
    for (int call = 0; call < 3; call++) {
        float l[4];
        memcpy(l, over, sizeof l);
        int next = sample(&tiny, l);
        printf(" %d/%016" PRIX64, next, fnv(l, 4));
    }
    printf("\n");
    free_sampler(&tiny);

    free(logits);
}

/* ----------------------------------------------------------------- encode */

/* "<label> <bos><eos>: <ids>", from run.c's real encode() */
static void put_encoding(Tokenizer *tok, const char *label, const char *text,
                         int bos, int eos) {
    int *tokens = malloc((strlen(text) + 3) * sizeof(int));  /* as generate() */
    int n;
    encode(tok, (char *)text, bos, eos, tokens, &n);
    printf("%s %d%d:", label, bos, eos);
    for (int i = 0; i < n; i++) printf(" %d", tokens[i]);
    printf("\n");
    free(tokens);
}

/* "<prefix> <the text's bytes in hex>", or "<prefix> -" for none */
static char *hex_label(const char *prefix, const char *text) {
    char *label = malloc(strlen(prefix) + 2 * strlen(text) + 3);
    char *at = label + sprintf(label, "%s ", prefix);
    if (!*text) strcpy(at, "-");
    for (const unsigned char *c = (const unsigned char *)text; *c; c++)
        at += sprintf(at, "%02X", *c);
    return label;
}

/* Hand-picked texts, in llamada-diagnostics.adb's order and spelling (a
 * literal is split where a hex digit follows a \x escape). The first two
 * get every combination of BOS and EOS. */
static const char *encode_texts[] = {
    "",
    "Once upon a time",
    "aaa", "aaaa", "aaaaaaa",
    "  ", "   ", "    ", "        ",
    " a  b   c    d ",
    "a\tb", "a\nb\n", "\r\n",
    "hello world",
    "Hello, World! 123 4567 89.0",
    "The quick brown fox jumps over the lazy dog.",
    "don't stop", "1+1=2",
    "<s>", "</s>", "<unk>", "<0x41>", "\n<s>\n",
    "Lily and Ben were friends. They liked to play in the park.",
    "caf\xC3\xA9", "na\xC3\xAFve", "\xE2\x82\xAC" "100",
    "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E", "\xF0\x9F\x98\x80",
    "a\xF0\x9F\x98\x80" "b", "\xC3\xA9\xC3\xA9",
    "caf\xE9", "\xE9t\xE9",
    "\x80", "\x80\x80\x80\x80\x80\x80", "\xC3", "\xC3 x",
    "\xF8\x88\x80\x80\x80", "\xFF\xFE", "a\xE2\x82", "\xF0\x9F\x98\x80\x80",
};

/* A vocabulary for what tokenizer.bin never does: BOS merging with the
 * next token ("<s> "), a pair scoring exactly encode()'s starting best of
 * -1e10 ("ab"), a would-be merge with EOS ("b</s>") and an outright tie
 * ("aa" twice in "aaa"). Pieces are unique and include " ", and no text
 * below needs byte fallback, so encode() stays inside its arrays. */
static void build_hand_tokenizer(Tokenizer *t) {
    static const char *pieces[] = {"<unk>", "<s>", "</s>", " ", "a", "b",
                                   "<s> ", "aa", "ab", "b</s>", " b", "ba"};
    static const float scores[] = {0, 0, 0, 0, 0, 0, 3, 1, -1e10f, 5, 0.5f, 2};
    int n = sizeof scores / sizeof scores[0];
    t->vocab_size = n;
    t->vocab = malloc(n * sizeof(char *));
    t->vocab_scores = malloc(n * sizeof(float));
    t->sorted_vocab = NULL;
    t->max_token_length = 5;   /* the longest piece; encode() sizes a buffer with it */
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    for (int i = 0; i < n; i++) {
        t->vocab[i] = malloc(strlen(pieces[i]) + 1);
        strcpy(t->vocab[i], pieces[i]);
        t->vocab_scores[i] = scores[i];
    }
}

static void dump_encode(Transformer *t) {
    Tokenizer tok;
    build_tokenizer(&tok, (char *)tokenizer_path, t->config.vocab_size);

    int n_texts = sizeof encode_texts / sizeof encode_texts[0];
    for (int i = 0; i < n_texts; i++) {
        char *label = hex_label("text", encode_texts[i]);
        put_encoding(&tok, label, encode_texts[i], 1, 0);
        if (i < 2) {
            put_encoding(&tok, label, encode_texts[i], 0, 0);
            put_encoding(&tok, label, encode_texts[i], 1, 1);
            put_encoding(&tok, label, encode_texts[i], 0, 1);
        }
        free(label);
    }

    /* long texts: one sentence repeated, and 20 consecutive pieces glued */
    char repeated[16 * 18 + 1] = "";
    for (int i = 0; i < 16; i++) strcat(repeated, "Once upon a time, ");
    put_encoding(&tok, "repeat 16", repeated, 1, 0);
    int starts[] = {250, 1000, 5000, 10000, 20000, 31980};
    for (int s = 0; s < 6; s++) {
        if (starts[s] + 20 > tok.vocab_size) continue;
        char glued[20 * 64 + 1] = "", label[32];
        for (int id = starts[s]; id < starts[s] + 20; id++) strcat(glued, tok.vocab[id]);
        sprintf(label, "window %d", starts[s]);
        put_encoding(&tok, label, glued, 1, 0);
    }

    Tokenizer hand;
    build_hand_tokenizer(&hand);
    const char *hand_texts[] = {"", "a", "b", "aa", "aaa", "ab", "ba", "bab",
                                "abba", "aaab"};
    for (int i = 0; i < 10; i++) {
        char *label = hex_label("hand", hand_texts[i]);
        put_encoding(&hand, label, hand_texts[i], 1, 0);
        put_encoding(&hand, label, hand_texts[i], 0, 0);
        put_encoding(&hand, label, hand_texts[i], 1, 1);
        put_encoding(&hand, label, hand_texts[i], 0, 1);
        free(label);
    }
    free_tokenizer(&hand);

    /* every piece of the vocabulary, as text */
    for (int id = 0; id < tok.vocab_size; id++) {
        char label[32];
        sprintf(label, "piece %d", id);
        put_encoding(&tok, label, tok.vocab[id], 1, 0);
    }
    free_tokenizer(&tok);
}

/* ------------------------------------------------------------ pretokenize */

/* tinystories.py's process_shard (lines 134-145), with run.c's real
 * encode() where it has sentencepiece: each story of a stories file from
 * tools/tinystories_ref.py (UTF-8, each ended by a NUL) encoded with BOS
 * and without EOS, and the ids written one after another as little-endian
 * uint16, as numpy's tobytes() writes np.uint16. */
static int pretokenize(const char *checkpoint, const char *tokenizer_file,
                       const char *stories, const char *shard) {
    Transformer t;
    build_transformer(&t, (char *)checkpoint);
    Tokenizer tok;
    build_tokenizer(&tok, (char *)tokenizer_file, t.config.vocab_size);

    FILE *in = fopen(stories, "rb");
    if (!in) { fprintf(stderr, "ref_dump: cannot open %s\n", stories); return 1; }
    fseek(in, 0, SEEK_END);
    long size = ftell(in);
    rewind(in);
    char *text = malloc(size + 1);
    if (fread(text, 1, size, in) != (size_t)size) {
        fprintf(stderr, "ref_dump: cannot read %s\n", stories);
        return 1;
    }
    fclose(in);
    text[size] = '\0';
    if (size > 0 && text[size - 1] != '\0') {
        fprintf(stderr, "ref_dump: %s: the last story has no NUL\n", stories);
        return 1;
    }

    FILE *out = fopen(shard, "wb");
    if (!out) { fprintf(stderr, "ref_dump: cannot create %s\n", shard); return 1; }
    long n_stories = 0, n_ids = 0;
    for (char *s = text; s < text + size; s += strlen(s) + 1) {
        int *tokens = malloc((strlen(s) + 3) * sizeof(int));  /* as generate() */
        int n;
        encode(&tok, s, 1, 0, tokens, &n);
        for (int i = 0; i < n; i++) {
            unsigned char b[2] = {tokens[i] & 0xFF, (tokens[i] >> 8) & 0xFF};
            fwrite(b, 1, 2, out);
        }
        free(tokens);
        n_stories++;
        n_ids += n;
    }
    fclose(out);
    fprintf(stderr, "%ld stories, %ld ids\n", n_stories, n_ids);
    free(text);
    free_tokenizer(&tok);
    free_transformer(&t);
    return 0;
}

/* ------------------------------------------------------------------ main */

/* The "gpu" piece: run.c's matmul on the cases llamada_dump gpu runs with
 * its GPU matmul, under the kernels piece's names: both tokens' embedding
 * rows through every weight shape (layer 1, as dump_kernels takes), the
 * attention norm's output into wq, wq on slices away from index 0, and
 * w2 on its own row 0; then two built cases real weights don't give:
 * "fused", whose bits change if a multiply and the add after it are fused
 * into one fma (w1 x1 = 1 + 2^-11 + 2^-24 rounds, a tie to even, to
 * 1 + 2^-11, which the running sum -(1 + 2^-11) cancels: 0, where an fma
 * gives 2^-24), and "subnormal", dim products each below float's smallest
 * normal (2^-126), exact, whose sum crosses into the normal range (an fma
 * or a flush to zero shows). Prefix: "" for the GPU's run, "cpu." for
 * llamada's CPU matmul after the GPU is opened, which must not change. */
static void gpu_cases(Transformer *t, const char *prefix) {
    Config *p = &t->config;
    TransformerWeights *w = &t->weights;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int hidden_dim = p->hidden_dim;
    unsigned long long l = p->n_layers > 1 ? 1 : 0;

    float *x = calloc(dim, sizeof(float));
    float *xb = calloc(dim, sizeof(float));
    float *q = calloc(dim, sizeof(float));
    float *k = calloc(kv_dim, sizeof(float));
    float *hb = calloc(hidden_dim, sizeof(float));
    float *xh = calloc(hidden_dim, sizeof(float));
    float *y = calloc(dim, sizeof(float));
    float *logits = calloc(p->vocab_size, sizeof(float));
    float *big_x = calloc(dim + 10, sizeof(float));
    float *big_out = calloc(dim + 12, sizeof(float));
    float *sub_w = calloc(dim, sizeof(float));
    float *sub_x = calloc(dim, sizeof(float));
    int tokens[2] = {1, p->vocab_size - 1};
    char name[96];

    for (int i = 0; i < 2; i++) {
        int token = tokens[i];
        memcpy(x, w->token_embedding_table + (size_t)token * dim, dim * sizeof(*x));
        rmsnorm(xb, x, w->rms_att_weight + l*dim, dim);
#define CASE(what, out, n) \
        (snprintf(name, sizeof name, "%stok%d.%s", prefix, token, what), vec(name, out, n))
        matmul(q, x, w->wq + l*dim*dim, dim, dim);
        CASE("matmul_wq", q, dim);
        matmul(k, x, w->wk + l*dim*kv_dim, dim, kv_dim);
        CASE("matmul_wk", k, kv_dim);
        matmul(hb, x, w->w1 + l*dim*hidden_dim, dim, hidden_dim);
        CASE("matmul_w1", hb, hidden_dim);
        matmul(logits, x, w->wcls, p->dim, p->vocab_size);
        CASE("matmul_wcls", logits, p->vocab_size);
        matmul(q, xb, w->wq + l*dim*dim, dim, dim);
        CASE("chain_wq", q, dim);
        memcpy(big_x + 5, x, dim * sizeof(*x));
        matmul(big_out + 7, big_x + 5, w->wq + l*dim*dim, dim, dim);
        CASE("slice_wq", big_out + 7, dim);
#undef CASE
    }

    /* w2 takes hidden_dim inputs: its own row 0 */
    memcpy(xh, w->w2 + l*dim*hidden_dim, hidden_dim * sizeof(*xh));
    matmul(y, xh, w->w2 + l*dim*hidden_dim, hidden_dim, dim);
    snprintf(name, sizeof name, "%smatmul_w2", prefix);
    vec(name, y, dim);

    float fused_w[2] = {-(1.0f + 0x1p-11f), 1.0f + 0x1p-12f};
    float fused_x[2] = {1.0f, 1.0f + 0x1p-12f};
    float one[1];
    matmul(one, fused_x, fused_w, 2, 1);
    snprintf(name, sizeof name, "%sfused", prefix);
    vec(name, one, 1);

    for (int j = 0; j < dim; j++) {
        sub_w[j] = (1.0f + (float)(j % 7) * 0.125f) * 0x1p-67f;
        sub_x[j] = (1.0f + (float)(j % 5) * 0.25f) * 0x1p-67f;
    }
    matmul(one, sub_x, sub_w, dim, 1);
    snprintf(name, sizeof name, "%ssubnormal", prefix);
    vec(name, one, 1);

    free(x); free(xb); free(q); free(k); free(hb); free(xh); free(y);
    free(logits); free(big_x); free(big_out); free(sub_w); free(sub_x);
}

static void dump_gpu(Transformer *t) {
    gpu_cases(t, "");
    gpu_cases(t, "cpu.");
}

int main(int argc, char *argv[]) {
    const char *usage = "usage: ref_dump <weights|math|kernels|gpu|forward|sequence|generate|sample|decode|encode"
                        "|rope_coefficients> <checkpoint.bin> [tokenizer.bin]\n"
                        "       ref_dump pretokenize <checkpoint.bin> <tokenizer.bin> <stories> <shard.bin>\n";
    if (argc == 6 && strcmp(argv[1], "pretokenize") == 0)
        return pretokenize(argv[2], argv[3], argv[4], argv[5]);
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "%s", usage);
        return 1;
    }
    if (argc == 4) tokenizer_path = argv[3];
    void (*dump)(Transformer *) =
        strcmp(argv[1], "weights") == 0 ? dump_weights :
        strcmp(argv[1], "math") == 0    ? dump_math :
        strcmp(argv[1], "kernels") == 0 ? dump_kernels :
        strcmp(argv[1], "gpu") == 0     ? dump_gpu :
        strcmp(argv[1], "forward") == 0 ? dump_forward :
        strcmp(argv[1], "sequence") == 0 ? dump_sequence :
        strcmp(argv[1], "generate") == 0 ? dump_generate :
        strcmp(argv[1], "sample") == 0 ? dump_sample :
        strcmp(argv[1], "decode") == 0 ? dump_decode :
        strcmp(argv[1], "encode") == 0 ? dump_encode :
        strcmp(argv[1], "rope_coefficients") == 0 ? dump_rope_coefficients : NULL;
    if (!dump) {
        fprintf(stderr, "%s", usage);
        return 1;
    }

    Transformer t;
    build_transformer(&t, argv[2]);
    dump(&t);
    free_transformer(&t);
    return 0;
}
