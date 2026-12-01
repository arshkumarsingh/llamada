/* ref_dump.c - print run.c's results as exact bit patterns, one subcommand
 * per piece of the port.
 *
 * Output matches `llamada_dump <piece> <ckpt>` line for line, so each Ada
 * piece can be checked against run.c itself (scripts/check.ps1). run.c is
 * included unmodified; its main() is renamed so this file can supply its
 * own, and the dumps call run.c's own functions with the same arguments
 * forward() passes.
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

    free(in);
    free(out);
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
    int tokens[2] = {1, p->vocab_size - 1};
    char name[64];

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
    }

    /* w2 takes hidden_dim inputs; use row 0 of w2 itself as the input */
    float *xh = w->w2 + l*dim*hidden_dim;
    matmul(y, xh, w->w2 + l*dim*hidden_dim, hidden_dim, dim);
    vec("matmul_w2", y, dim);

    free(x); free(xb); free(y); free(q); free(k); free(hb); free(logits);
    free(big_x); free(big_out);
}

/* ------------------------------------------------------------------ main */

int main(int argc, char *argv[]) {
    const char *usage = "usage: ref_dump <weights|math|kernels> <checkpoint.bin>\n";
    if (argc != 3) {
        fprintf(stderr, "%s", usage);
        return 1;
    }
    void (*dump)(Transformer *) =
        strcmp(argv[1], "weights") == 0 ? dump_weights :
        strcmp(argv[1], "math") == 0    ? dump_math :
        strcmp(argv[1], "kernels") == 0 ? dump_kernels : NULL;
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
