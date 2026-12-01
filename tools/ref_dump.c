/* ref_dump.c - print run.c's view of a checkpoint as exact bit patterns.
 *
 * The output format matches `llamada <ckpt> --dump-weights`, so the Ada
 * loader can be checked line by line against run.c's own loader
 * (scripts/check-loader.ps1). run.c is included unmodified; its main() is
 * renamed so this file can supply its own.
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

int main(int argc, char *argv[]) {
    if (argc != 2) {
        fprintf(stderr, "usage: ref_dump <checkpoint.bin>\n");
        return 1;
    }
    Transformer t;
    build_transformer(&t, argv[1]);
    Config *p = &t.config;
    TransformerWeights *w = &t.weights;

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

    free_transformer(&t);
    return 0;
}
