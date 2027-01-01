/* A complete chat model (Llama, Mistral, Qwen2, Qwen2.5, Qwen3 ...):
 * word numbers in, scores of the next word out. Python is only called once per
 * word, so nothing waits for the interpreter between layers.                  */

typedef struct {
    int64_t d, heads, kv, hd, layers, cap;     /* hidden size, heads, key/value heads, size of a head, blocks, cache length */
    float eps, rope_gain;
    const Layer *L;                            /* [layers][7]: q k v o gate up down */
    const Layer *table, *head;                 /* word table, output layer (may be the same) */
    const int32_t *where;                      /* word number -> packed row of the table */
    const float *norms;                        /* [layers][2][d]: before attention, before the MLP */
    const float *qk;                           /* [layers][2][hd] (Qwen3) or NULL */
    const float *last;                         /* [d]: final norm */
    const float *freq;                         /* [hd / 2]: rotary frequencies */
    float *K, *V;                              /* cache [layers][cap][kv][hd] */
} Chat;

static inline float fast_exp(float x) {        /* relative error < 2e-7 * few; simple enough to be vectorised */
    x = x < -87.0f ? -87.0f : x > 88.0f ? 88.0f : x;
    const float n = floorf(x * 1.44269504f + 0.5f);
    const float r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f; p = p * r + 8.3334519073e-3f; p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f; p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.0f;
    union { int32_t i; float f; } u = {.i = ((int32_t)n + 127) << 23};
    return p * u.f;
}
static void rms(const float *x, const float *restrict w, int64_t n, float eps, float *y) {
    float s = 0;
    for (int64_t i = 0; i < n; i++) s += x[i] * x[i];
    s = 1.0f / sqrtf(s / (float)n + eps);
    for (int64_t i = 0; i < n; i++) y[i] = x[i] * w[i] * s;
}

typedef struct {
    const Chat *M;
    int64_t l, m, pos;
    float *q, *k, *v, *o;
    const float *cs;                           /* [m][2][hd / 2] */
} Att;

static void turn(float *restrict x, const float *restrict c, const float *restrict s, int64_t h) {
    for (int64_t i = 0; i < h; i++) {
        const float a = x[i], b = x[i + h];
        x[i] = a * c[i] - b * s[i];
        x[i + h] = b * c[i] + a * s[i];
    }
}
/* new keys and values: normalise, rotate, store */
static void job_store(void *a, int64_t t) {
    const Att *j = (const Att *)a;
    const Chat *M = j->M;
    const int64_t hd = M->hd, w = M->kv * hd, h = hd / 2;
    const float *c = j->cs + t * hd, *s = c + h;
    float *k = j->k + t * w, *q = j->q + t * M->heads * hd;
    const float *qn = M->qk ? M->qk + j->l * 2 * hd : NULL;
    for (int64_t i = 0; i < M->heads; i++) {
        if (qn) rms(q + i * hd, qn, hd, M->eps, q + i * hd);
        turn(q + i * hd, c, s, h);
    }
    for (int64_t i = 0; i < M->kv; i++) {
        if (qn) rms(k + i * hd, qn + hd, hd, M->eps, k + i * hd);
        turn(k + i * hd, c, s, h);
    }
    memcpy(M->K + (j->l * M->cap + j->pos + t) * w, k, sizeof(float) * w);
    memcpy(M->V + (j->l * M->cap + j->pos + t) * w, j->v + t * w, sizeof(float) * w);
}
static void job_attend(void *a, int64_t i) {
    const Att *j = (const Att *)a;
    const Chat *M = j->M;
    const int64_t hd = M->hd, w = M->kv * hd, t = i / M->heads, h = i % M->heads, n = j->pos + t + 1;
    const int64_t g = h / (M->heads / M->kv);
    static _Thread_local float *s = NULL;
    static _Thread_local int64_t cap = 0;
    if (n > cap) { afree(s); cap = n + 1024; s = amalloc(sizeof(float) * cap); }
    const float *restrict q = j->q + (t * M->heads + h) * hd;
    const float *K = M->K + j->l * M->cap * w + g * hd, *V = M->V + j->l * M->cap * w + g * hd;
    const float f = 1.0f / sqrtf((float)hd);
    float top = -1e30f, sum = 0;
    for (int64_t p = 0; p < n; p++) {
        const float *restrict k = K + p * w;
        float d = 0;
        for (int64_t x = 0; x < hd; x++) d += q[x] * k[x];
        s[p] = d * f;
        top = s[p] > top ? s[p] : top;
    }
    for (int64_t p = 0; p < n; p++) { s[p] = fast_exp(s[p] - top); sum += s[p]; }
    sum = 1.0f / sum;
    float *restrict o = j->o + (t * M->heads + h) * hd;
    for (int64_t x = 0; x < hd; x++) o[x] = 0;
    for (int64_t p = 0; p < n; p++) {
        const float *restrict v = V + p * w, e = s[p] * sum;
        for (int64_t x = 0; x < hd; x++) o[x] += e * v[x];
    }
}

typedef struct { float *restrict g, *restrict u; int64_t n; } Gate;
static void job_gate(void *a, int64_t t) {      /* SiLU(gate) * up */
    const Gate *j = (const Gate *)a;
    float *restrict g = j->g + t * j->n, *restrict u = j->u + t * j->n;
    for (int64_t i = 0; i < j->n; i++) u[i] *= g[i] / (1.0f + fast_exp(-g[i]));
}

static int same_input(const Layer *a, const Layer *b) {
    return a->k == b->k && memcmp(a->signs, b->signs, sizeof(float) * a->k) == 0;
}
static int group(const Layer *L, int nl, const float *x, int64_t m, float *const *ys) {
    const Layer *p[SHARE];
    int same = 1;
    for (int i = 0; i < nl; i++) { p[i] = L + i; same &= same_input(L, L + i); }
    if (same) return multiply(p, nl, x, m, ys);
    for (int i = 0; i < nl; i++) if (multiply(p + i, 1, x, m, ys + i)) return -1;
    return 0;
}
static void run_jobs(job_fn f, void *a, int64_t n, int64_t work) {   /* small jobs are not worth waking the threads */
    if (work < 40000) for (int64_t i = 0; i < n; i++) f(a, i);
    else parallel(f, a, n);
}

/* Reads m words that start at position pos. scores: [vocab] of the last word, or [m][vocab] if every != 0. */
API int q5_chat(const Chat *M, const int64_t *ids, int64_t m, int64_t pos, int every, float *scores) {
    enum { STEP = 64 };
    const int64_t d = M->d, hd = M->hd, wq = M->heads * hd, wk = M->kv * hd, ff = M->L[4].n;
    if (pos + m > M->cap) return -2;
    const int64_t nb = m < STEP ? m : STEP;
    float *mem = amalloc(sizeof(float) * nb * (3 * d + 2 * wq + 2 * wk + 2 * ff + hd));
    if (!mem) return -1;
    float *h = mem, *x = h + nb * d, *y = x + nb * d, *q = y + nb * d, *o = q + nb * wq, *k = o + nb * wq;
    float *v = k + nb * wk, *g = v + nb * wk, *u = g + nb * ff, *cs = u + nb * ff;
    int bad = 0;
    for (int64_t a = 0; a < m && !bad; a += STEP) {
        const int64_t n = m - a < STEP ? m - a : STEP, at = pos + a;
        int32_t rows[STEP];
        for (int64_t t = 0; t < n; t++) rows[t] = M->where[ids[a + t]];
        q5_decode(M->table, rows, n, h);
        for (int64_t t = 0; t < n; t++)
            for (int64_t i = 0; i < hd / 2; i++) {
                const double r = (double)(at + t) * M->freq[i];
                cs[t * hd + i] = (float)cos(r) * M->rope_gain;
                cs[t * hd + hd / 2 + i] = (float)sin(r) * M->rope_gain;
            }
        for (int64_t l = 0; l < M->layers && !bad; l++) {
            const Layer *L = M->L + 7 * l;
            for (int64_t t = 0; t < n; t++) rms(h + t * d, M->norms + 2 * l * d, d, M->eps, x + t * d);
            float *qkv[3] = {q, k, v}, *gu[2] = {g, u};
            bad |= group(L, 3, x, n, qkv);
            Att j = {.M = M, .l = l, .m = n, .pos = at, .q = q, .k = k, .v = v, .o = o, .cs = cs};
            run_jobs(job_store, &j, n, n * (wq + 2 * wk));
            run_jobs(job_attend, &j, n * M->heads, n * M->heads * (at + n) * hd * 2);
            bad |= q5_matmul(L + 3, o, n, y);
            for (int64_t i = 0; i < n * d; i++) h[i] += y[i];
            for (int64_t t = 0; t < n; t++) rms(h + t * d, M->norms + (2 * l + 1) * d, d, M->eps, x + t * d);
            bad |= group(L + 4, 2, x, n, gu);
            Gate gj = {.g = g, .u = u, .n = ff};
            run_jobs(job_gate, &gj, n, n * ff * 4);
            bad |= q5_matmul(L + 6, u, n, y);
            for (int64_t i = 0; i < n * d; i++) h[i] += y[i];
        }
        if (bad) break;
        if (every) {
            for (int64_t t = 0; t < n; t++) rms(h + t * d, M->last, d, M->eps, x + t * d);
            bad |= q5_matmul(M->head, x, n, scores + a * M->head->n);
        } else if (a + n == m) {
            rms(h + (n - 1) * d, M->last, d, M->eps, x);
            bad |= q5_matmul(M->head, x, 1, scores);
        }
    }
    afree(mem);
    return bad ? -1 : 0;
}
