/* Q5 encoder: K-best beam search with error feedback, overlapped codebooks.
 *
 * One byte b_t stands for V consecutive weights. Its contribution is
 *     w_t  ~=  S0[b_t] + S1[b_{t-1}]          (S0, S1: 256 x V tables)
 * so every byte helps to describe two neighbouring groups.
 *
 * Minimises  (w - w^) H (w - w^)^T  for every row, H = U U^T with U upper
 * triangular:  cost = sum_j ( sum_{i<=j} e_i U_ij )^2, which only looks back,
 * so a left-to-right beam search is exact in its accounting.
 *
 * Rows are independent: call it from several threads on disjoint row ranges.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

#define NC 256
#define MAXV 8
#define BLK 16                     /* groups per feedback block */

static void *amalloc(size_t n) {   /* 64-byte aligned, portable */
    char *p = (char *)malloc(n + 64 + sizeof(void *));
    if (!p) return NULL;
    char *q = (char *)(((uintptr_t)p + sizeof(void *) + 63) & ~(uintptr_t)63);
    ((void **)q)[-1] = p;
    return q;
}
static void afree(void *q) { if (q) free(((void **)q)[-1]); }

/* Add the 256 children of one beam and keep the best parent for every code.
 * Codebooks are sums of two 16-entry tables (low / high nibble), so
 *     cost(b) = base + q2[b] + lo[b & 15] + hi[b >> 4]                      */
static void scan_beam(float base, const float *g, int V, const float *restrict QN, const float *restrict q2,
                      int32_t k, float *restrict best, int32_t *restrict bi) {
    float lo[16], hi[16];
    for (int i = 0; i < 16; i++) { lo[i] = 0; hi[i] = base; }
    for (int v = 0; v < V; v++) {
        const float a = -2.0f * g[v];
        const float *restrict q = QN + v * 32;
        for (int i = 0; i < 16; i++) lo[i] += a * q[i];
        for (int i = 0; i < 16; i++) hi[i] += a * q[16 + i];
    }
#if defined(__AVX512F__)
    const __m512 l = _mm512_loadu_ps(lo);
    const __m512i kk = _mm512_set1_epi32(k);
    for (int h = 0; h < 16; h++) {
        const __m512 c = _mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(q2 + h * 16), l), _mm512_set1_ps(hi[h]));
        const __m512 old = _mm512_load_ps(best + h * 16);
        const __mmask16 lt = _mm512_cmp_ps_mask(c, old, _CMP_LT_OQ);
        _mm512_mask_store_ps(best + h * 16, lt, c);
        _mm512_mask_store_epi32(bi + h * 16, lt, kk);
    }
#elif defined(__AVX2__)
    const __m256 l0 = _mm256_loadu_ps(lo), l1 = _mm256_loadu_ps(lo + 8);
    const __m256 kk = _mm256_castsi256_ps(_mm256_set1_epi32(k));
    for (int h = 0; h < 32; h++) {
        const __m256 c = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(q2 + h * 8), (h & 1) ? l1 : l0),
                                       _mm256_set1_ps(hi[h >> 1]));
        const __m256 old = _mm256_load_ps(best + h * 8);
        const __m256 lt = _mm256_cmp_ps(c, old, _CMP_LT_OQ);
        _mm256_store_ps(best + h * 8, _mm256_blendv_ps(old, c, lt));
        _mm256_store_ps((float *)(bi + h * 8), _mm256_blendv_ps(_mm256_load_ps((float *)(bi + h * 8)), kk, lt));
    }
#else
    for (int h = 0; h < 16; h++) {
        const float hh = hi[h];
        const float *restrict q = q2 + h * 16;
        float *restrict bb = best + h * 16;
        int32_t *restrict ii = bi + h * 16;
        for (int i = 0; i < 16; i++) {
            const float c = q[i] + lo[i] + hh;
            const int lt = c < bb[i];
            bb[i] = lt ? c : bb[i];
            ii[i] = lt ? k : ii[i];
        }
    }
#endif
}

/* minimum of 16 aligned floats, and its position */
static inline float min16(const float *x, int *pos) {
#if defined(__AVX512F__)
    const __m512 v = _mm512_load_ps(x);
    const float m = _mm512_reduce_min_ps(v);
    *pos = __builtin_ctz((unsigned)_mm512_cmp_ps_mask(v, _mm512_set1_ps(m), _CMP_EQ_OQ) | 0x10000u) & 15;
    return m;
#elif defined(__AVX2__)
    const __m256 a = _mm256_load_ps(x), b = _mm256_load_ps(x + 8);
    __m256 m = _mm256_min_ps(a, b);
    m = _mm256_min_ps(m, _mm256_permute2f128_ps(m, m, 1));
    m = _mm256_min_ps(m, _mm256_shuffle_ps(m, m, 0x4E));
    m = _mm256_min_ps(m, _mm256_shuffle_ps(m, m, 0xB1));
    const unsigned k = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(a, m, _CMP_EQ_OQ))
                     | ((unsigned)_mm256_movemask_ps(_mm256_cmp_ps(b, m, _CMP_EQ_OQ)) << 8);
    *pos = __builtin_ctz(k | 0x10000u) & 15;
    return _mm256_cvtss_f32(m);
#else
    float m = x[0]; int p = 0;
    for (int i = 1; i < 16; i++) if (x[i] < m) { m = x[i]; p = i; }
    *pos = p;
    return m;
#endif
}

/* W    [nrows][K]  normalised targets (row scale = 1), K = T*V
 * U    [K][K]      upper triangular, H = U U^T        (NULL: H = I)
 * UT   [K][K]      transpose of U (row-major), same data, for fast look-back
 * QN   [T][V][32]  the 16 low-nibble and 16 high-nibble entries of S0, times U_tt
 * Q2   [T][256]    squared norm of (S0[b] * U_tt)
 * S0, S1 [256][V]
 * out  [nrows][T]  bytes;  cost [nrows] (may be NULL)
 */
typedef struct {                   /* search state of one row */
    float *J, *E, *C, *R;
    int32_t *anc;
    uint8_t *sym, *par;
    int64_t ws;                    /* first group inside the beams' window */
    int nb;
    float total;
} Row;

#define BATCH 16                   /* rows that share each pass over U (keeps it in cache) */

API int q5_encode(const float *W, const float *U, const float *UT, const float *QN, const float *Q2,
                  const float *S0, const float *S1, int64_t nrows, int64_t T, int32_t V, int32_t M,
                  uint8_t *out, float *cost) {
    const int64_t K = T * V;
    const int WIN = 2 * BLK * V;           /* look-back kept per beam (two blocks) */
    if (M > NC) M = NC;
    if (M < 1) M = 1;
    const int64_t nbatch = nrows < BATCH ? nrows : BATCH;
    const size_t per = ((sizeof(float) * (M + (size_t)M * WIN + M * MAXV + K) + sizeof(int32_t) * M
                         + 2 * (size_t)T * M) + 7 * 64) & ~(size_t)63;
    char *mem = amalloc(per * nbatch);
    float *J2 = amalloc(sizeof(float) * M), *E2 = amalloc(sizeof(float) * M * WIN);
    float *C2 = amalloc(sizeof(float) * M * MAXV);
    int32_t *anc2 = amalloc(sizeof(int32_t) * M), *bi = amalloc(sizeof(int32_t) * NC);
    float *best = amalloc(sizeof(float) * NC), *bm = amalloc(sizeof(float) * 16);
    if (!mem || !J2 || !E2 || !C2 || !anc2 || !bi || !best || !bm) return -1;

    for (int64_t n0 = 0; n0 < nrows; n0 += nbatch) {
        const int64_t nr = nrows - n0 < nbatch ? nrows - n0 : nbatch;
        Row rows[BATCH];
        for (int64_t r = 0; r < nr; r++) {
            char *q = mem + per * r;
#define TAKE(type, count) (type *)q; q += (sizeof(type) * (size_t)(count) + 63) & ~(size_t)63
            Row *x = rows + r;
            x->J = TAKE(float, M); x->E = TAKE(float, (size_t)M * WIN); x->C = TAKE(float, M * MAXV);
            x->R = TAKE(float, K); x->anc = TAKE(int32_t, M);
            x->sym = TAKE(uint8_t, T * M); x->par = TAKE(uint8_t, T * M);
#undef TAKE
            x->ws = 0; x->nb = 1; x->total = 0;
            x->J[0] = 0; x->anc[0] = 0;
            memset(x->C, 0, sizeof(float) * MAXV);
            memset(x->R, 0, sizeof(float) * K);
        }
        for (int64_t tb = 0; tb < T; tb += BLK) {
            const int64_t te = tb + BLK < T ? tb + BLK : T;
            for (int64_t r = 0; r < nr; r++) {
                Row *x = rows + r;
                const float *w = W + (n0 + r) * K;
                float *J = x->J, *E = x->E, *C = x->C, *R = x->R;
                int32_t *anc = x->anc;
                int nb = x->nb;
                const int64_t wj = x->ws * V;
                for (int64_t t = tb; t < te; t++) {
                    const int64_t j0 = t * V;
                    const int hl = (int)(j0 - wj);          /* valid look-back entries */
                    const float *Q = QN + t * V * 32, *q2 = Q2 + t * NC;
                    for (int b = 0; b < NC; b++) { best[b] = FLT_MAX; bi[b] = 0; }
                    for (int k = 0; k < nb; k++) {
                        if (J[k] >= FLT_MAX) continue;
                        float g[MAXV], d[MAXV], base = J[k];
                        const float *restrict e = E + (size_t)k * WIN;
                        for (int v = 0; v < V; v++) d[v] = w[j0 + v] - C[k * MAXV + v];
                        for (int v = 0; v < V; v++) {
                            float s;
                            if (U) {
                                const float *restrict ut = UT + (j0 + v) * K, *restrict u = ut + wj;
                                float acc = 0;
                                for (int i = 0; i < hl; i++) acc += e[i] * u[i];
                                s = R[j0 + v] + acc;
                                for (int i = 0; i <= v; i++) s += d[i] * ut[j0 + i];
                            } else s = d[v];
                            g[v] = s;
                            base += s * s;
                        }
                        scan_beam(base, g, V, Q, q2, k, best, bi);
                    }
                    int pos;
                    for (int i = 0; i < 16; i++) bm[i] = min16(best + i * 16, &pos);
                    for (int j = 0; j < M; j++) {
                        int blk;
                        const float mn = min16(bm, &blk);
                        min16(best + blk * 16, &pos);
                        const int a = blk * 16 + pos;
                        const int p = bi[a];
                        J2[j] = mn; best[a] = FLT_MAX; bm[blk] = min16(best + blk * 16, &pos);
                        x->sym[t * M + j] = (uint8_t)a; x->par[t * M + j] = (uint8_t)p;
                        anc2[j] = anc[p];
                        float *restrict e2 = E2 + (size_t)j * WIN;
                        memcpy(e2, E + (size_t)p * WIN, sizeof(float) * hl);
                        for (int v = 0; v < V; v++) {
                            e2[hl + v] = w[j0 + v] - C[p * MAXV + v] - S0[a * V + v];
                            C2[j * MAXV + v] = S1[a * V + v];
                        }
                    }
                    nb = M;
                    memcpy(J, J2, sizeof(float) * M);
                    memcpy(C, C2, sizeof(float) * M * MAXV);
                    memcpy(anc, anc2, sizeof(int32_t) * M);
                    for (int j = 0; j < M; j++)
                        memcpy(E + (size_t)j * WIN, E2 + (size_t)j * WIN, sizeof(float) * (hl + V));
                }
                x->nb = nb;
            }
            if (te >= T) break;
            /* end of a block: everything one block back is now decided */
            for (int64_t r = 0; r < nr; r++) {
                Row *x = rows + r;
                float *J = x->J, *E = x->E;
                int k = 0;
                for (int j = 1; j < x->nb; j++) if (J[j] < J[k]) k = j;
                const float low = J[k];
                if (tb >= BLK) {
                    const int root = x->anc[k];
                    if (U) {
                        const float *restrict e = E + (size_t)k * WIN;
                        float *restrict R = x->R;
                        const int64_t i0 = x->ws * V;
                        for (int i = 0; i < BLK * V; i += 4) {
                            const float *restrict u0 = U + (i0 + i) * K, *restrict u1 = u0 + K;
                            const float *restrict u2 = u1 + K, *restrict u3 = u2 + K;
                            const float a0 = e[i], a1 = e[i + 1], a2 = e[i + 2], a3 = e[i + 3];
                            for (int64_t j = te * V; j < K; j++)
                                R[j] += a0 * u0[j] + a1 * u1[j] + a2 * u2[j] + a3 * u3[j];
                        }
                    }
                    for (int j = 0; j < x->nb; j++) {
                        if (x->anc[j] != root) J[j] = FLT_MAX;     /* disagrees with the decided past */
                        float *e = E + (size_t)j * WIN;
                        memcpy(e, e + BLK * V, sizeof(float) * BLK * V);
                    }
                    x->ws += BLK;
                }
                for (int j = 0; j < x->nb; j++) { x->anc[j] = j; if (J[j] < FLT_MAX) J[j] -= low; }
                x->total += low;
            }
        }
        for (int64_t r = 0; r < nr; r++) {
            Row *x = rows + r;
            int k = 0;
            for (int j = 1; j < x->nb; j++) if (x->J[j] < x->J[k]) k = j;
            if (cost) cost[n0 + r] = x->total + x->J[k];
            for (int64_t t = T - 1; t >= 0; t--) {
                out[(n0 + r) * T + t] = x->sym[t * M + k];
                k = x->par[t * M + k];
            }
        }
    }
    afree(mem); afree(J2); afree(E2); afree(C2); afree(anc2); afree(bi); afree(best); afree(bm);
    return 0;
}
