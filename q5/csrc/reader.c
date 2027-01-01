/* Q5 CPU reader:  y = x W^T + bias, straight from the packed bytes.
 *
 * No multiplication per weight. For every group t of V inputs, the 16 + 16
 * possible partial products (low and high half of a byte) are computed once
 * into two small tables; then every output row only looks up and adds:
 *
 *     y[n] = scale[n] * sum_t ( Tlo[t][ byte & 15 ] + Thi[t][ byte >> 4 ] )
 *
 * One SIMD shuffle does 64 (AVX-512), 32 (AVX2) or 16 (NEON) look-ups at once.
 * A byte also influences the next group of weights (overlapped codebooks);
 * that is folded into the tables, so it costs nothing here.
 *
 * Bytes are stored as [block of 64 rows][t][64], i.e. read strictly in order.
 * Inside a block, row r < 32 is byte 2r and row 32 + r is byte 2r + 1.
 */
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#define API __declspec(dllexport)
#else
#include <pthread.h>
#include <sched.h>
#define API __attribute__((visibility("default")))
#endif

#define ROWS 64
#define CHUNK 256                      /* 256 * 255 < 65536: no overflow of the 16-bit sums */
#define WIDE(v) ((v) == 1)             /* rows of 8-bit weights need finer tables: 16 bits, in two halves of 8 */
#define MAXV 8

static void *amalloc(size_t n) {
    char *p = (char *)malloc(n + 64 + sizeof(void *));
    if (!p) return NULL;
    char *q = (char *)(((uintptr_t)p + sizeof(void *) + 63) & ~(uintptr_t)63);
    ((void **)q)[-1] = p;
    return q;
}
static void afree(void *q) { if (q) free(((void **)q)[-1]); }

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

/* ------------------------------------------------------------------ threads
 * Workers spin for a moment after each job (the next layer comes within
 * microseconds), then sleep. Work is handed out in small pieces.            */
#define MAX_THREADS 256
typedef void (*job_fn)(void *, int64_t);
static struct {
    int n, started;
    job_fn fn;
    void *arg;
    int64_t pieces;
    _Atomic int64_t next;
    _Atomic uint64_t gen;
    _Atomic int running, sleeping;
#if defined(_WIN32)
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv;
#else
    pthread_mutex_t mu;
    pthread_cond_t cv;
#endif
} P;

static void lock(void) {
#if defined(_WIN32)
    EnterCriticalSection(&P.mu);
#else
    pthread_mutex_lock(&P.mu);
#endif
}
static void unlock(void) {
#if defined(_WIN32)
    LeaveCriticalSection(&P.mu);
#else
    pthread_mutex_unlock(&P.mu);
#endif
}
static void drain(void) {
    int64_t i;
    while ((i = atomic_fetch_add_explicit(&P.next, 1, memory_order_relaxed)) < P.pieces) P.fn(P.arg, i);
}
#if defined(_WIN32)
static DWORD WINAPI worker(void *u) {
#else
static void *worker(void *u) {
#endif
    (void)u;
    uint64_t seen = 0;
    for (;;) {
        int spin = 0;
        while (atomic_load_explicit(&P.gen, memory_order_acquire) == seen) {
            if (++spin < 20000) { cpu_relax(); continue; }
            lock();
            atomic_fetch_add(&P.sleeping, 1);
            while (atomic_load(&P.gen) == seen) {
#if defined(_WIN32)
                SleepConditionVariableCS(&P.cv, &P.mu, INFINITE);
#else
                pthread_cond_wait(&P.cv, &P.mu);
#endif
            }
            atomic_fetch_sub(&P.sleeping, 1);
            unlock();
        }
        seen++;
        drain();
        atomic_fetch_sub_explicit(&P.running, 1, memory_order_release);
    }
    return 0;
}
API void q5_threads(int n) {
    if (P.started) return;
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    P.n = n;
    P.started = 1;
#if defined(_WIN32)
    InitializeCriticalSection(&P.mu);
    InitializeConditionVariable(&P.cv);
    for (int i = 1; i < n; i++) CloseHandle(CreateThread(NULL, 0, worker, NULL, 0, NULL));
#else
    pthread_mutex_init(&P.mu, NULL);
    pthread_cond_init(&P.cv, NULL);
    for (int i = 1; i < n; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, worker, NULL) != 0) { P.n = i; break; }
        pthread_detach(t);
    }
#endif
}
static void parallel(job_fn fn, void *arg, int64_t pieces) {
    if (P.n <= 1 || pieces <= 1) {
        for (int64_t i = 0; i < pieces; i++) fn(arg, i);
        return;
    }
    P.fn = fn; P.arg = arg; P.pieces = pieces;
    atomic_store_explicit(&P.next, 0, memory_order_relaxed);
    atomic_store_explicit(&P.running, P.n - 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&P.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&P.sleeping, memory_order_seq_cst) > 0) {
        lock();
#if defined(_WIN32)
        WakeAllConditionVariable(&P.cv);
#else
        pthread_cond_broadcast(&P.cv);
#endif
        unlock();
    }
    drain();
    int spin = 0;
    while (atomic_load_explicit(&P.running, memory_order_acquire) > 0) {
        cpu_relax();
        if (++spin > 100000) {
#if defined(_WIN32)
            SwitchToThread();
#else
            sched_yield();
#endif
        }
    }
}

/* -------------------------------------------------------------------- layer
 * Rows are sorted by precision; rows with the same number of weights per byte
 * form a segment. order[r] = output that packed row r produces (NULL: r).     */
#define MAXSEG 6
typedef struct {
    int64_t rows, first, t;            /* rows, index of the first one, bytes per row */
    int64_t v;                         /* weights per byte */
    const uint8_t *codes;              /* [ceil(rows / 64)][t][64] */
    const float *tab;                  /* [2 halves][2v][16] : coefficient of x'[t*v + j] */
} Seg;
typedef struct {
    int64_t n, k, kr;                  /* rows, inputs, rotated inputs */
    int32_t p, h, nseg, pad;           /* kr = p * h, h a power of two */
    const int32_t *order;
    const float *scale, *bias;         /* [n] in packed order, bias may be NULL */
    const float *signs;                /* [k] +-1 */
    const float *dct;                  /* [p][p], NULL if p == 1 */
    Seg seg[MAXSEG];
} Layer;

/* x -> x R : signs, Walsh-Hadamard of length h on each of the p parts, DCT across parts */
static void hadamard(float *restrict x, int h) {
    int s = h >> 1;
    for (; s >= 16; s >>= 1)
        for (int i = 0; i < h; i += 2 * s)
            for (int j = i; j < i + s; j++) { const float a = x[j], b = x[j + s]; x[j] = a + b; x[j + s] = a - b; }
#if defined(__AVX512F__)
    if (h >= 16) {
        const __m512 n8 = _mm512_castsi512_ps(_mm512_maskz_set1_epi32(0xFF00, (int)0x80000000));
        const __m512 n4 = _mm512_castsi512_ps(_mm512_maskz_set1_epi32(0xF0F0, (int)0x80000000));
        const __m512 n2 = _mm512_castsi512_ps(_mm512_maskz_set1_epi32(0xCCCC, (int)0x80000000));
        const __m512 n1 = _mm512_castsi512_ps(_mm512_maskz_set1_epi32(0xAAAA, (int)0x80000000));
#define FLIP(a, m) _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a), _mm512_castps_si512(m)))
        for (int i = 0; i < h; i += 16) {
            __m512 a = _mm512_loadu_ps(x + i);
            a = _mm512_add_ps(_mm512_shuffle_f32x4(a, a, 0x4E), FLIP(a, n8));
            a = _mm512_add_ps(_mm512_shuffle_f32x4(a, a, 0xB1), FLIP(a, n4));
            a = _mm512_add_ps(_mm512_permute_ps(a, 0x4E), FLIP(a, n2));
            a = _mm512_add_ps(_mm512_permute_ps(a, 0xB1), FLIP(a, n1));
            _mm512_storeu_ps(x + i, a);
        }
#undef FLIP
        return;
    }
#endif
    for (; s >= 1; s >>= 1)
        for (int i = 0; i < h; i += 2 * s)
            for (int j = i; j < i + s; j++) { const float a = x[j], b = x[j + s]; x[j] = a + b; x[j + s] = a - b; }
}

static void rotate(const Layer *L, const float *restrict x, float *restrict y, float *restrict tmp) {
    const int64_t kr = L->kr;
    const int p = L->p, h = L->h;
    float *z = p > 1 ? tmp : y;
    const float norm = 1.0f / sqrtf((float)h);
    for (int64_t i = 0; i < L->k; i++) z[i] = x[i] * L->signs[i] * norm;
    for (int64_t i = L->k; i < kr; i++) z[i] = 0;
    for (int i = 0; i < p; i++) hadamard(z + (int64_t)i * h, h);
    if (p > 1) {
        memset(y, 0, sizeof(float) * kr);
        for (int i = 0; i < p; i++)            /* y[j] += dct[i][j] * z[i] */
            for (int j = 0; j < p; j++) {
                const float c = L->dct[i * p + j];
                float *restrict o = y + (int64_t)j * h;
                const float *restrict s = z + (int64_t)i * h;
                for (int q = 0; q < h; q++) o[q] += c * s[q];
            }
    }
}

/* 16 x 16 bytes: rows <-> columns */
static inline void transpose16(const uint8_t *restrict in, int64_t stride, uint8_t *restrict out, int64_t step) {
#if defined(__SSE2__)
    __m128i r[16], t[16];
    for (int i = 0; i < 16; i++) r[i] = _mm_loadu_si128((const __m128i *)(in + i * stride));
    for (int round = 0; round < 4; round++) {
        for (int i = 0; i < 8; i++) {
            t[2 * i] = _mm_unpacklo_epi8(r[i], r[i + 8]);
            t[2 * i + 1] = _mm_unpackhi_epi8(r[i], r[i + 8]);
        }
        for (int i = 0; i < 16; i++) r[i] = t[i];
    }
    for (int i = 0; i < 16; i++) _mm_storeu_si128((__m128i *)(out + i * step), r[i]);
#elif defined(__ARM_NEON) && defined(__aarch64__)
    uint8x16_t r[16], t[16];
    for (int i = 0; i < 16; i++) r[i] = vld1q_u8(in + i * stride);
    for (int round = 0; round < 4; round++) {
        for (int i = 0; i < 8; i++) { t[2 * i] = vzip1q_u8(r[i], r[i + 8]); t[2 * i + 1] = vzip2q_u8(r[i], r[i + 8]); }
        for (int i = 0; i < 16; i++) r[i] = t[i];
    }
    for (int i = 0; i < 16; i++) vst1q_u8(out + i * step, r[i]);
#else
    for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) out[j * step + i] = in[i * stride + j];
#endif
}

static inline void spread(uint8_t (*restrict q8)[CHUNK + 32], int n, uint8_t *restrict out) {
    int t = 0;                         /* [16 entries][t] -> [t][16 entries], every 32 bytes */
    for (; t + 16 <= n; t += 16) transpose16(q8[0] + t, CHUNK + 32, out + t * 32, 32);
    for (; t < n; t++) for (int i = 0; i < 16; i++) out[t * 32 + i] = q8[i][t];
}

/* Tables of one input vector, for the positions c0 .. c0 + CHUNK - 1, as 8-bit numbers: u8 [t][32].
 * step[0], step[1]: size of one unit in the low-half and high-half tables; step[2]: the sum of all minima.
 * fine != NULL: 16-bit numbers; the upper 8 bits go to `out`, the lower 8 bits to `fine` (unit: step / 256).
 * Everything is computed for many positions at a time, so any compiler can vectorise it.                  */
static void build_tables(const Seg *g, const float *restrict xr, int64_t c0, uint8_t *restrict out,
                         uint8_t *restrict fine, float *restrict step) {
    enum { PAD = CHUNK + 32 };
    static _Thread_local float X[2 * MAXV][PAD], w[16][PAD], lo[PAD], hi[PAD];
    static _Thread_local uint8_t q8[16][PAD], f8[16][PAD];
    const int V = (int)g->v, J = 2 * V;
    const int n = (int)(g->t - c0 < CHUNK ? g->t - c0 : CHUNK), n16 = (n + 15) & ~15;
    for (int j = 0; j < V; j++) {
        const float *restrict x = xr + c0 * V + j;
        for (int t = 0; t <= n; t++) X[j][t] = x[t * V];
        for (int t = 0; t < n; t++) X[V + j][t] = X[j][t + 1];
        for (int t = n; t < n16; t++) X[j][t] = X[V + j][t] = 0;
    }
    float off = 0;
    for (int s = 0; s < 2; s++) {
        const float *restrict tab = g->tab + s * J * 16;
        for (int t = 0; t < n16; t++) { lo[t] = 1e30f; hi[t] = -1e30f; }
        for (int i = 0; i < 16; i++) {
            float *restrict y = w[i];
            for (int t = 0; t < n16; t++) y[t] = 0;
            for (int j = 0; j < J; j += 2) {
                const float a = tab[j * 16 + i], b = tab[(j + 1) * 16 + i];
                const float *restrict x0 = X[j], *restrict x1 = X[j + 1];
                for (int t = 0; t < n16; t++) y[t] += a * x0[t] + b * x1[t];
            }
            for (int t = 0; t < n16; t++) { lo[t] = y[t] < lo[t] ? y[t] : lo[t]; hi[t] = y[t] > hi[t] ? y[t] : hi[t]; }
        }
        float range = 1e-30f;
        for (int t = 0; t < n; t++) { range = hi[t] - lo[t] > range ? hi[t] - lo[t] : range; off += lo[t]; }
        const float inv = (fine ? 65535.0f : 255.0f) / range;
        step[s] = fine ? range / 65535.0f * 256.0f : range / 255.0f;
        for (int i = 0; i < 16; i++) {
            const float *restrict y = w[i];
            uint8_t *restrict q = q8[i], *restrict f = f8[i];
            if (fine) {
                for (int t = 0; t < n16; t++) {
                    const int32_t v = (int32_t)((y[t] - lo[t]) * inv + 0.5f), u = v > 65535 ? 65535 : v;
                    q[t] = (uint8_t)(u >> 8);
                    f[t] = (uint8_t)(u & 255);
                }
                continue;
            }
#if defined(__AVX512F__)
            for (int t = 0; t < n16; t += 16)
                _mm_storeu_si128((__m128i *)(q + t), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(
                    _mm512_sub_ps(_mm512_loadu_ps(y + t), _mm512_loadu_ps(lo + t)), _mm512_set1_ps(inv)))));
#else
            for (int t = 0; t < n16; t++) {
                const int32_t v = (int32_t)((y[t] - lo[t]) * inv + 0.5f);
                q[t] = (uint8_t)(v > 255 ? 255 : v);
            }
#endif
        }
        spread(q8, n, out + s * 16);
        if (fine) spread(f8, n, fine + s * 16);
    }
    step[2] = off;
}

/* One block of 64 rows, nt <= CHUNK positions. acc gets rows 0..31, then 32..63.
 * A sum of bytes is kept as (all 16-bit lanes added) and (high bytes added):
 * even bytes = a - (h << 8), odd bytes = h.                                    */
static inline void kernel(const uint8_t *restrict codes, const uint8_t *restrict tab, int64_t nt,
                          float *restrict acc, const float *restrict step) {
#if defined(__AVX512BW__)
    const __m512i m4 = _mm512_set1_epi8(15);
    __m512i a[2], h[2];
    a[0] = a[1] = h[0] = h[1] = _mm512_setzero_si512();
    for (int64_t t = 0; t < nt; t++) {
        const __m512i b = _mm512_loadu_si512(codes + t * 64);
        const __m512i tl = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(tab + t * 32)));
        const __m512i th = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(tab + t * 32 + 16)));
        const __m512i r = _mm512_shuffle_epi8(tl, _mm512_and_si512(b, m4));
        const __m512i s = _mm512_shuffle_epi8(th, _mm512_and_si512(_mm512_srli_epi16(b, 4), m4));
        a[0] = _mm512_add_epi16(a[0], r); h[0] = _mm512_add_epi16(h[0], _mm512_srli_epi16(r, 8));
        a[1] = _mm512_add_epi16(a[1], s); h[1] = _mm512_add_epi16(h[1], _mm512_srli_epi16(s, 8));
    }
    for (int k = 0; k < 2; k++) {
        const __m512 st = _mm512_set1_ps(step[k]);
        const __m512i e = _mm512_sub_epi16(a[k], _mm512_slli_epi16(h[k], 8)), o = h[k];
        const __m256i q[4] = {_mm512_castsi512_si256(e), _mm512_extracti64x4_epi64(e, 1),
                              _mm512_castsi512_si256(o), _mm512_extracti64x4_epi64(o, 1)};
        for (int i = 0; i < 4; i++)
            _mm512_storeu_ps(acc + 16 * i, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(q[i])), st,
                                                           _mm512_loadu_ps(acc + 16 * i)));
    }
#elif defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(15);
    __m256i a[4], h[4];                                    /* [first / second 32 bytes][low / high half] */
    for (int i = 0; i < 4; i++) a[i] = h[i] = _mm256_setzero_si256();
    for (int64_t t = 0; t < nt; t++) {
        const __m256i tl = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(tab + t * 32)));
        const __m256i th = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(tab + t * 32 + 16)));
        const __m256i x = _mm256_loadu_si256((const __m256i *)(codes + t * 64));
        const __m256i y = _mm256_loadu_si256((const __m256i *)(codes + t * 64 + 32));
        __m256i r = _mm256_shuffle_epi8(tl, _mm256_and_si256(x, m4));
        a[0] = _mm256_add_epi16(a[0], r); h[0] = _mm256_add_epi16(h[0], _mm256_srli_epi16(r, 8));
        r = _mm256_shuffle_epi8(th, _mm256_and_si256(_mm256_srli_epi16(x, 4), m4));
        a[1] = _mm256_add_epi16(a[1], r); h[1] = _mm256_add_epi16(h[1], _mm256_srli_epi16(r, 8));
        r = _mm256_shuffle_epi8(tl, _mm256_and_si256(y, m4));
        a[2] = _mm256_add_epi16(a[2], r); h[2] = _mm256_add_epi16(h[2], _mm256_srli_epi16(r, 8));
        r = _mm256_shuffle_epi8(th, _mm256_and_si256(_mm256_srli_epi16(y, 4), m4));
        a[3] = _mm256_add_epi16(a[3], r); h[3] = _mm256_add_epi16(h[3], _mm256_srli_epi16(r, 8));
    }
    for (int k = 0; k < 4; k++) {
        const __m256 st = _mm256_set1_ps(step[k & 1]);
        const __m256i e = _mm256_sub_epi16(a[k], _mm256_slli_epi16(h[k], 8));
        for (int odd = 0; odd < 2; odd++) {
            const __m256i w = odd ? h[k] : e;
            float *o = acc + odd * 32 + (k >> 1) * 16;
            const __m256 u0 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(w)));
            const __m256 u1 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(w, 1)));
            _mm256_storeu_ps(o, _mm256_add_ps(_mm256_loadu_ps(o), _mm256_mul_ps(u0, st)));
            _mm256_storeu_ps(o + 8, _mm256_add_ps(_mm256_loadu_ps(o + 8), _mm256_mul_ps(u1, st)));
        }
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    const uint8x16_t m4 = vdupq_n_u8(15);
    uint16x8_t a[2][4], h[2][4];
    for (int k = 0; k < 2; k++) for (int i = 0; i < 4; i++) a[k][i] = h[k][i] = vdupq_n_u16(0);
    for (int64_t t = 0; t < nt; t++) {
        const uint8x16_t tl = vld1q_u8(tab + t * 32), th = vld1q_u8(tab + t * 32 + 16);
        for (int i = 0; i < 4; i++) {
            const uint8x16_t b = vld1q_u8(codes + t * 64 + 16 * i);
            const uint16x8_t r = vreinterpretq_u16_u8(vqtbl1q_u8(tl, vandq_u8(b, m4)));
            const uint16x8_t s = vreinterpretq_u16_u8(vqtbl1q_u8(th, vshrq_n_u8(b, 4)));
            a[0][i] = vaddq_u16(a[0][i], r); h[0][i] = vsraq_n_u16(h[0][i], r, 8);
            a[1][i] = vaddq_u16(a[1][i], s); h[1][i] = vsraq_n_u16(h[1][i], s, 8);
        }
    }
    for (int k = 0; k < 2; k++)
        for (int i = 0; i < 4; i++) {
            const uint16x8_t e = vsubq_u16(a[k][i], vshlq_n_u16(h[k][i], 8));
            for (int odd = 0; odd < 2; odd++) {
                const uint16x8_t w = odd ? h[k][i] : e;
                float *o = acc + odd * 32 + i * 8;
                vst1q_f32(o, vmlaq_n_f32(vld1q_f32(o), vcvtq_f32_u32(vmovl_u16(vget_low_u16(w))), step[k]));
                vst1q_f32(o + 4, vmlaq_n_f32(vld1q_f32(o + 4), vcvtq_f32_u32(vmovl_u16(vget_high_u16(w))), step[k]));
            }
        }
#else
    uint32_t s[2][64];
    memset(s, 0, sizeof s);
    for (int64_t t = 0; t < nt; t++) {
        const uint8_t *restrict c = codes + t * 64, *restrict tb = tab + t * 32;
        for (int r = 0; r < 32; r++) {
            s[0][r] += tb[c[2 * r] & 15];          s[1][r] += tb[16 + (c[2 * r] >> 4)];
            s[0][32 + r] += tb[c[2 * r + 1] & 15]; s[1][32 + r] += tb[16 + (c[2 * r + 1] >> 4)];
        }
    }
    for (int r = 0; r < 64; r++) acc[r] += step[0] * (float)s[0][r] + step[1] * (float)s[1][r];
#endif
}

#define SHARE 3                        /* layers that read the same input can share its tables (q, k, v) */
typedef struct {
    int64_t m, sw, per, total;
    const Layer *L[SHARE];
    float *y[SHARE];
    const float *x;
    float *scratch;                    /* [m][sw] : rotated input + work space */
    int64_t nchunk;                    /* table pieces per input vector */
    int ntab;                          /* different precisions among all rows */
    struct { const Seg *s; int64_t chunks; uint8_t *tabs; float *steps; } tab[MAXSEG];   /* steps [m][chunks][3] */
    int nunit;                         /* (layer, segment) pairs */
    struct { int layer, tab; const Seg *s; int64_t blocks; } unit[SHARE * MAXSEG];
} Job;

static void job_rotate(void *a, int64_t i) {
    Job *j = (Job *)a;
    const Layer *L = j->L[0];
    float *xr = j->scratch + i * j->sw, *tmp = xr + L->kr + 4 * MAXV;
    for (int64_t q = L->kr; q < L->kr + 4 * MAXV; q++) xr[q] = 0;
    rotate(L, j->x + i * L->k, xr, tmp);
}
static void job_tables(void *a, int64_t i) {
    Job *j = (Job *)a;
    const int64_t m = i / j->nchunk;
    int64_t c = i % j->nchunk;
    int e = 0;
    while (c >= j->tab[e].chunks) c -= j->tab[e++].chunks;
    const Seg *g = j->tab[e].s;
    const int wide = WIDE(g->v);
    uint8_t *out = j->tab[e].tabs + (m * g->t * (1 + wide) + c * CHUNK) * 32;
    build_tables(g, j->scratch + m * j->sw, c * CHUNK, out, wide ? out + g->t * 32 : NULL,
                 j->tab[e].steps + (m * j->tab[e].chunks + c) * 3);
}
static void job_rows(void *a, int64_t piece) {
    Job *j = (Job *)a;
    int64_t b = piece * j->per, left = b + j->per < j->total ? j->per : j->total - b;
    int u = 0;
    while (b >= j->unit[u].blocks) { b -= j->unit[u].blocks; u++; }
    for (; left > 0; left--, b++) {
        while (b >= j->unit[u].blocks) { b = 0; u++; }
        const Layer *L = j->L[j->unit[u].layer];
        const Seg *g = j->unit[u].s;
        const int64_t T = g->t, r0 = g->first + b * ROWS, chunks = j->tab[j->unit[u].tab].chunks;
        const uint8_t *codes = g->codes + b * T * ROWS, *tabs = j->tab[j->unit[u].tab].tabs;
        const float *steps = j->tab[j->unit[u].tab].steps;
        const int nr = (int)(g->rows - b * ROWS < ROWS ? g->rows - b * ROWS : ROWS);
        const float *restrict sc = L->scale + r0;
        const int wide = WIDE(g->v);
        for (int64_t m = 0; m < j->m; m++) {
            float acc[ROWS];
            memset(acc, 0, sizeof acc);
            const uint8_t *tab = tabs + m * T * (1 + wide) * 32;
            const float *st = steps + m * chunks * 3;
            float off = 0;
            for (int64_t c0 = 0; c0 < T; c0 += CHUNK, st += 3) {
                const int64_t nt = T - c0 < CHUNK ? T - c0 : CHUNK;
                kernel(codes + c0 * ROWS, tab + c0 * 32, nt, acc, st);
                if (wide) {
                    const float small[2] = {st[0] / 256.0f, st[1] / 256.0f};
                    kernel(codes + c0 * ROWS, tab + (T + c0) * 32, nt, acc, small);
                }
                off += st[2];
            }
            for (int r = 0; r < ROWS; r++) acc[r] += off;
            for (int r = 0; r < nr; r++) acc[r] *= sc[r];
            if (L->bias) { const float *restrict bb = L->bias + r0; for (int r = 0; r < nr; r++) acc[r] += bb[r]; }
            float *restrict y = j->y[j->unit[u].layer] + m * L->n;
            if (L->order) { const int32_t *restrict o = L->order + r0; for (int r = 0; r < nr; r++) y[o[r]] = acc[r]; }
            else memcpy(y + r0, acc, sizeof(float) * nr);
        }
    }
}

/* several layers, one input: x [m][k] -> ys[i] [m][n_i] */
static int multiply(const Layer *const *Ls, int nl, const float *x, int64_t m, float *const *ys) {
    enum { BATCH = 16 };
    const Layer *L = Ls[0];
    const int64_t nb = m < BATCH ? m : BATCH;
    Job j = {.total = 0, .nchunk = 0, .ntab = 0, .nunit = 0};
    int64_t bytes = 0;
    size_t need = 64;
    for (int i = 0; i < nl; i++) {
        j.L[i] = Ls[i];
        for (int q = 0; q < Ls[i]->nseg; q++) {
            const Seg *g = Ls[i]->seg + q;
            int e = 0;
            while (e < j.ntab && j.tab[e].s->v != g->v) e++;
            if (e == j.ntab) {
                j.tab[e].s = g;
                j.tab[e].chunks = (g->t + CHUNK - 1) / CHUNK;
                j.nchunk += j.tab[e].chunks;
                need += (size_t)nb * (g->t * 32 * (1 + WIDE(g->v)) + j.tab[e].chunks * 3 * sizeof(float)) + 128;
                j.ntab++;
            }
            j.unit[j.nunit].layer = i;
            j.unit[j.nunit].tab = e;
            j.unit[j.nunit].s = g;
            j.unit[j.nunit].blocks = (g->rows + ROWS - 1) / ROWS;
            j.total += j.unit[j.nunit].blocks;
            bytes += j.unit[j.nunit].blocks * g->t * ROWS * (1 + WIDE(g->v));
            j.nunit++;
        }
    }
    j.sw = (2 * L->kr + 4 * MAXV + 31) & ~(int64_t)15;
    need += (size_t)nb * j.sw * sizeof(float);
    static _Thread_local char *buf = NULL;
    static _Thread_local size_t cap = 0;
    if (need > cap) { afree(buf); buf = amalloc(need); cap = buf ? need : 0; if (!buf) return -1; }
    char *at = buf;
    j.scratch = (float *)at; at += nb * j.sw * sizeof(float);
    for (int e = 0; e < j.ntab; e++) {
        at = (char *)(((uintptr_t)at + 63) & ~(uintptr_t)63);
        j.tab[e].tabs = (uint8_t *)at; at += nb * j.tab[e].s->t * 32 * (1 + WIDE(j.tab[e].s->v));
        at = (char *)(((uintptr_t)at + 63) & ~(uintptr_t)63);
        j.tab[e].steps = (float *)at; at += nb * j.tab[e].chunks * 3 * sizeof(float);
    }
    for (int64_t a = 0; a < m; a += BATCH) {
        j.m = m - a < BATCH ? m - a : BATCH;
        j.x = x + a * L->k;
        for (int i = 0; i < nl; i++) j.y[i] = ys[i] + a * Ls[i]->n;
        const int64_t nt = j.m * j.nchunk;
        if (j.m == 1) job_rotate(&j, 0); else parallel(job_rotate, &j, j.m);
        if (nt < 3) for (int64_t i = 0; i < nt; i++) job_tables(&j, i);
        else parallel(job_tables, &j, nt);
        int64_t pieces = bytes * j.m / 16384;                          /* about 1 us each at least */
        if (pieces > P.n * 6) pieces = P.n * 6;
        if (pieces > j.total) pieces = j.total;
        if (pieces < 1) pieces = 1;
        j.per = (j.total + pieces - 1) / pieces;
        parallel(job_rows, &j, (j.total + j.per - 1) / j.per);
    }
    return 0;
}

/* x [m][k] -> y [m][n]; returns 0, or -1 when memory runs out */
API int q5_matmul(const Layer *L, const float *x, int64_t m, float *y) { return multiply(&L, 1, x, m, &y); }

API int q5_simd(void) {
#if defined(__AVX512BW__)
    return 512;
#elif defined(__AVX2__)
    return 256;
#elif defined(__ARM_NEON) && defined(__aarch64__)
    return 128;
#else
    return 0;
#endif
}

/* ------------------------------------------------------------------ decoding
 * Packed bytes -> ordinary dense weights in the original basis (convolutions,
 * embeddings). rows: packed row numbers, one per output row; NULL = all rows,
 * each written to its own place.                                             */
typedef struct { const Layer *L; const int32_t *rows; int64_t nrows, per; float *out; } DecodeJob;

static void job_decode(void *a, int64_t piece) {
    const DecodeJob *j = (const DecodeJob *)a;
    const Layer *L = j->L;
    const int p = L->p, h = L->h;
    float *y = amalloc(sizeof(float) * (2 * L->kr + 4 * MAXV)), *z = y + L->kr + 4 * MAXV;
    float tl[16][2 * MAXV], th[16][2 * MAXV];
    const float norm = 1.0f / sqrtf((float)h);
    const Seg *g = NULL;
    const int64_t e = (piece + 1) * j->per < j->nrows ? (piece + 1) * j->per : j->nrows;
    for (int64_t q = piece * j->per; q < e; q++) {
        const int64_t n = j->rows ? j->rows[q] : q;
        if (!g || n < g->first || n >= g->first + g->rows) {
            g = L->seg;
            while (n >= g->first + g->rows) g++;
            for (int i = 0; i < 16; i++)
                for (int c = 0; c < 2 * g->v; c++) {
                    tl[i][c] = g->tab[c * 16 + i];
                    th[i][c] = g->tab[(2 * g->v + c) * 16 + i];
                }
        }
        const int V = (int)g->v;
        const int64_t i0 = n - g->first, r = i0 % ROWS, pos = r < 32 ? 2 * r : 2 * (r - 32) + 1;
        const uint8_t *c = g->codes + (i0 / ROWS) * g->t * ROWS + pos;
        const float sc = L->scale[n] * norm;
        for (int64_t i = 0; i < L->kr + 4 * MAXV; i++) y[i] = 0;
        for (int64_t t = 0; t < g->t; t++) {
            const float *restrict lo = tl[c[t * ROWS] & 15], *restrict hi = th[c[t * ROWS] >> 4];
            float *restrict o = y + t * V;
            for (int i = 0; i < 2 * V; i++) o[i] += lo[i] + hi[i];
        }
        float *d = y;
        if (p > 1) {
            memset(z, 0, sizeof(float) * L->kr);
            for (int i = 0; i < p; i++)
                for (int k = 0; k < p; k++) {
                    const float f = L->dct[i * p + k];
                    float *restrict o = z + (int64_t)i * h;
                    const float *restrict s = y + (int64_t)k * h;
                    for (int x = 0; x < h; x++) o[x] += f * s[x];
                }
            d = z;
        }
        for (int i = 0; i < p; i++) hadamard(d + (int64_t)i * h, h);
        float *restrict o = j->out + (j->rows || !L->order ? q : L->order[q]) * L->k;
        for (int64_t i = 0; i < L->k; i++) o[i] = d[i] * L->signs[i] * sc;
    }
    afree(y);
}
API void q5_decode(const Layer *L, const int32_t *rows, int64_t nrows, float *out) {
    DecodeJob j = {.L = L, .rows = rows, .nrows = nrows, .out = out};
    int64_t pieces = nrows * L->k / 20000 + 1;
    if (pieces > P.n * 4) pieces = P.n * 4;
    j.per = (nrows + pieces - 1) / pieces;
    if (j.per < 1) return;
    parallel(job_decode, &j, (nrows + j.per - 1) / j.per);
}

#include "chat.h"
