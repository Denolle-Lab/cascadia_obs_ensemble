/* Exact first-arrival times in a flat stack of constant-velocity layers: C port of bayes1d/forward.py
 * (same algorithm, same Newton tolerance and iteration cap, same tie rule), for speed only. Checked against the
 * numpy code and against independent exact codes in tests/test_cforward.py and tools/fwdcheck250.py.
 *
 * Model: K layers, tops b[0] < ... < b[K-1]; layer 0 extends upward without limit, layer K-1 is the half-space.
 * Path: distance D >= 0 and depths z1 <= z2 (column frame). First arrival = min(direct ray, head waves along the top
 * of every layer m with b[m] >= z2 that is faster than every layer from z1 down to b[m], beyond its critical
 * distance). Direct ray: Newton on t = tan(angle in the fastest traversed layer) from a lower bound of the root.
 * Head-wave integrals use per-call cumulative tables (reference depth b[0]; layer 0 continued linearly above it),
 * as the numpy code does.
 *
 * Returns 0 on success, 1 if Newton did not converge for some path (those times are NaN), 2 if K > KMAX.
 * Build: gcc -O2 -fPIC -shared -fno-fast-math -o _fa.so _fa.c -lm
 */
#include <math.h>

#define TINY 1e-12
#define KMAX 64

static int layer_index(const double *b, int K, double z)
{
    /* index of the layer holding z; a depth on an interface belongs to the layer below
       (numpy: clip(searchsorted(b, z, side='right') - 1, 0, K - 1)) */
    int lo = 0, hi = K - 1;
    if (z < b[1 < K ? 1 : 0] || K == 1) return 0;
    while (lo < hi) {                    /* largest i with b[i] <= z */
        int mid = (lo + hi + 1) / 2;
        if (b[mid] <= z) lo = mid; else hi = mid - 1;
    }
    return lo;
}

typedef struct {
    double M[KMAX][KMAX];          /* M[i][m] = max(v[i..m-1]) for i < m; -inf for i >= m */
    double ET[KMAX][KMAX];         /* ET[m][k] = sqrt(1/v_k^2 - 1/v_m^2) for v_k < v_m (k < m), else 0 */
    double TA[KMAX][KMAX];         /* TA[m][k] = v_k / sqrt(v_m^2 - v_k^2) for v_k < v_m (k < m), else 0 */
    double CS[KMAX][KMAX + 1];     /* CS[m][k] = integral of ET[m] from b[0] to b[k] (k <= m) */
    double CX[KMAX][KMAX + 1];
} Tables;

static Tables TAB[2];

static void build_tables(int K, const double *b, const double *v, Tables *t)
{
    for (int i = 0; i < K; i++) {
        double mx = -INFINITY;
        for (int m = 0; m < K; m++) {
            if (m <= i) { t->M[i][m] = -INFINITY; continue; }
            if (v[m - 1] > mx) mx = v[m - 1];
            t->M[i][m] = mx;
        }
    }
    for (int m = 1; m < K; m++) {
        double vm = v[m];
        t->CS[m][0] = 0.0;
        t->CX[m][0] = 0.0;
        for (int k = 0; k <= m; k++) {
            double vk = v[k];
            if (k < m && vk < vm) {
                double e = 1.0 / (vk * vk) - 1.0 / (vm * vm);
                double dd = vm * vm - vk * vk;
                t->ET[m][k] = sqrt(e > 0.0 ? e : 0.0);
                t->TA[m][k] = vk / sqrt(dd > TINY ? dd : TINY);
            } else {
                t->ET[m][k] = 0.0;
                t->TA[m][k] = 0.0;
            }
            if (k < m) {
                double th = b[k + 1] - b[k];
                t->CS[m][k + 1] = t->CS[m][k] + t->ET[m][k] * th;
                t->CX[m][k + 1] = t->CX[m][k] + t->TA[m][k] * th;
            }
        }
    }
}

/* first arrival of one path (distance d >= 0, depths a <= c); NaN if Newton fails */
static double path_time(int K, const double *b, const double *v, const Tables *tb, double d, double a, double c,
                        double tol_km, int max_iter)
{
    double H[KMAX], u[KMAX], om[KMAX];
    const int k1 = layer_index(b, K, a), k2 = layer_index(b, K, c);
    /* ---------------- direct ray: only layers k1..k2 have thickness between z1 and z2 */
    double sumH = 0.0;
    for (int k = k1; k <= k2; k++) {
        double top = (k == 0) ? -INFINITY : b[k];
        double bot = (k == K - 1) ? INFINITY : b[k + 1];
        double lo = (a > top) ? a : top;
        double hi = (c < bot) ? c : bot;
        double h = hi - lo;
        H[k] = (h > 0.0) ? h : 0.0;
        sumH += H[k];
    }
    double td;
    if (sumH < TINY) {
        td = d / v[k1];
    } else {
        double vmax = 0.0;
        for (int k = k1; k <= k2; k++)
            if (H[k] > 0.0 && v[k] > vmax) vmax = v[k];
        double Hfast = 0.0, Hu = 0.0, C = 0.0;
        for (int k = k1; k <= k2; k++) {
            u[k] = v[k] / vmax;
            if (H[k] > 0.0) {
                double o = 1.0 - u[k] * u[k];
                om[k] = (o > 0.0) ? o : 0.0;
            } else {
                om[k] = 0.0;
            }
            int fast = (H[k] > 0.0) && (om[k] <= 1e-14);
            if (fast) Hfast += H[k];
            Hu += H[k] * u[k];
            if (!fast && H[k] > 0.0) C += H[k] * u[k] / sqrt(om[k] > 0.0 ? om[k] : 1.0);
        }
        double t = d / (Hu > TINY ? Hu : TINY);
        double t2 = (Hfast > 0.0) ? (d - C) / (Hfast > TINY ? Hfast : TINY) : 0.0;
        if (t2 > t) t = t2;
        if (t < 0.0) t = 0.0;
        int it = 0, done = 0;
        while (it < max_iter && !done) {
            double X = 0.0, dX = 0.0;
            for (int k = k1; k <= k2; k++) {
                if (H[k] <= 0.0) continue;
                double q = 1.0 + t * t * om[k];
                double sq = sqrt(q);
                X += H[k] * u[k] * t / sq;
                dX += H[k] * u[k] / (q * sq);
            }
            double err = d - X;
            t = t + err / (dX > TINY ? dX : TINY);
            done = fabs(err) <= tol_km;
            it++;
        }
        if (!done) return NAN;
        double s1 = sqrt(1.0 + t * t);
        td = 0.0;
        for (int k = k1; k <= k2; k++) {
            if (H[k] <= 0.0) continue;
            double q = 1.0 + t * t * om[k];
            td += H[k] * s1 / (v[k] * sqrt(q));
        }
    }
    /* ---------------- head waves along the top of layers m >= max(k2, 1) with b[m] >= z2 */
    double best = td;
    for (int m = (k2 > 1 ? k2 : 1); m < K; m++) {
        double vm = v[m];
        if (!(b[m] >= c)) continue;
        if (!(tb->M[k1][m] < vm)) continue;
        double S1 = tb->CS[m][k1] + (a - b[k1]) * tb->ET[m][k1];
        double S2 = tb->CS[m][k2] + (c - b[k2]) * tb->ET[m][k2];
        double X1 = tb->CX[m][k1] + (a - b[k1]) * tb->TA[m][k1];
        double X2 = tb->CX[m][k2] + (c - b[k2]) * tb->TA[m][k2];
        double intercept = 2.0 * tb->CS[m][m] - S1 - S2;
        double xcrit = 2.0 * tb->CX[m][m] - X1 - X2;
        if (d >= xcrit - 1e-9) {
            double th_ = d / vm + intercept;
            if (th_ < best) best = th_;
        }
    }
    return best;
}

int first_arrival_c(int K, const double *b, const double *v, int N, const double *D, const double *z1,
                    const double *z2, double tol_km, int max_iter, double *T)
{
    int bad = 0;
    if (K > KMAX) return 2;
    build_tables(K, b, v, &TAB[0]);
    for (int n = 0; n < N; n++) {
        T[n] = path_time(K, b, v, &TAB[0], fabs(D[n]), z1[n], z2[n], tol_km, max_iter);
        if (isnan(T[n])) bad = 1;
    }
    return bad;
}

/* P and S of a pick set in one call, receiver at depth 0 of the column (the sampler's geometry):
   phase[n] = 0 uses vp, 1 uses vs; zs = source depth in the column frame */
int first_arrival_ps(int K, const double *b, const double *vp, const double *vs, int N, const double *D,
                     const double *zs, const int *phase, double tol_km, int max_iter, double *T)
{
    int bad = 0;
    if (K > KMAX) return 2;
    build_tables(K, b, vp, &TAB[0]);
    build_tables(K, b, vs, &TAB[1]);
    for (int n = 0; n < N; n++) {
        double z = zs[n];
        double a = (z < 0.0) ? z : 0.0, c = (z < 0.0) ? 0.0 : z;
        int ph = phase[n] ? 1 : 0;
        T[n] = path_time(K, b, ph ? vs : vp, &TAB[ph], fabs(D[n]), a, c, tol_km, max_iter);
        if (isnan(T[n])) bad = 1;
    }
    return bad;
}
