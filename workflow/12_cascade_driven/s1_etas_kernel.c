/* S1 (D-B123): temporal ETAS log-likelihood and gradient, used through ctypes by s1_etas.py.
 *
 * lambda(t) = mu(t) + sum_{i: 0 < t - t_i < tmem} K exp(alpha m_i) (t - t_i + c)^(-p),  m_i = M_i - Mc.
 * logL = sum_{targets j} log lambda(t_j) - int_{[T0,T1] minus excluded} lambda(t) dt.
 * mu(t) enters through mu_t[j] (value at target j) and mu_int (its integral); for the stationary model the caller
 * passes mu_t[j] = mu and mu_int = mu * |window|, and uses dmu = sum 1/lambda_j - |window| (returned in grad[4]).
 * Events are sorted by time; is_target[j] = 0 for history events and events inside excluded intervals.
 * Build: gcc -O3 -shared -fPIC -o s1_etas_kernel.so s1_etas_kernel.c -lm
 */
#include <math.h>

/* integral of (s+c)^-p over s in [a,b], and its derivatives in c and p */
static inline void omori_int(double a, double b, double c, double p, double *G, double *Gc, double *Gp) {
    double A = a + c, B = b + c;
    double lA = log(A), lB = log(B);
    double A1 = exp((1.0 - p) * lA), B1 = exp((1.0 - p) * lB);
    double q = p - 1.0;
    *G = (A1 - B1) / q;
    *Gc = exp(-p * lB) - exp(-p * lA);
    *Gp = (-lA * A1 + lB * B1) / q - (A1 - B1) / (q * q);
}

/* integral over [lo,hi] minus the excluded intervals (ex0[k], ex1[k]) of the Omori kernel of an event at ti */
static void kernel_int(double ti, double lo, double hi, double c, double p, int nex, const double *ex0,
                       const double *ex1, double *G, double *Gc, double *Gp) {
    double g, gc, gp;
    *G = 0; *Gc = 0; *Gp = 0;
    if (hi <= lo) return;
    omori_int(lo - ti, hi - ti, c, p, &g, &gc, &gp);
    *G += g; *Gc += gc; *Gp += gp;
    for (int k = 0; k < nex; k++) {
        double a = ex0[k] > lo ? ex0[k] : lo;
        double b = ex1[k] < hi ? ex1[k] : hi;
        if (b > a) {
            omori_int(a - ti, b - ti, c, p, &g, &gc, &gp);
            *G -= g; *Gc -= gc; *Gp -= gp;
        }
    }
}

/* returns logL; grad[0..3] = d/dK, d/dalpha, d/dc, d/dp; grad[4] = sum_j 1/lambda_j (for the stationary mu);
 * lam_out (if not NULL) receives lambda at every target (0 elsewhere) and trig_out the triggered part. */
double etas_loglik(int n, const double *t, const double *m, const int *is_target, const double *mu_t, double mu_int,
                   double K, double alpha, double c, double p, double tmem, double T0, double T1,
                   int nex, const double *ex0, const double *ex1, double *grad, double *lam_out, double *trig_out) {
    double ll = 0.0, gK = 0, ga = 0, gc = 0, gp = 0, ginv = 0;
    int i0 = 0;
    for (int j = 0; j < n; j++) {
        if (!is_target[j]) { if (lam_out) { lam_out[j] = 0; trig_out[j] = 0; } continue; }
        double tj = t[j];
        while (i0 < j && tj - t[i0] >= tmem) i0++;
        double s0 = 0, sa = 0, sc = 0, sp = 0;
        for (int i = i0; i < j; i++) {
            double s = tj - t[i];
            if (s <= 0) continue;
            double l = log(s + c);
            double e = exp(alpha * m[i]);
            double g = e * exp(-p * l);
            s0 += g;
            sa += m[i] * g;
            sc += g / (s + c);
            sp += l * g;
        }
        double trig = K * s0;
        double lam = mu_t[j] + trig;
        if (lam <= 0) lam = 1e-300;
        if (lam_out) { lam_out[j] = lam; trig_out[j] = trig; }
        ll += log(lam);
        double inv = 1.0 / lam;
        ginv += inv;
        gK += s0 * inv;
        ga += K * sa * inv;
        gc += -p * K * sc * inv;
        gp += -K * sp * inv;
    }
    /* compensator */
    double comp = mu_int;
    for (int i = 0; i < n; i++) {
        double lo = t[i] > T0 ? t[i] : T0;
        double hi = t[i] + tmem < T1 ? t[i] + tmem : T1;
        if (hi <= lo) continue;
        double G, Gc, Gp;
        kernel_int(t[i], lo, hi, c, p, nex, ex0, ex1, &G, &Gc, &Gp);
        double e = exp(alpha * m[i]);
        comp += K * e * G;
        gK -= e * G;
        ga -= K * m[i] * e * G;
        gc -= K * e * Gc;
        gp -= K * e * Gp;
    }
    ll -= comp;
    grad[0] = gK; grad[1] = ga; grad[2] = gc; grad[3] = gp; grad[4] = ginv;
    return ll;
}

/* background probability phi_j = mu(t_j)/lambda(t_j) for targets; also used by the space-free E-step */
void etas_phi(int n, const double *t, const double *m, const int *is_target, const double *mu_t,
              double K, double alpha, double c, double p, double tmem, double *phi) {
    int i0 = 0;
    for (int j = 0; j < n; j++) {
        if (!is_target[j]) { phi[j] = 0; continue; }
        double tj = t[j];
        while (i0 < j && tj - t[i0] >= tmem) i0++;
        double s0 = 0;
        for (int i = i0; i < j; i++) {
            double s = tj - t[i];
            if (s <= 0) continue;
            s0 += exp(alpha * m[i] - p * log(s + c));
        }
        double lam = mu_t[j] + K * s0;
        phi[j] = lam > 0 ? mu_t[j] / lam : 1.0;
    }
}
