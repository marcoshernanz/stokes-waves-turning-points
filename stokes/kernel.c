/* Matrix product in binary64 for the rigorous bounds (see mr.py and kernel.py).

   stokes_matmul computes C = A B for row-major arrays A (m x n), B (n x p), C (m x p).

   What is computed for an entry.  The entry c_ij starts at zero, and the routine executes

       c_ij <- c_ij + a_ik * b_kj      for k = 0, 1, ..., n-1 in this order.

   On arm64 each step is one fused multiply-add (vfmaq_n_f64), so each step has one rounding.
   In the portable branch it is the C expression acc += a * b, which the compiler may or may
   not fuse.  Nothing else is added to c_ij.  This is the inner product of row i of A and
   column j of B by recursive summation in the natural order.

   Everything else is bookkeeping.  The index range of k is cut into consecutive blocks of at
   most KC indices, which are processed in increasing order.  The blocks of A and B are copied
   ("packed") into contiguous buffers, MR rows of A and NR columns of B at a time.  For one
   block the routine `micro` loads the current values of MR x NR entries of C into registers,
   executes the steps above for the indices k of the block, and the values are stored back.
   At the lower and right edges the buffers are padded with zeros in the i and j directions.
   The padded rows and columns give values that are discarded.  The k direction is never
   padded, so every entry receives exactly its n products.

   Consequence used in mr.py.  Each entry is computed with n rounding errors, one for each
   step, and by the standard analysis of recursive summation

       |computed c_ij - exact c_ij| <= gamma_n * sum_k |a_ik| |b_kj|,   gamma_n = n u / (1 - n u),

   in the absence of underflow and overflow (Higham, Accuracy and Stability of Numerical
   Algorithms, 2nd ed., Section 3.1), with or without fused multiply-add.

   The file must be compiled without options that allow reassociation of floating-point
   operations (no -ffast-math, no -Ofast).  kernel.py compiles it. */

#include <stddef.h>
#include <stdlib.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define MR 4        /* rows of C per call of micro */
#define NR 8        /* columns of C per call of micro (even) */
#define KC 256      /* block of the summation index */
#define MC 96       /* rows of A packed at a time (multiple of MR) */
#define NC 2048     /* columns of B packed at a time (multiple of NR) */

/* For every i < MR, j < NR and for k = 0, ..., kc-1 in this order:
   out[i*NR + j] <- out[i*NR + j] + a[k*MR + i] * b[k*NR + j]. */
static void micro(long kc, const double *restrict a, const double *restrict b, double *restrict out)
{
#if defined(__aarch64__)
    float64x2_t acc[MR][NR / 2];
    for (int i = 0; i < MR; i++)
        for (int j = 0; j < NR / 2; j++)
            acc[i][j] = vld1q_f64(out + i * NR + 2 * j);
    for (long k = 0; k < kc; k++) {
        const float64x2_t b0 = vld1q_f64(b), b1 = vld1q_f64(b + 2);
        const float64x2_t b2 = vld1q_f64(b + 4), b3 = vld1q_f64(b + 6);
        for (int i = 0; i < MR; i++) {
            const double ai = a[i];
            acc[i][0] = vfmaq_n_f64(acc[i][0], b0, ai);      /* acc + b * ai, one rounding */
            acc[i][1] = vfmaq_n_f64(acc[i][1], b1, ai);
            acc[i][2] = vfmaq_n_f64(acc[i][2], b2, ai);
            acc[i][3] = vfmaq_n_f64(acc[i][3], b3, ai);
        }
        a += MR;
        b += NR;
    }
    for (int i = 0; i < MR; i++)
        for (int j = 0; j < NR / 2; j++)
            vst1q_f64(out + i * NR + 2 * j, acc[i][j]);
#else
    double acc[MR][NR];
    for (int i = 0; i < MR; i++)
        for (int j = 0; j < NR; j++)
            acc[i][j] = out[i * NR + j];
    for (long k = 0; k < kc; k++) {
        for (int i = 0; i < MR; i++)
            for (int j = 0; j < NR; j++)
                acc[i][j] += a[i] * b[j];
        a += MR;
        b += NR;
    }
    for (int i = 0; i < MR; i++)
        for (int j = 0; j < NR; j++)
            out[i * NR + j] = acc[i][j];
#endif
}

/* Returns 0, or 1 if the work space could not be allocated (C is then undefined). */
int stokes_matmul(const double *restrict A, const double *restrict B, double *restrict C,
                  long m, long n, long p)
{
    double *Ap = malloc(sizeof(double) * MC * KC);
    double *Bp = malloc(sizeof(double) * KC * NC);
    if (!Ap || !Bp) {
        free(Ap);
        free(Bp);
        return 1;
    }
    for (long t = 0; t < m * p; t++)
        C[t] = 0.0;
    for (long jc = 0; jc < p; jc += NC) {
        const long nc = p - jc < NC ? p - jc : NC;
        for (long pc = 0; pc < n; pc += KC) {
            const long kc = n - pc < KC ? n - pc : KC;
            /* pack B[pc .. pc+kc, jc .. jc+nc] in panels of NR columns, padded with zeros */
            for (long jr = 0; jr < nc; jr += NR) {
                double *bp = Bp + (jr / NR) * (KC * NR);
                const long w = nc - jr < NR ? nc - jr : NR;
                for (long k = 0; k < kc; k++) {
                    const double *src = B + (pc + k) * p + jc + jr;
                    for (long j = 0; j < w; j++)
                        bp[k * NR + j] = src[j];
                    for (long j = w; j < NR; j++)
                        bp[k * NR + j] = 0.0;
                }
            }
            for (long ic = 0; ic < m; ic += MC) {
                const long mc = m - ic < MC ? m - ic : MC;
                /* pack A[ic .. ic+mc, pc .. pc+kc] in panels of MR rows, padded with zeros */
                for (long ir = 0; ir < mc; ir += MR) {
                    double *ap = Ap + (ir / MR) * (KC * MR);
                    const long hgt = mc - ir < MR ? mc - ir : MR;
                    for (long i = 0; i < hgt; i++) {
                        const double *src = A + (ic + ir + i) * n + pc;
                        for (long k = 0; k < kc; k++)
                            ap[k * MR + i] = src[k];
                    }
                    for (long i = hgt; i < MR; i++)
                        for (long k = 0; k < kc; k++)
                            ap[k * MR + i] = 0.0;
                }
                for (long ir = 0; ir < mc; ir += MR) {
                    const double *ap = Ap + (ir / MR) * (KC * MR);
                    const long hgt = mc - ir < MR ? mc - ir : MR;
                    for (long jr = 0; jr < nc; jr += NR) {
                        const double *bp = Bp + (jr / NR) * (KC * NR);
                        const long w = nc - jr < NR ? nc - jr : NR;
                        double s[MR * NR];
                        for (long t = 0; t < MR * NR; t++)
                            s[t] = 0.0;
                        for (long i = 0; i < hgt; i++) {
                            const double *c = C + (ic + ir + i) * p + jc + jr;
                            for (long j = 0; j < w; j++)
                                s[i * NR + j] = c[j];       /* the entries as they stand */
                        }
                        micro(kc, ap, bp, s);
                        for (long i = 0; i < hgt; i++) {
                            double *c = C + (ic + ir + i) * p + jc + jr;
                            for (long j = 0; j < w; j++)
                                c[j] = s[i * NR + j];       /* the entries after this block of k */
                        }
                    }
                }
            }
        }
    }
    free(Ap);
    free(Bp);
    return 0;
}
