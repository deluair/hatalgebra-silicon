/* Matched clang -O3 -mcpu=native C baseline for DEK (2008) & Caliendo-Parro (2015).
 *
 * Supports two build modes via -DUSE_LIBM_POW (default: standard textbook pow(c*tau, -theta))
 * vs -DUSE_LOG_EXP (precomputed log(tau) + exp(-theta*(log_c + log_tau)), matching the silicon
 * kernel's algorithmic reformulation to isolate raw NEON exp_2d vs scalar libm exp).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    char magic[8];
    uint32_t N;
    uint32_t S;
    uint32_t M;
    uint32_t flags;
    uint32_t ref_idx;
    uint32_t max_iter;
    double tol;
    double damp;
    uint64_t reserved0;
    uint64_t reserved1;
} HatHeader;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void solve_scenario(
    uint32_t N,
    uint32_t S,
    int has_io,
    int numeraire_mode,
    uint32_t ref_idx,
    uint32_t max_iter,
    double tol,
    double damp,
    const double *theta,
    const double *va,
    const double *deficit,
    const double *alpha,
    const double *beta,
    const double *gamma,
    const double *pi,
    const double *tau,
    double *out_4n,
    uint32_t *out_iters,
    double *out_res
) {
    double world_va = 0.0;
    for (uint32_t i = 0; i < N; ++i) world_va += va[i];

    double *w = (double *)malloc(sizeof(double) * N);
    double *ln_w = (double *)malloc(sizeof(double) * N);
    double *y_new = (double *)malloc(sizeof(double) * N);
    double *ln_P = (double *)calloc((size_t)N * S, sizeof(double));
    double *ln_c = (double *)calloc((size_t)N * S, sizeof(double));
    double *c_val = (double *)calloc((size_t)N * S, sizeof(double));
    double *tmp_v = (double *)malloc(sizeof(double) * N);

    double *ln_tau = NULL;
    double *pi_prime = NULL;
    double *X = NULL;
    double *X_new = NULL;
    double *Y_sec = NULL;
    double *fd_term = NULL;

#ifdef USE_LOG_EXP
    ln_tau = (double *)malloc(sizeof(double) * (size_t)S * N * N);
    size_t tot_snn = (size_t)S * N * N;
    for (size_t k = 0; k < tot_snn; ++k) {
        ln_tau[k] = log(tau[k]);
    }
#endif

    if (has_io) {
        pi_prime = (double *)malloc(sizeof(double) * (size_t)S * N * N);
        X = (double *)malloc(sizeof(double) * (size_t)N * S);
        X_new = (double *)malloc(sizeof(double) * (size_t)N * S);
        Y_sec = (double *)malloc(sizeof(double) * (size_t)N * S);
        fd_term = (double *)malloc(sizeof(double) * (size_t)N * S);
        for (uint32_t j = 0; j < N; ++j) {
            double I_j = va[j] + deficit[j];
            for (uint32_t s = 0; s < S; ++s) {
                X[(size_t)j * S + s] = alpha[(size_t)j * S + s] * I_j * 2.0;
            }
        }
    }

    for (uint32_t i = 0; i < N; ++i) w[i] = 1.0;

    uint32_t iters = 0;
    double max_res = 1.0;

    for (uint32_t it = 1; it <= max_iter; ++it) {
        iters = it;
        for (uint32_t i = 0; i < N; ++i) ln_w[i] = log(w[i]);

        if (!has_io) {
            double th = theta[0];
            double neg_th = -th;
            double inv_neg_th = -1.0 / th;
            memset(y_new, 0, sizeof(double) * N);

            for (uint32_t j = 0; j < N; ++j) {
                const double *pi_row = pi + (size_t)j * N;
#ifdef USE_LOG_EXP
                const double *lt_row = ln_tau + (size_t)j * N;
#else
                const double *tau_row = tau + (size_t)j * N;
#endif
                double phi = 0.0;
                for (uint32_t i = 0; i < N; ++i) {
#ifdef USE_LOG_EXP
                    double v = pi_row[i] * exp(neg_th * (ln_w[i] + lt_row[i]));
#else
                    double v = pi_row[i] * pow(w[i] * tau_row[i], neg_th);
#endif
                    tmp_v[i] = v;
                    phi += v;
                }
                ln_P[j] = inv_neg_th * log(phi);
                double scale = (w[j] * va[j] + deficit[j]) / phi;
                for (uint32_t i = 0; i < N; ++i) {
                    y_new[i] += scale * tmp_v[i];
                }
            }

            max_res = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                double r = fabs(y_new[i] - w[i] * va[i]) / va[i];
                if (r > max_res) max_res = r;
            }
            if (max_res < tol) break;

            double sum_wva = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                w[i] = (1.0 - damp) * w[i] + damp * (y_new[i] / va[i]);
                sum_wva += w[i] * va[i];
            }
            double norm = (numeraire_mode == 0) ? (world_va / sum_wva) : (1.0 / w[ref_idx]);
            for (uint32_t i = 0; i < N; ++i) w[i] *= norm;
        } else {
            /* 1. Inner price-cost fixed point */
            for (int p_it = 0; p_it < 200; ++p_it) {
                for (uint32_t i = 0; i < N; ++i) {
                    for (uint32_t s = 0; s < S; ++s) {
                        double acc = beta[(size_t)i * S + s] * ln_w[i];
                        const double *g_row = gamma + ((size_t)i * S + s) * S;
                        const double *lp_row = ln_P + (size_t)i * S;
                        for (uint32_t r = 0; r < S; ++r) {
                            acc += g_row[r] * lp_row[r];
                        }
                        ln_c[(size_t)s * N + i] = acc;
#ifndef USE_LOG_EXP
                        c_val[(size_t)s * N + i] = exp(acc);
#endif
                    }
                }
                double max_pdiff = 0.0;
                for (uint32_t s = 0; s < S; ++s) {
                    double th = theta[s];
                    double neg_th = -th;
                    double inv_neg_th = -1.0 / th;
                    const double *lnc_s = ln_c + (size_t)s * N;
                    const double *cv_s = c_val + (size_t)s * N;
                    for (uint32_t j = 0; j < N; ++j) {
                        size_t off = ((size_t)s * N + j) * N;
                        const double *pi_row = pi + off;
                        double *pp_row = pi_prime + off;
#ifdef USE_LOG_EXP
                        const double *lt_row = ln_tau + off;
#else
                        const double *tau_row = tau + off;
#endif
                        double phi = 0.0;
                        for (uint32_t i = 0; i < N; ++i) {
#ifdef USE_LOG_EXP
                            double v = pi_row[i] * exp(neg_th * (lnc_s[i] + lt_row[i]));
#else
                            double v = pi_row[i] * pow(cv_s[i] * tau_row[i], neg_th);
#endif
                            pp_row[i] = v;
                            phi += v;
                        }
                        double inv_phi = 1.0 / phi;
                        for (uint32_t i = 0; i < N; ++i) pp_row[i] *= inv_phi;
                        double lnp_new = inv_neg_th * log(phi);
                        double diff = fabs(lnp_new - ln_P[(size_t)j * S + s]);
                        if (diff > max_pdiff) max_pdiff = diff;
                        ln_P[(size_t)j * S + s] = lnp_new;
                    }
                }
                if (max_pdiff < 1e-13) break;
            }

            /* 2. Inner I-O goods market clearing */
            for (uint32_t j = 0; j < N; ++j) {
                double I_p = w[j] * va[j] + deficit[j];
                for (uint32_t s = 0; s < S; ++s) {
                    fd_term[(size_t)j * S + s] = alpha[(size_t)j * S + s] * I_p;
                }
            }
            for (int x_it = 0; x_it < 300; ++x_it) {
                memset(Y_sec, 0, sizeof(double) * (size_t)N * S);
                for (uint32_t s = 0; s < S; ++s) {
                    for (uint32_t j = 0; j < N; ++j) {
                        double xjs = X[(size_t)j * S + s];
                        const double *pp_row = pi_prime + ((size_t)s * N + j) * N;
                        for (uint32_t i = 0; i < N; ++i) {
                            Y_sec[(size_t)i * S + s] += xjs * pp_row[i];
                        }
                    }
                }
                double max_xdiff = 0.0;
                double max_xval = 1e-30;
                for (uint32_t j = 0; j < N; ++j) {
                    double *xn_row = X_new + (size_t)j * S;
                    const double *fd_row = fd_term + (size_t)j * S;
                    for (uint32_t r = 0; r < S; ++r) xn_row[r] = fd_row[r];
                    for (uint32_t s = 0; s < S; ++s) {
                        double yjs = Y_sec[(size_t)j * S + s];
                        const double *g_row = gamma + ((size_t)j * S + s) * S;
                        for (uint32_t r = 0; r < S; ++r) {
                            xn_row[r] += yjs * g_row[r];
                        }
                    }
                    double *x_row = X + (size_t)j * S;
                    for (uint32_t r = 0; r < S; ++r) {
                        double d = fabs(xn_row[r] - x_row[r]);
                        if (d > max_xdiff) max_xdiff = d;
                        if (xn_row[r] > max_xval) max_xval = xn_row[r];
                        x_row[r] = xn_row[r];
                    }
                }
                if (max_xdiff / max_xval < 1e-14) break;
            }

            /* 3. Labor market clearing */
            memset(Y_sec, 0, sizeof(double) * (size_t)N * S);
            for (uint32_t s = 0; s < S; ++s) {
                for (uint32_t j = 0; j < N; ++j) {
                    double xjs = X[(size_t)j * S + s];
                    const double *pp_row = pi_prime + ((size_t)s * N + j) * N;
                    for (uint32_t i = 0; i < N; ++i) {
                        Y_sec[(size_t)i * S + s] += xjs * pp_row[i];
                    }
                }
            }
            max_res = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                double van = 0.0;
                for (uint32_t s = 0; s < S; ++s) {
                    van += beta[(size_t)i * S + s] * Y_sec[(size_t)i * S + s];
                }
                y_new[i] = van;
                double r = fabs(van - w[i] * va[i]) / va[i];
                if (r > max_res) max_res = r;
            }
            if (max_res < tol) break;

            double sum_wva = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                w[i] = (1.0 - damp) * w[i] + damp * (y_new[i] / va[i]);
                sum_wva += w[i] * va[i];
            }
            double norm = (numeraire_mode == 0) ? (world_va / sum_wva) : (1.0 / w[ref_idx]);
            for (uint32_t i = 0; i < N; ++i) w[i] *= norm;
        }
    }

    for (uint32_t i = 0; i < N; ++i) {
        double lnp_agg = 0.0;
        for (uint32_t s = 0; s < S; ++s) {
            lnp_agg += alpha[(size_t)i * S + s] * ln_P[(size_t)i * S + s];
        }
        double hat_P = exp(lnp_agg);
        double I_base = va[i] + deficit[i];
        double I_prime = w[i] * va[i] + deficit[i];
        out_4n[(size_t)i * 4 + 0] = w[i];
        out_4n[(size_t)i * 4 + 1] = hat_P;
        out_4n[(size_t)i * 4 + 2] = w[i] / hat_P;
        out_4n[(size_t)i * 4 + 3] = (I_prime / I_base) / hat_P;
    }
    *out_iters = iters;
    *out_res = max_res;

    free(w);
    free(ln_w);
    free(y_new);
    free(ln_P);
    free(ln_c);
    free(c_val);
    free(tmp_v);
    free(ln_tau);
    free(pi_prime);
    free(X);
    free(X_new);
    free(Y_sec);
    free(fd_term);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <dataset.bin> [out.bin]\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        perror("fopen");
        return 2;
    }
    fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsize);
    if (!buf || fread(buf, 1, (size_t)fsize, fp) != (size_t)fsize) {
        fprintf(stderr, "Read error\n");
        return 2;
    }
    fclose(fp);

    const HatHeader *h = (const HatHeader *)buf;
    if (memcmp(h->magic, "HATALG01", 8) != 0) {
        fprintf(stderr, "Invalid magic\n");
        return 2;
    }
    uint32_t N = h->N, S = h->S, M = h->M;
    int has_io = (h->flags & 1) != 0;
    int numeraire_mode = (h->flags >> 1) & 1;

    const double *p = (const double *)(buf + 64);
    const double *theta = p; p += S;
    const double *va = p; p += N;
    const double *deficit = p; p += N;
    const double *alpha = p; p += (size_t)N * S;
    const double *beta = p; p += (size_t)N * S;
    const double *gamma = has_io ? p : NULL;
    if (has_io) p += (size_t)N * S * S;
    const double *pi = p; p += (size_t)S * N * N;
    const double *tau_all = p;

    double *out_all = (double *)malloc(sizeof(double) * (size_t)M * (4 * (size_t)N + 2));
    uint32_t *iters_arr = (uint32_t *)malloc(sizeof(uint32_t) * M);
    double *res_arr = (double *)malloc(sizeof(double) * M);

    double t0 = now_ms();
    for (uint32_t m = 0; m < M; ++m) {
        double *slot = out_all + (size_t)m * (4 * (size_t)N + 2);
        const double *tau_m = tau_all + (size_t)m * S * N * N;
        solve_scenario(
            N, S, has_io, numeraire_mode, h->ref_idx, h->max_iter, h->tol, h->damp,
            theta, va, deficit, alpha, beta, gamma, pi, tau_m,
            slot + 2, &iters_arr[m], &res_arr[m]
        );
        slot[0] = (double)iters_arr[m];
        slot[1] = res_arr[m];
    }
    double compute_ms = now_ms() - t0;

    printf("COMPUTE_MS=%.16e\n", compute_ms);
    printf("SCENARIOS=%u\n", M);
    uint32_t print_m = M < 5 ? M : 5;
    for (uint32_t m = 0; m < print_m; ++m) {
        const double *slot = out_all + (size_t)m * (4 * (size_t)N + 2);
        printf(
            "SCENARIO=%u ITERS=%u MAX_RESIDUAL=%.16e HAT_W_0=%.16e WELFARE_EXP_0=%.16e\n",
            m, iters_arr[m], res_arr[m], slot[2], slot[5]
        );
    }

    if (argc >= 3) {
        FILE *ofp = fopen(argv[2], "wb");
        if (!ofp) {
            perror("fopen out");
            return 4;
        }
        fwrite(out_all, sizeof(double), (size_t)M * (4 * (size_t)N + 2), ofp);
        fclose(ofp);
    }

    free(out_all);
    free(iters_arr);
    free(res_arr);
    free(buf);
    return 0;
}
