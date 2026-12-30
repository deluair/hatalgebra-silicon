/* Algorithm-matched clang -O3 -mcpu=native C baseline for DEK (2008) & Caliendo-Parro (2015).
 *
 * Matches the ARM64 silicon kernel algorithmically:
 *   - Pre-allocates all scratchpad workspace buffers once BEFORE the timer starts.
 *   - Uses unit-stride Y_sec[s * N + i] layout in multi-sector CP mode.
 *   - Normalizes pi_prime ONCE after the inner price-cost fixed point converges.
 *   - Uses fast-path (tau == 1.0 ? 0.0 : log(tau)) in USE_LOG_EXP mode.
 *   - Full header/payload bounds validation, NaN-safe convergence, synchronized final iterate,
 *     and non-zero exit code (6) on non-convergence or non-finite residual.
 *
 * Build modes:
 *   - Default:            textbook libm pow(c * tau, -theta)
 *   - -DUSE_LOG_EXP:      precomputed log(tau) + scalar libm exp(-theta * (ln_c + ln_tau))
 *   - -DUSE_LOG_EXP -fveclib=Darwin_libsystem_m: Apple vectorized libsystem_m exp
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

typedef struct {
    double *w;
    double *ln_w;
    double *y_new;
    double *ln_P;
    double *ln_c;
    double *c_val;
    double *tmp_v;
    double *ln_tau;
    double *pi_prime;
    double *X;
    double *X_new;
    double *Y_sec;
    double *fd_term;
} Workspace;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int validate_header_and_inputs(
    const HatHeader *h,
    size_t fsize,
    const double **out_theta,
    const double **out_va,
    const double **out_deficit,
    const double **out_alpha,
    const double **out_beta,
    const double **out_gamma,
    const double **out_pi,
    const double **out_tau_all
) {
    if (fsize < 64 || memcmp(h->magic, "HATALG01", 8) != 0) return 0;
    uint32_t N = h->N, S = h->S, M = h->M, flags = h->flags;
    if (N == 0 || N > 10000 || S == 0 || S > 10000 || M == 0 || M > 100000) return 0;
    if (flags > 7 || h->ref_idx >= N || h->max_iter == 0) return 0;
    if (!isfinite(h->tol) || h->tol <= 0.0) return 0;
    if (!isfinite(h->damp) || h->damp <= 0.0 || h->damp > 1.0) return 0;

    int has_io = (flags & 1) != 0;
    uint64_t nxs = (uint64_t)N * (uint64_t)S;
    uint64_t sxnxn = nxs * (uint64_t)N;
    uint64_t doubles = (uint64_t)S + 2ULL * (uint64_t)N + 2ULL * nxs;
    if (has_io) doubles += nxs * (uint64_t)S;
    doubles += (1ULL + (uint64_t)M) * sxnxn;
    if (doubles > (UINT64_MAX - 64ULL) / 8ULL) return 0;
    uint64_t expected_bytes = 64ULL + doubles * 8ULL;
    if ((uint64_t)fsize < expected_bytes) return 0;

    const double *p = (const double *)((const uint8_t *)h + 64);
    const double *theta = p; p += S;
    const double *va = p; p += N;
    const double *deficit = p; p += N;
    const double *alpha = p; p += (size_t)nxs;
    const double *beta = p; p += (size_t)nxs;
    const double *gamma = has_io ? p : NULL;
    if (has_io) p += (size_t)nxs * S;
    const double *pi = p; p += (size_t)sxnxn;
    const double *tau_all = p;

    for (uint32_t s = 0; s < S; ++s) {
        if (!isfinite(theta[s]) || theta[s] <= 0.0) return 0;
    }
    for (uint32_t i = 0; i < N; ++i) {
        if (!isfinite(va[i]) || va[i] <= 0.0) return 0;
        double ib = va[i] + deficit[i];
        if (!isfinite(ib) || ib <= 0.0) return 0;
    }

    *out_theta = theta;
    *out_va = va;
    *out_deficit = deficit;
    *out_alpha = alpha;
    *out_beta = beta;
    *out_gamma = gamma;
    *out_pi = pi;
    *out_tau_all = tau_all;
    return 1;
}

static int alloc_workspace(Workspace *ws, uint32_t N, uint32_t S, int has_io) {
    memset(ws, 0, sizeof(*ws));
    size_t nxs = (size_t)N * S;
    size_t sxnxn = nxs * N;
    ws->w = (double *)malloc(sizeof(double) * N);
    ws->ln_w = (double *)malloc(sizeof(double) * N);
    ws->y_new = (double *)malloc(sizeof(double) * N);
    ws->ln_P = (double *)malloc(sizeof(double) * nxs);
    ws->ln_c = (double *)malloc(sizeof(double) * nxs);
    ws->c_val = (double *)malloc(sizeof(double) * nxs);
    ws->tmp_v = (double *)malloc(sizeof(double) * N);
    if (!ws->w || !ws->ln_w || !ws->y_new || !ws->ln_P || !ws->ln_c || !ws->c_val || !ws->tmp_v) {
        return 0;
    }
#ifdef USE_LOG_EXP
    ws->ln_tau = (double *)malloc(sizeof(double) * sxnxn);
    if (!ws->ln_tau) return 0;
#endif
    if (has_io) {
        ws->pi_prime = (double *)malloc(sizeof(double) * sxnxn);
        ws->X = (double *)malloc(sizeof(double) * nxs);
        ws->X_new = (double *)malloc(sizeof(double) * nxs);
        ws->Y_sec = (double *)malloc(sizeof(double) * nxs);
        ws->fd_term = (double *)malloc(sizeof(double) * nxs);
        if (!ws->pi_prime || !ws->X || !ws->X_new || !ws->Y_sec || !ws->fd_term) return 0;
    }
    return 1;
}

static void free_workspace(Workspace *ws) {
    free(ws->w);
    free(ws->ln_w);
    free(ws->y_new);
    free(ws->ln_P);
    free(ws->ln_c);
    free(ws->c_val);
    free(ws->tmp_v);
    free(ws->ln_tau);
    free(ws->pi_prime);
    free(ws->X);
    free(ws->X_new);
    free(ws->Y_sec);
    free(ws->fd_term);
}

static int solve_scenario(
    uint32_t N,
    uint32_t S,
    int has_io,
    int numeraire_mode,
    uint32_t ref_idx,
    uint32_t max_iter,
    double tol,
    double damp,
    double world_va,
    const double * restrict theta,
    const double * restrict va,
    const double * restrict deficit,
    const double * restrict alpha,
    const double * restrict beta,
    const double * restrict gamma,
    const double * restrict pi,
    const double * restrict tau,
    Workspace *ws,
    double * restrict out_4n,
    uint32_t *out_iters,
    double *out_res
) {
    size_t nxs = (size_t)N * S;

    double * restrict w = ws->w;
    double * restrict ln_w = ws->ln_w;
    double * restrict y_new = ws->y_new;
    double * restrict ln_P = ws->ln_P;
    double * restrict ln_c = ws->ln_c;
    double * restrict tmp_v = ws->tmp_v;
#ifdef USE_LOG_EXP
    size_t sxnxn = nxs * N;
    double * restrict ln_tau = ws->ln_tau;
#else
    double * restrict c_val = ws->c_val;
#endif
    double * restrict pi_prime = ws->pi_prime;
    double * restrict X = ws->X;
    double * restrict X_new = ws->X_new;
    double * restrict Y_sec = ws->Y_sec;
    double * restrict fd_term = ws->fd_term;

#ifdef USE_LOG_EXP
    for (size_t k = 0; k < sxnxn; ++k) {
        double t = tau[k];
        ln_tau[k] = (t == 1.0) ? 0.0 : log(t);
    }
#endif

    for (uint32_t i = 0; i < N; ++i) w[i] = 1.0;
    memset(ln_P, 0, sizeof(double) * nxs);

    if (has_io) {
        for (uint32_t j = 0; j < N; ++j) {
            double I_j = va[j] + deficit[j];
            for (uint32_t s = 0; s < S; ++s) {
                X[(size_t)j * S + s] = alpha[(size_t)j * S + s] * I_j * 2.0;
            }
        }
    }

    uint32_t iters = 0;
    double max_res = 1.0;
    int converged = 0;

    for (uint32_t it = 1; it <= max_iter; ++it) {
        iters = it;
        for (uint32_t i = 0; i < N; ++i) ln_w[i] = (w[i] == 1.0) ? 0.0 : log(w[i]);

        if (!has_io) {
            double th = theta[0];
            double neg_th = -th;
            double inv_neg_th = -1.0 / th;
            memset(y_new, 0, sizeof(double) * N);

            for (uint32_t j = 0; j < N; ++j) {
                const double * restrict pi_row = pi + (size_t)j * N;
#ifdef USE_LOG_EXP
                const double * restrict lt_row = ln_tau + (size_t)j * N;
                for (uint32_t i = 0; i < N; ++i) {
                    tmp_v[i] = pi_row[i] * exp(neg_th * (ln_w[i] + lt_row[i]));
                }
#else
                const double * restrict tau_row = tau + (size_t)j * N;
                for (uint32_t i = 0; i < N; ++i) {
                    tmp_v[i] = pi_row[i] * pow(w[i] * tau_row[i], neg_th);
                }
#endif
                double phi = 0.0;
                for (uint32_t i = 0; i < N; ++i) phi += tmp_v[i];
                ln_P[j] = inv_neg_th * log(phi);
                double scale = (w[j] * va[j] + deficit[j]) / phi;
                for (uint32_t i = 0; i < N; ++i) {
                    y_new[i] += scale * tmp_v[i];
                }
            }

            max_res = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                double r = fabs(y_new[i] - w[i] * va[i]) / va[i];
                if (isnan(r) || r > max_res) max_res = r;
            }
            if (isfinite(max_res) && max_res < tol) {
                converged = 1;
                break;
            }
            if (!isfinite(max_res) || it == max_iter) {
                converged = 0;
                break;
            }

            double sum_wva = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                w[i] = (1.0 - damp) * w[i] + damp * (y_new[i] / va[i]);
                sum_wva += w[i] * va[i];
            }
            double norm = (numeraire_mode == 0) ? (world_va / sum_wva) : (1.0 / w[ref_idx]);
            for (uint32_t i = 0; i < N; ++i) w[i] *= norm;
        } else {
            /* 1. Inner price-cost fixed point (normalize pi_prime ONCE after convergence!) */
            for (int p_it = 0; p_it < 200; ++p_it) {
                for (uint32_t i = 0; i < N; ++i) {
                    for (uint32_t s = 0; s < S; ++s) {
                        double acc = beta[(size_t)i * S + s] * ln_w[i];
                        const double * restrict g_row = gamma + ((size_t)i * S + s) * S;
                        const double * restrict lp_row = ln_P + (size_t)i * S;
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
#ifdef USE_LOG_EXP
                    const double * restrict lnc_s = ln_c + (size_t)s * N;
#else
                    const double * restrict cv_s = c_val + (size_t)s * N;
#endif
                    for (uint32_t j = 0; j < N; ++j) {
                        size_t off = ((size_t)s * N + j) * N;
                        const double * restrict pi_row = pi + off;
                        double * restrict pp_row = pi_prime + off;
#ifdef USE_LOG_EXP
                        const double * restrict lt_row = ln_tau + off;
                        for (uint32_t i = 0; i < N; ++i) {
                            pp_row[i] = pi_row[i] * exp(neg_th * (lnc_s[i] + lt_row[i]));
                        }
#else
                        const double * restrict tau_row = tau + off;
                        for (uint32_t i = 0; i < N; ++i) {
                            pp_row[i] = pi_row[i] * pow(cv_s[i] * tau_row[i], neg_th);
                        }
#endif
                        double phi = 0.0;
                        for (uint32_t i = 0; i < N; ++i) phi += pp_row[i];
                        fd_term[(size_t)s * N + j] = 1.0 / phi;
                        double lnp_new = inv_neg_th * log(phi);
                        double diff = fabs(lnp_new - ln_P[(size_t)j * S + s]);
                        if (isnan(diff) || diff > max_pdiff) max_pdiff = diff;
                        ln_P[(size_t)j * S + s] = lnp_new;
                    }
                }
                if (!isfinite(max_pdiff) || max_pdiff < 1e-13) break;
            }

            /* Normalize pi_prime ONCE after price-cost convergence */
            for (size_t row = 0; row < nxs; ++row) {
                double inv_phi = fd_term[row];
                double * restrict pp_row = pi_prime + row * N;
                for (uint32_t i = 0; i < N; ++i) pp_row[i] *= inv_phi;
            }

            /* 2. Inner I-O goods market clearing (unit-stride Y_sec[s * N + i]) */
            for (uint32_t j = 0; j < N; ++j) {
                double I_p = w[j] * va[j] + deficit[j];
                for (uint32_t s = 0; s < S; ++s) {
                    fd_term[(size_t)j * S + s] = alpha[(size_t)j * S + s] * I_p;
                }
            }
            for (int x_it = 0; x_it < 300; ++x_it) {
                memset(Y_sec, 0, sizeof(double) * nxs);
                for (uint32_t s = 0; s < S; ++s) {
                    double * restrict y_s = Y_sec + (size_t)s * N;
                    for (uint32_t j = 0; j < N; ++j) {
                        double xjs = X[(size_t)j * S + s];
                        const double * restrict pp_row = pi_prime + ((size_t)s * N + j) * N;
                        for (uint32_t i = 0; i < N; ++i) {
                            y_s[i] += xjs * pp_row[i];
                        }
                    }
                }
                double max_xdiff = 0.0;
                double max_xval = 1e-30;
                for (uint32_t j = 0; j < N; ++j) {
                    double * restrict xn_row = X_new + (size_t)j * S;
                    const double * restrict fd_row = fd_term + (size_t)j * S;
                    for (uint32_t r = 0; r < S; ++r) xn_row[r] = fd_row[r];
                    for (uint32_t s = 0; s < S; ++s) {
                        double yjs = Y_sec[(size_t)s * N + j];
                        const double * restrict g_row = gamma + ((size_t)j * S + s) * S;
                        for (uint32_t r = 0; r < S; ++r) {
                            xn_row[r] += yjs * g_row[r];
                        }
                    }
                    double * restrict x_row = X + (size_t)j * S;
                    for (uint32_t r = 0; r < S; ++r) {
                        double d = fabs(xn_row[r] - x_row[r]);
                        if (isnan(d) || d > max_xdiff) max_xdiff = d;
                        if (isnan(xn_row[r]) || xn_row[r] > max_xval) max_xval = xn_row[r];
                        x_row[r] = xn_row[r];
                    }
                }
                if (!isfinite(max_xdiff) || !isfinite(max_xval) || max_xdiff < 1e-14 * max_xval) {
                    break;
                }
            }

            /* 3. Labor market clearing (unit-stride Y_sec[s * N + i]) */
            memset(Y_sec, 0, sizeof(double) * nxs);
            for (uint32_t s = 0; s < S; ++s) {
                double * restrict y_s = Y_sec + (size_t)s * N;
                for (uint32_t j = 0; j < N; ++j) {
                    double xjs = X[(size_t)j * S + s];
                    const double * restrict pp_row = pi_prime + ((size_t)s * N + j) * N;
                    for (uint32_t i = 0; i < N; ++i) {
                        y_s[i] += xjs * pp_row[i];
                    }
                }
            }
            max_res = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                double van = 0.0;
                for (uint32_t s = 0; s < S; ++s) {
                    van += beta[(size_t)i * S + s] * Y_sec[(size_t)s * N + i];
                }
                y_new[i] = van;
                double r = fabs(van - w[i] * va[i]) / va[i];
                if (isnan(r) || r > max_res) max_res = r;
            }
            if (isfinite(max_res) && max_res < tol) {
                converged = 1;
                break;
            }
            if (!isfinite(max_res) || it == max_iter) {
                converged = 0;
                break;
            }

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
    return converged;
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
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return 2;
    }
    long fsize_l = ftell(fp);
    if (fsize_l < 64) {
        fprintf(stderr, "Truncated input\n");
        fclose(fp);
        return 2;
    }
    size_t fsize = (size_t)fsize_l;
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(fsize);
    if (!buf || fread(buf, 1, fsize, fp) != fsize) {
        fprintf(stderr, "Read error\n");
        free(buf);
        fclose(fp);
        return 2;
    }
    fclose(fp);

    const HatHeader *h = (const HatHeader *)buf;
    const double *theta, *va, *deficit, *alpha, *beta, *gamma, *pi, *tau_all;
    if (!validate_header_and_inputs(
            h, fsize, &theta, &va, &deficit, &alpha, &beta, &gamma, &pi, &tau_all)) {
        fprintf(stderr, "ERROR: Invalid or truncated HATALG01 input\n");
        free(buf);
        return 2;
    }

    uint32_t N = h->N, S = h->S, M = h->M;
    int has_io = (h->flags & 1) != 0;
    int numeraire_mode = (h->flags >> 1) & 1;

    double world_va = 0.0;
    for (uint32_t i = 0; i < N; ++i) world_va += va[i];

    Workspace ws;
    if (!alloc_workspace(&ws, N, S, has_io)) {
        fprintf(stderr, "Out of memory\n");
        free_workspace(&ws);
        free(buf);
        return 3;
    }

    double *out_all = (double *)malloc(sizeof(double) * (size_t)M * (4 * (size_t)N + 2));
    uint32_t *iters_arr = (uint32_t *)malloc(sizeof(uint32_t) * M);
    double *res_arr = (double *)malloc(sizeof(double) * M);
    if (!out_all || !iters_arr || !res_arr) {
        fprintf(stderr, "Out of memory\n");
        free(out_all);
        free(iters_arr);
        free(res_arr);
        free_workspace(&ws);
        free(buf);
        return 3;
    }

    int all_converged = 1;
    double t0 = now_ms();
    for (uint32_t m = 0; m < M; ++m) {
        double *slot = out_all + (size_t)m * (4 * (size_t)N + 2);
        const double *tau_m = tau_all + (size_t)m * S * N * N;
        int conv = solve_scenario(
            N, S, has_io, numeraire_mode, h->ref_idx, h->max_iter, h->tol, h->damp, world_va,
            theta, va, deficit, alpha, beta, gamma, pi, tau_m,
            &ws, slot + 2, &iters_arr[m], &res_arr[m]
        );
        if (!conv) all_converged = 0;
        slot[0] = (double)iters_arr[m];
        slot[1] = res_arr[m];
    }
    double compute_ms = now_ms() - t0;

    printf("COMPUTE_MS=%.16e\n", compute_ms);
    printf("SCENARIOS=%u\n", M);
    printf("CONVERGED=%d\n", all_converged);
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
            free(out_all);
            free(iters_arr);
            free(res_arr);
            free_workspace(&ws);
            free(buf);
            return 4;
        }
        fwrite(out_all, sizeof(double), (size_t)M * (4 * (size_t)N + 2), ofp);
        fclose(ofp);
    }

    free(out_all);
    free(iters_arr);
    free(res_arr);
    free_workspace(&ws);
    free(buf);
    return all_converged ? 0 : 6;
}
