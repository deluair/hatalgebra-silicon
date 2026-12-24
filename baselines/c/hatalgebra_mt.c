/* Multi-core pthread C -O3 baseline for 100-scenario DEK tariff-grid sweeps. */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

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
    uint32_t tid;
    uint32_t nthreads;
    const HatHeader *h;
    const double *theta;
    const double *va;
    const double *deficit;
    const double *alpha;
    const double *beta;
    const double *gamma;
    const double *pi;
    const double *tau_all;
    double *out_all;
    int all_converged;
} WorkerArgs;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void *worker_fn(void *arg) {
    WorkerArgs *a = (WorkerArgs *)arg;
    const HatHeader *h = a->h;
    uint32_t N = h->N, S = h->S, M = h->M;
    int numeraire_mode = (h->flags >> 1) & 1;

    double world_va = 0.0;
    for (uint32_t i = 0; i < N; ++i) world_va += a->va[i];

    double *w = (double *)malloc(sizeof(double) * N);
    double *ln_w = (double *)malloc(sizeof(double) * N);
    double *y_new = (double *)malloc(sizeof(double) * N);
    double *ln_P = (double *)malloc(sizeof(double) * N);
    double *tmp_v = (double *)malloc(sizeof(double) * N);
    double *ln_tau = (double *)malloc(sizeof(double) * (size_t)N * N);

    double th = a->theta[0];
    double neg_th = -th;
    double inv_neg_th = -1.0 / th;
    int ok = 1;

    for (uint32_t m = a->tid; m < M; m += a->nthreads) {
        const double *tau_m = a->tau_all + (size_t)m * S * N * N;
        for (size_t k = 0; k < (size_t)N * N; ++k) {
            double t = tau_m[k];
            ln_tau[k] = (t == 1.0) ? 0.0 : log(t);
        }
        for (uint32_t i = 0; i < N; ++i) w[i] = 1.0;

        uint32_t iters = 0;
        double max_res = 1.0;
        int conv = 0;
        for (uint32_t it = 1; it <= h->max_iter; ++it) {
            iters = it;
            for (uint32_t i = 0; i < N; ++i) ln_w[i] = (w[i] == 1.0) ? 0.0 : log(w[i]);
            memset(y_new, 0, sizeof(double) * N);

            for (uint32_t j = 0; j < N; ++j) {
                const double *pi_row = a->pi + (size_t)j * N;
                const double *lt_row = ln_tau + (size_t)j * N;
                double phi = 0.0;
                for (uint32_t i = 0; i < N; ++i) {
                    double v = pi_row[i] * exp(neg_th * (ln_w[i] + lt_row[i]));
                    tmp_v[i] = v;
                    phi += v;
                }
                ln_P[j] = inv_neg_th * log(phi);
                double scale = (w[j] * a->va[j] + a->deficit[j]) / phi;
                for (uint32_t i = 0; i < N; ++i) y_new[i] += scale * tmp_v[i];
            }

            max_res = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                double r = fabs(y_new[i] - w[i] * a->va[i]) / a->va[i];
                if (isnan(r) || r > max_res) max_res = r;
            }
            if (isfinite(max_res) && max_res < h->tol) {
                conv = 1;
                break;
            }
            if (!isfinite(max_res) || it == h->max_iter) {
                conv = 0;
                break;
            }

            double sum_wva = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                w[i] = (1.0 - h->damp) * w[i] + h->damp * (y_new[i] / a->va[i]);
                sum_wva += w[i] * a->va[i];
            }
            double norm = (numeraire_mode == 0) ? (world_va / sum_wva) : (1.0 / w[h->ref_idx]);
            for (uint32_t i = 0; i < N; ++i) w[i] *= norm;
        }
        if (!conv) ok = 0;

        double *slot = a->out_all + (size_t)m * (4 * (size_t)N + 2);
        slot[0] = (double)iters;
        slot[1] = max_res;
        for (uint32_t i = 0; i < N; ++i) {
            double hat_P = exp(ln_P[i]);
            double I_base = a->va[i] + a->deficit[i];
            double I_prime = w[i] * a->va[i] + a->deficit[i];
            slot[2 + (size_t)i * 4 + 0] = w[i];
            slot[2 + (size_t)i * 4 + 1] = hat_P;
            slot[2 + (size_t)i * 4 + 2] = w[i] / hat_P;
            slot[2 + (size_t)i * 4 + 3] = (I_prime / I_base) / hat_P;
        }
    }
    a->all_converged = ok;

    free(w);
    free(ln_w);
    free(y_new);
    free(ln_P);
    free(tmp_v);
    free(ln_tau);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <dataset.bin> [out.bin]\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 2; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return 2; }
    long fsize_l = ftell(fp);
    if (fsize_l < 64) { fclose(fp); return 2; }
    size_t fsize = (size_t)fsize_l;
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(fsize);
    if (!buf || fread(buf, 1, fsize, fp) != fsize) { free(buf); fclose(fp); return 2; }
    fclose(fp);

    const HatHeader *h = (const HatHeader *)buf;
    if (memcmp(h->magic, "HATALG01", 8) != 0 || (h->flags & 1) != 0 || h->S != 1) {
        fprintf(stderr, "hatalgebra_mt supports 1-sector DEK batch sweeps\n");
        free(buf);
        return 2;
    }
    uint32_t N = h->N, S = h->S, M = h->M;
    if (N == 0 || N > 10000 || M == 0 || M > 100000 || h->ref_idx >= N || h->max_iter == 0) {
        free(buf);
        return 2;
    }
    if (!isfinite(h->tol) || h->tol <= 0.0 || !isfinite(h->damp) || h->damp <= 0.0 || h->damp > 1.0) {
        free(buf);
        return 2;
    }
    uint64_t expected_bytes = 64ULL + 8ULL * (1ULL + 4ULL * N + (1ULL + M) * (uint64_t)N * N);
    if ((uint64_t)fsize < expected_bytes) {
        free(buf);
        return 2;
    }

    const double *p = (const double *)(buf + 64);
    const double *theta = p; p += S;
    const double *va = p; p += N;
    const double *deficit = p; p += N;
    const double *alpha = p; p += (size_t)N * S;
    const double *beta = p; p += (size_t)N * S;
    const double *pi = p; p += (size_t)S * N * N;
    const double *tau_all = p;

    if (!isfinite(theta[0]) || theta[0] <= 0.0) { free(buf); return 2; }
    for (uint32_t i = 0; i < N; ++i) {
        if (!isfinite(va[i]) || va[i] <= 0.0 || !isfinite(va[i] + deficit[i]) || va[i] + deficit[i] <= 0.0) {
            free(buf);
            return 2;
        }
    }

    double *out_all = (double *)malloc(sizeof(double) * (size_t)M * (4 * (size_t)N + 2));

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t nthreads = (ncpu > 0 && (uint32_t)ncpu < M) ? (uint32_t)ncpu : M;
    pthread_t *threads = (pthread_t *)malloc(sizeof(pthread_t) * nthreads);
    WorkerArgs *wargs = (WorkerArgs *)malloc(sizeof(WorkerArgs) * nthreads);

    double t0 = now_ms();
    for (uint32_t t = 0; t < nthreads; ++t) {
        wargs[t] = (WorkerArgs){
            t, nthreads, h, theta, va, deficit, alpha, beta, NULL, pi, tau_all, out_all, 1
        };
        pthread_create(&threads[t], NULL, worker_fn, &wargs[t]);
    }
    int all_converged = 1;
    for (uint32_t t = 0; t < nthreads; ++t) {
        pthread_join(threads[t], NULL);
        if (!wargs[t].all_converged) all_converged = 0;
    }
    double compute_ms = now_ms() - t0;

    printf("THREADS=%u\n", nthreads);
    printf("COMPUTE_MS=%.16e\n", compute_ms);
    printf("SCENARIOS=%u\n", M);
    printf("CONVERGED=%d\n", all_converged);
    uint32_t print_m = M < 5 ? M : 5;
    for (uint32_t m = 0; m < print_m; ++m) {
        const double *slot = out_all + (size_t)m * (4 * (size_t)N + 2);
        printf(
            "SCENARIO=%u ITERS=%u MAX_RESIDUAL=%.16e HAT_W_0=%.16e WELFARE_EXP_0=%.16e\n",
            m, (uint32_t)slot[0], slot[1], slot[2], slot[5]
        );
    }
    if (argc >= 3) {
        FILE *ofp = fopen(argv[2], "wb");
        if (ofp) {
            fwrite(out_all, sizeof(double), (size_t)M * (4 * (size_t)N + 2), ofp);
            fclose(ofp);
        }
    }

    free(threads);
    free(wargs);
    free(out_all);
    free(buf);
    return all_converged ? 0 : 6;
}
