/*
 * Le "mur" : débit réel quand les poids ne tiennent plus en cache.
 *
 * Simule ce que fait un moteur pour générer un mot : parcourir 2 Go de poids
 * une fois, ligne par ligne, contre un vecteur d'activations qui reste en
 * cache. Mesuré pour 1 à 12 threads, en INT8 puis en Q4.
 *
 * Compiler : gcc -O2 -fopenmp prototypes/qk_wall.c build/qk_*.o (voir prototypes/build.ps1 -Wall)
 */
#include "qkernels.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define COLS   4096                      /* poids par ligne */
#define BYTES  ((size_t)2 << 30)         /* 2 Gio de poids  */
#define PASSES 5

static const int thread_counts[] = { 1, 2, 3, 4, 6, 8, 12 };
#define NT (sizeof thread_counts / sizeof thread_counts[0])

int main(void)
{
    const qk_ops *o = qk_best();
    uint8_t *W = malloc(BYTES);
    if (!W) { puts("memoire insuffisante"); return 2; }
    printf("noyaux : %s, poids : %.1f Gio, %d coeurs logiques\n",
           o->name, (double)BYTES / (double)((size_t)1 << 30), omp_get_max_threads());

    /* ---- INT8 : 1 octet par poids ------------------------------------ */
    {
        ptrdiff_t rows = (ptrdiff_t)(BYTES / COLS);
        static int8_t x[COLS];
        for (int i = 0; i < COLS; i++) x[i] = (int8_t)(i * 37 + 11);
        #pragma omp parallel for schedule(static)
        for (ptrdiff_t r = 0; r < rows; r++)
            for (int i = 0; i < COLS; i++) W[(size_t)r * COLS + i] = (uint8_t)(r + i * 13);

        printf("\nINT8 (1 octet/poids)\n%8s %10s %16s\n", "threads", "Go/s", "Md poids/s");
        for (size_t t = 0; t < NT; t++) {
            double best = 1e30;
            long long sink = 0;
            for (int p = 0; p < PASSES; p++) {
                double t0 = omp_get_wtime();
                long long sum = 0;
                #pragma omp parallel for schedule(static) num_threads(thread_counts[t]) reduction(+:sum)
                for (ptrdiff_t r = 0; r < rows; r++)
                    sum += o->dot_s8s8((const int8_t *)W + (size_t)r * COLS, x, COLS);
                double dt = omp_get_wtime() - t0;
                if (dt < best) best = dt;
                sink += sum;
            }
            double w = (double)rows * COLS / best;
            printf("%8d %10.1f %16.1f   (controle %lld)\n", thread_counts[t], w / 1e9, w / 1e9, sink & 0xFF);
        }
    }

    /* ---- Q4 : 18 octets pour 32 poids -------------------------------- */
    {
        const size_t bpr = COLS / QK_BLOCK;                     /* blocs par ligne */
        ptrdiff_t rows = (ptrdiff_t)(BYTES / (bpr * sizeof(qk_block_q4)));
        qk_block_q4 *Wq = (qk_block_q4 *)W;
        static qk_block_q8 x[COLS / QK_BLOCK];
        for (size_t b = 0; b < bpr; b++) {
            x[b].d = 0x2C00;
            for (int j = 0; j < QK_BLOCK; j++) x[b].qs[j] = (int8_t)(b * 29 + j * 7);
        }
        #pragma omp parallel for schedule(static)
        for (ptrdiff_t r = 0; r < rows; r++)
            for (size_t b = 0; b < bpr; b++) {
                qk_block_q4 *q = &Wq[(size_t)r * bpr + b];
                q->d = 0x3C00;
                for (int j = 0; j < 16; j++) q->qs[j] = (uint8_t)(r + b * 5 + j * 3);
            }

        printf("\nQ4 (0,5625 octet/poids)\n%8s %10s %16s %28s\n",
               "threads", "Go/s", "Md poids/s", "passes/s sur 7 Md de poids");
        for (size_t t = 0; t < NT; t++) {
            double best = 1e30, sink = 0;
            for (int p = 0; p < PASSES; p++) {
                double t0 = omp_get_wtime();
                double sum = 0;
                #pragma omp parallel for schedule(static) num_threads(thread_counts[t]) reduction(+:sum)
                for (ptrdiff_t r = 0; r < rows; r++)
                    sum += (double)o->dot_q4q8(Wq + (size_t)r * bpr, x, bpr);
                double dt = omp_get_wtime() - t0;
                if (dt < best) best = dt;
                sink += sum;
            }
            double w = (double)rows * COLS / best;
            double gbs = (double)rows * (double)(bpr * sizeof(qk_block_q4)) / best / 1e9;
            printf("%8d %10.1f %16.1f %28.1f   (controle %.0f)\n",
                   thread_counts[t], gbs, w / 1e9, w / 7e9, sink != sink ? -1.0 : 0.0);
        }
    }
    free(W);
    return 0;
}
