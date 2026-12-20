/*
 * Vitesse de lecture réelle du SSD, sans le cache de Windows
 * (FILE_FLAG_NO_BUFFERING) : c'est ce que verrait un moteur qui va chercher
 * des poids sur le disque au lieu de la mémoire vive.
 *
 * Usage : qk_disk.exe <gros fichier>      (lecture seule)
 * Compiler : gcc -O2 -fopenmp prototypes/qk_disk.c -o build/qk_disk.exe
 */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#define MIB ((size_t)1 << 20)

static double now_s(void)
{
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static HANDLE open_raw(const char *path)
{
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING, NULL);
    if (h == INVALID_HANDLE_VALUE) { printf("ouverture impossible : %s\n", path); exit(2); }
    return h;
}

static int read_at(HANDLE h, void *buf, uint64_t off, DWORD len)
{
    OVERLAPPED ov = { 0 };
    DWORD got = 0;
    ov.Offset = (DWORD)off;
    ov.OffsetHigh = (DWORD)(off >> 32);
    return ReadFile(h, buf, len, &got, &ov) && got == len;
}

/* Lectures aléatoires de `block` octets réparties sur tout le fichier. */
static double random_gbs(const char *path, uint64_t nblocks_file, size_t block, int threads, int reads_per_thread)
{
    double t0 = now_s();
    int ok = 1;
    #pragma omp parallel num_threads(threads) reduction(&:ok)
    {
        HANDLE h = open_raw(path);
        void *buf = VirtualAlloc(NULL, block, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        uint64_t s = 0x9E3779B97F4A7C15ULL * (uint64_t)(omp_get_thread_num() + 1);
        for (int i = 0; i < reads_per_thread; i++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            ok &= read_at(h, buf, (s % nblocks_file) * block, (DWORD)block);
        }
        VirtualFree(buf, 0, MEM_RELEASE);
        CloseHandle(h);
    }
    double dt = now_s() - t0;
    if (!ok) { puts("erreur de lecture"); exit(2); }
    return (double)threads * reads_per_thread * (double)block / dt / 1e9;
}

int main(int argc, char **argv)
{
    if (argc < 2) { puts("usage : qk_disk <fichier>"); return 2; }
    HANDLE h = open_raw(argv[1]);
    LARGE_INTEGER sz;
    GetFileSizeEx(h, &sz);
    uint64_t size = (uint64_t)sz.QuadPart;
    printf("fichier : %.2f Go\n", (double)size / 1e9);

    /* séquentiel, blocs de 8 Mio, un seul thread */
    size_t blk = 8 * MIB;
    void *buf = VirtualAlloc(NULL, blk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    uint64_t n = size / blk;
    double t0 = now_s();
    for (uint64_t i = 0; i < n; i++)
        if (!read_at(h, buf, i * blk, (DWORD)blk)) { puts("erreur de lecture"); return 2; }
    double dt = now_s() - t0;
    printf("sequentiel, 1 thread          : %5.2f Go/s\n", (double)(n * blk) / dt / 1e9);
    CloseHandle(h);

    /* tailles utiles : 1 Mio (reference), 576 Kio (un expert Q4_K de Qwen4 :
       512 x 2048 poids), 64 Kio, 4 Kio (une ligne de la table de n-grammes). */
    static const int ths[] = { 1, 4, 8, 16, 32 };
    static const size_t blks[] = { MIB, 576 * 1024, 64 * 1024, 4096 };
    for (int b = 0; b < 4; b++)
        for (int i = 0; i < 5; i++) {
            int total = blks[b] >= 512 * 1024 ? 3000 : (blks[b] > 4096 ? 20000 : 60000);
            double t0r = now_s();
            double g = random_gbs(argv[1], size / blks[b], blks[b], ths[i], total / ths[i]);
            double dtr = now_s() - t0r;
            int n_reads = ths[i] * (total / ths[i]);
            printf("aleatoire %4zu Kio, %2d thread(s) : %5.2f Go/s  %8.0f lectures/s\n",
                   blks[b] / 1024, ths[i], g, n_reads / dtr);
        }
    return 0;
}
