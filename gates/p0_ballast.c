/*
 * Phase 0 — programme témoin du protocole « 8 Go ».
 *
 * Verrouille de la mémoire vive (non paginable) jusqu'à ne laisser que
 * <Gio> de mémoire disponible sur la machine, pour que le cache de fichiers
 * de Windows ne puisse pas garder un modèle en mémoire à la place du moteur
 * testé. Se termine tout seul après <secondes>.
 *
 * Usage : p0_ballast <Gio a laisser disponibles> <secondes>
 * Compiler : gcc -O2 gates/p0_ballast.c -o build/p0_ballast.exe -lpsapi
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <psapi.h>

#define GIB ((double)(1ull << 30))
#define CHUNK ((SIZE_T)256 << 20)

static double available_gib(void)
{
    PERFORMANCE_INFORMATION pi = { 0 };
    pi.cb = sizeof pi;
    GetPerformanceInfo(&pi, sizeof pi);
    return (double)pi.PhysicalAvailable * pi.PageSize / GIB;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage : p0_ballast <Gio a laisser disponibles> <secondes>\n"); return 2; }
    double target = atof(argv[1]);
    int seconds = atoi(argv[2]);
    if (target < 4.0 || seconds < 1 || seconds > 3600) { fprintf(stderr, "valeurs refusees (au moins 4 Gio, au plus 3600 s)\n"); return 2; }

    double before = available_gib();
    double want = before - target;
    if (want <= 0) { printf("PRET rien a verrouiller : %.1f Gio disponibles\n", before); fflush(stdout); Sleep(seconds * 1000); return 0; }

    SIZE_T total = (SIZE_T)(want * GIB) / CHUNK * CHUNK, locked = 0;
    if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), total + ((SIZE_T)64 << 20), total + ((SIZE_T)256 << 20), 0)) {
        fprintf(stderr, "agrandissement de la memoire residente refuse (erreur %lu)\n", GetLastError());
        return 1;
    }
    while (locked < total) {
        void *p = VirtualAlloc(NULL, CHUNK, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p || !VirtualLock(p, CHUNK)) {
            fprintf(stderr, "verrouillage arrete a %.1f Gio (erreur %lu)\n", locked / GIB, GetLastError());
            break;
        }
        memset(p, 0x5A, CHUNK);
        locked += CHUNK;
    }
    printf("PRET %.1f Gio verrouilles : memoire disponible %.1f -> %.1f Gio (cible %.1f)\n",
           locked / GIB, before, available_gib(), target);
    fflush(stdout);
    Sleep(seconds * 1000);
    return 0;
}
