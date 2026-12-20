/*
 * Phase 5 — la charge du test en charge (porte P5.4).
 *
 * Tient la place d'un navigateur et d'autres programmes ouverts à côté du moteur : <fils> fils
 * qui travaillent chacun <pourcent> % du temps, par périodes de 40 ms. Le travail est un
 * parcours d'une table de 64 Mo propre à chaque fil : il occupe un cœur et aussi la mémoire,
 * comme un vrai programme. La charge est la même à chaque lancement.
 *
 * Charge de la porte P5.4 : 4 fils à 50 %, soit 2 cœurs occupés sur les 6 de la machine.
 *
 * Usage : p5_charge <fils> <pourcent> <secondes>
 * Compiler : gcc -O2 gates/p5_charge.c -o build/p5_charge.exe
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#define PERIOD_MS 40.0
#define TABLE ((size_t)64 << 20)

static double duty, seconds;
static LARGE_INTEGER freq;
static volatile LONG64 turns;

static double now_ms(void)
{
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return 1000.0 * (double)t.QuadPart / (double)freq.QuadPart;
}

static DWORD WINAPI work(LPVOID arg)
{
    uint64_t *table = malloc(TABLE);
    size_t n = TABLE / sizeof *table, i = (size_t)(uintptr_t)arg * 7919;
    uint64_t x = 0x9e3779b97f4a7c15ull + (uintptr_t)arg;
    if (!table)
        return 1;
    for (size_t k = 0; k < n; k++)
        table[k] = k;
    double start = now_ms(), end = start + 1000.0 * seconds;
    for (double t = start; t < end; t = now_ms()) {
        double stop = t + PERIOD_MS * duty;
        while (now_ms() < stop) {
            for (int k = 0; k < 4096; k++) { /* sauts dans la table : calcul et mémoire */
                x = x * 6364136223846793005ull + table[i];
                i = (size_t)(x >> 33) % n;
                table[i] += x;
            }
            InterlockedIncrement64(&turns);
        }
        double rest = PERIOD_MS * (1.0 - duty);
        if (rest >= 1.0)
            Sleep((DWORD)rest);
    }
    free(table);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage : p5_charge <fils> <pourcent> <secondes>\n");
        return 2;
    }
    int n = atoi(argv[1]);
    duty = atof(argv[2]) / 100.0;
    seconds = atof(argv[3]);
    if (n < 1 || n > 64 || duty <= 0.0 || duty > 1.0 || seconds <= 0.0) {
        fprintf(stderr, "erreur : arguments hors limites\n");
        return 2;
    }
    QueryPerformanceFrequency(&freq);
    timeBeginPeriod(1); /* pour que les pauses de 20 ms durent 20 ms */
    HANDLE th[64];
    for (int k = 0; k < n; k++)
        th[k] = CreateThread(NULL, 0, work, (LPVOID)(uintptr_t)k, 0, NULL);
    printf("PRET : %d fils a %.0f %% pendant %.0f s (equivalent %.1f coeurs)\n", n, 100.0 * duty, seconds, n * duty);
    fflush(stdout);
    WaitForMultipleObjects((DWORD)n, th, TRUE, INFINITE);
    timeEndPeriod(1);
    printf("FIN : %lld tours de travail\n", (long long)turns);
    return 0;
}
