/*
 * Phase 0 — que bride réellement une limite mémoire Windows ?
 *
 * Le processus se place lui-même dans un Job Object limité à 1 Gio de mémoire,
 * puis :
 *   A. lit en entier un fichier de plusieurs Go ouvert en mmap (comme llama.cpp) ;
 *   B. tente de réserver 2 Gio de mémoire ordinaire ;
 *   C. ajoute un plafond dur de 1 Gio sur le « working set » et relit le fichier.
 *
 * Usage : p0_jobtest.exe <gros fichier>
 * Compiler : gcc -O2 gates/p0_jobtest.c -o build/p0_jobtest.exe -lpsapi
 */
#include <stdint.h>
#include <stdio.h>
#include <windows.h>
#include <psapi.h>

#define GIB ((SIZE_T)1 << 30)

static double now_s(void)
{
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static void report(const char *what)
{
    PROCESS_MEMORY_COUNTERS_EX m = { 0 };
    m.cb = sizeof m;
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&m, sizeof m);
    printf("  %-34s working set %6.2f Gio (pic %6.2f) | memoire engagee %6.2f Gio (pic %6.2f)\n", what,
           (double)m.WorkingSetSize / GIB, (double)m.PeakWorkingSetSize / GIB,
           (double)m.PrivateUsage / GIB, (double)m.PeakPagefileUsage / GIB);
}

static uint64_t touch(const uint8_t *p, uint64_t size, double *secs)
{
    uint64_t sum = 0;
    double t0 = now_s();
    const volatile uint8_t *q = p; /* volatile : le compilateur ne peut pas supprimer la lecture */
    for (uint64_t i = 0; i < size; i += 4096) sum += q[i];
    *secs = now_s() - t0;
    return sum;
}

int main(int argc, char **argv)
{
    if (argc < 2) { puts("usage : p0_jobtest <fichier>"); return 2; }

    HANDLE job = CreateJobObjectA(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li = { 0 };
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    li.JobMemoryLimit = GIB;
    li.ProcessMemoryLimit = GIB;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li) ||
        !AssignProcessToJobObject(job, GetCurrentProcess())) {
        printf("mise en place du Job Object impossible (erreur %lu)\n", GetLastError());
        return 2;
    }
    puts("Job Object en place : limite memoire de 1 Gio");

    HANDLE f = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    HANDLE map = CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
    const uint8_t *p = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    if (!p) { printf("mmap impossible (erreur %lu)\n", GetLastError()); return 2; }
    printf("fichier en mmap : %.2f Gio\n", (double)sz.QuadPart / GIB);

    double s;
    puts("A. lecture du fichier en mmap sous la limite de 1 Gio");
    uint64_t c1 = touch(p, (uint64_t)sz.QuadPart, &s);
    printf("  somme de controle %llu\n", (unsigned long long)c1);
    printf("  lu en entier en %.2f s (%.1f Gio/s)\n", s, (double)sz.QuadPart / GIB / s);
    report("apres lecture mmap");

    puts("B. reservation de 2 Gio de memoire ordinaire sous la meme limite");
    void *v = VirtualAlloc(NULL, 2 * GIB, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    printf("  %s (erreur %lu)\n", v ? "ACCEPTEE" : "refusee", v ? 0 : GetLastError());
    if (v) VirtualFree(v, 0, MEM_RELEASE);

    puts("C. plafond dur de 1 Gio sur le working set, puis relecture");
    if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), 64 << 20, GIB,
                                    QUOTA_LIMITS_HARDWS_MAX_ENABLE | QUOTA_LIMITS_HARDWS_MIN_DISABLE)) {
        printf("  plafond impossible (erreur %lu)\n", GetLastError());
        return 2;
    }
    report("juste apres le plafond");
    uint64_t c2 = touch(p, (uint64_t)sz.QuadPart, &s);
    printf("  somme de controle %llu\n", (unsigned long long)c2);
    printf("  relu en entier en %.2f s (%.1f Gio/s)\n", s, (double)sz.QuadPart / GIB / s);
    report("apres relecture");

    PERFORMANCE_INFORMATION pi = { 0 };
    pi.cb = sizeof pi;
    GetPerformanceInfo(&pi, sizeof pi);
    printf("cache de fichiers Windows : %.2f Gio | memoire disponible : %.2f Gio\n",
           (double)pi.SystemCache * pi.PageSize / GIB, (double)pi.PhysicalAvailable * pi.PageSize / GIB);
    return 0;
}
