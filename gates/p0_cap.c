/*
 * Phase 0 — lanceur du protocole « 8 Go ».
 *
 * Lance une commande dans un Job Object Windows avec, au choix :
 *   - un plafond dur sur la mémoire résidente (working set), en Gio ;
 *   - une limite sur la mémoire réservée (commit), en Gio.
 * À la fin, affiche les pics réellement atteints et l'état de la mémoire
 * de la machine avant et après.
 *
 * Usage : p0_cap <Gio résidents, 0 = libre> <Gio réservés, 0 = libre> <commande> [arguments...]
 * Compiler : gcc -O2 gates/p0_cap.c -o build/p0_cap.exe -lpsapi
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <psapi.h>

#define GIB ((double)(1ull << 30))

static void machine(const char *when)
{
    PERFORMANCE_INFORMATION pi = { 0 };
    pi.cb = sizeof pi;
    GetPerformanceInfo(&pi, sizeof pi);
    printf("[p0_cap] machine %s : memoire disponible %.1f Gio sur %.1f\n", when,
           (double)pi.PhysicalAvailable * pi.PageSize / GIB, (double)pi.PhysicalTotal * pi.PageSize / GIB);
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage : p0_cap <Gio residents> <Gio reserves> <commande> [arguments...]\n"); return 2; }
    double ws_gib = atof(argv[1]), commit_gib = atof(argv[2]);

    /* ligne de commande : chaque argument entre guillemets */
    static char cmd[32768];
    size_t n = 0;
    for (int i = 3; i < argc; i++)
        n += (size_t)snprintf(cmd + n, sizeof cmd - n, "%s\"%s\"", i > 3 ? " " : "", argv[i]);

    HANDLE job = CreateJobObjectA(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li = { 0 };
    /* Le plafond de memoire residente au niveau du Job Object demande les droits
       administrateur (erreur 1314 sans eux). Il est donc pose sur le processus
       lui-meme, plus bas, avec le drapeau "plafond dur". */
    if (commit_gib > 0) {
        li.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_MEMORY;
        li.JobMemoryLimit = (SIZE_T)(commit_gib * GIB);
    }
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li)) {
        fprintf(stderr, "[p0_cap] limites refusees (erreur %lu)\n", GetLastError());
        return 2;
    }

    STARTUPINFOA si = { 0 };
    PROCESS_INFORMATION pr = { 0 };
    si.cb = sizeof si;
    if (!CreateProcessA(NULL, cmd, NULL, NULL, TRUE, CREATE_SUSPENDED, NULL, NULL, &si, &pr)) {
        fprintf(stderr, "[p0_cap] lancement impossible (erreur %lu)\n", GetLastError());
        return 2;
    }
    if (!AssignProcessToJobObject(job, pr.hProcess)) {
        fprintf(stderr, "[p0_cap] rattachement au Job Object impossible (erreur %lu)\n", GetLastError());
        TerminateProcess(pr.hProcess, 2);
        return 2;
    }
    if (ws_gib > 0 &&
        !SetProcessWorkingSetSizeEx(pr.hProcess, 64u << 20, (SIZE_T)(ws_gib * GIB),
                                    QUOTA_LIMITS_HARDWS_MAX_ENABLE | QUOTA_LIMITS_HARDWS_MIN_DISABLE)) {
        fprintf(stderr, "[p0_cap] plafond de memoire residente refuse (erreur %lu)\n", GetLastError());
        TerminateProcess(pr.hProcess, 2);
        return 2;
    }
    machine("avant");
    ResumeThread(pr.hThread);
    WaitForSingleObject(pr.hProcess, INFINITE);

    DWORD code = 0;
    GetExitCodeProcess(pr.hProcess, &code);
    PROCESS_MEMORY_COUNTERS_EX m = { 0 };
    m.cb = sizeof m;
    GetProcessMemoryInfo(pr.hProcess, (PROCESS_MEMORY_COUNTERS *)&m, sizeof m);
    machine("apres");
    printf("[p0_cap] plafonds : residents %s%.1f Gio, reserves %s%.1f Gio\n",
           ws_gib > 0 ? "" : "aucun ", ws_gib, commit_gib > 0 ? "" : "aucun ", commit_gib);
    printf("[p0_cap] pics atteints : memoire residente %.2f Gio, memoire reservee %.2f Gio, defauts de page %lu\n",
           (double)m.PeakWorkingSetSize / GIB, (double)m.PeakPagefileUsage / GIB, m.PageFaultCount);
    printf("[p0_cap] code de sortie %lu\n", code);
    return (int)code;
}
