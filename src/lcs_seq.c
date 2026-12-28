/*
 * lcs_seq.c — Longest Common Subsequence : version séquentielle (référence)
 * -------------------------------------------------------------------------
 * Auteur  : Hamza Mezzene — UIR, Programmation parallèle, Projet 1
 *
 * Phase 1 : remplissage de la matrice de programmation dynamique L (m+1)x(n+1)
 *           L[i][j] = L[i-1][j-1] + 1            si X[i-1] == Y[j-1]
 *           L[i][j] = max(L[i-1][j], L[i][j-1])  sinon
 *           L[0][j] = L[i][0] = 0
 * Phase 2 : backtracking depuis (m, n) pour reconstruire une LCS.
 *
 * Compilation : gcc -O2 lcs_seq.c -o lcs_seq
 * Utilisation : ./lcs_seq [fichier_entree | -] [-o fichier_lcs]
 *   - fichier_entree : fichier texte dont les deux premières lignes non vides
 *                      sont X et Y ("-" = entrée standard)
 *   - sans argument  : exemple du sujet (X = GAATTCAGTTA, Y = GGATCGA, LCS = 6)
 *   - -o fichier     : écrit la LCS complète (pour vérification)
 *
 * La dernière ligne affichée ("RESULT ...") est lue par le script de benchmark.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------ */
/* Utilitaires                                                          */
/* ------------------------------------------------------------------ */

/* Horloge murale haute résolution (secondes). */
static double wall_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Lit tout un flux dans un tampon alloué dynamiquement. */
static char *read_stream(FILE *f)
{
    size_t cap = 1 << 16, len = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;
    size_t r;
    while ((r = fread(buf + len, 1, cap - len - 1, f)) > 0) {
        len += r;
        if (len + 1 >= cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
    }
    buf[len] = '\0';
    return buf;
}

/* Extrait la prochaine ligne non vide (sans \r, \n, espaces de fin). */
static char *next_line(char **cursor)
{
    char *p = *cursor;
    while (*p == '\n' || *p == '\r' || *p == ' ' || *p == '\t') p++;
    if (*p == '\0') return NULL;
    char *start = p;
    while (*p && *p != '\n' && *p != '\r') p++;
    char *end = p;
    while (end > start && (end[-1] == ' ' || end[-1] == '\t')) end--;
    size_t len = (size_t)(end - start);
    char *s = malloc(len + 1);
    if (!s) return NULL;
    memcpy(s, start, len);
    s[len] = '\0';
    *cursor = p;
    return s;
}

/* Charge X et Y depuis un fichier (ou stdin si path == "-"). */
static int load_input(const char *path, char **X, char **Y)
{
    FILE *f = (strcmp(path, "-") == 0) ? stdin : fopen(path, "r");
    if (!f) { perror(path); return -1; }
    char *all = read_stream(f);
    if (f != stdin) fclose(f);
    if (!all) { fprintf(stderr, "Erreur : lecture impossible\n"); return -1; }
    char *cur = all;
    *X = next_line(&cur);
    *Y = next_line(&cur);
    free(all);
    if (!*X || !*Y) {
        fprintf(stderr, "Erreur : le fichier doit contenir deux lignes (X puis Y)\n");
        return -1;
    }
    return 0;
}

/* Affiche au plus 'max' caractères d'une chaîne. */
static void print_truncated(const char *label, const char *s, size_t len, size_t max)
{
    if (len <= max) printf("%s%s\n", label, s);
    else printf("%s%.*s... (%zu caracteres)\n", label, (int)max, s, len);
}

/* ------------------------------------------------------------------ */
/* Programme principal                                                 */
/* ------------------------------------------------------------------ */
int main(int argc, char **argv)
{
    const char *in_path = NULL, *out_path = NULL;
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "-o") == 0 && a + 1 < argc) out_path = argv[++a];
        else in_path = argv[a];
    }

    char *X, *Y;
    if (in_path) {
        if (load_input(in_path, &X, &Y) != 0) return EXIT_FAILURE;
    } else {                                   /* exemple du sujet */
        X = strdup("GAATTCAGTTA");
        Y = strdup("GGATCGA");
    }
    const size_t m = strlen(X), n = strlen(Y);
    const size_t W = n + 1;                    /* largeur d'une ligne de L */

    /* Matrice (m+1) x (n+1) stockée en un seul bloc contigu (row-major).
     * memset (hors chronométrage) initialise la ligne 0 et la colonne 0 à
     * zéro ET force l'allocation physique des pages : les défauts de page
     * ne sont ainsi pas comptés dans le temps de calcul. */
    int *L = malloc((m + 1) * W * sizeof(int));
    if (L) memset(L, 0, (m + 1) * W * sizeof(int));
    if (!L) {
        fprintf(stderr, "Erreur : allocation de %zu octets impossible\n",
                (m + 1) * W * sizeof(int));
        return EXIT_FAILURE;
    }

    /* ---------------- Phase 1 : remplissage ---------------- */
    double t0 = wall_time();
    for (size_t i = 1; i <= m; i++) {
        const char xi = X[i - 1];
        int *row  = L + i * W;          /* ligne i     */
        int *prev = L + (i - 1) * W;    /* ligne i - 1 */
        for (size_t j = 1; j <= n; j++) {
            if (xi == Y[j - 1])
                row[j] = prev[j - 1] + 1;
            else
                row[j] = (prev[j] >= row[j - 1]) ? prev[j] : row[j - 1];
        }
    }
    double t1 = wall_time();

    /* ---------------- Phase 2 : backtracking ---------------- */
    const int len = L[m * W + n];
    char *lcs = malloc((size_t)len + 1);
    if (!lcs) { fprintf(stderr, "Erreur : allocation\n"); return EXIT_FAILURE; }
    lcs[len] = '\0';
    size_t i = m, j = n;
    int k = len;
    while (i > 0 && j > 0) {
        if (X[i - 1] == Y[j - 1]) {            /* caractère commun */
            lcs[--k] = X[i - 1];
            i--; j--;
        } else if (L[(i - 1) * W + j] >= L[i * W + j - 1]) {
            i--;                                /* on monte */
        } else {
            j--;                                /* on va à gauche */
        }
    }
    double t2 = wall_time();

    /* ---------------- Résultats ---------------- */
    printf("Implementation : sequentielle\n");
    printf("m = %zu, n = %zu\n", m, n);
    printf("Longueur LCS   : %d\n", len);
    print_truncated("LCS            : ", lcs, (size_t)len, 80);
    printf("Memoire matrice: %.2f Mo\n", (double)((m + 1) * W * sizeof(int)) / 1048576.0);
    printf("Temps phase 1  : %.6f s\n", t1 - t0);
    printf("Temps phase 2  : %.6f s\n", t2 - t1);
    printf("RESULT impl=seq procs=1 m=%zu n=%zu len=%d t_fill=%.6f t_back=%.6f t_total=%.6f mem_mb=%.2f\n",
           m, n, len, t1 - t0, t2 - t1, t2 - t0,
           (double)((m + 1) * W * sizeof(int)) / 1048576.0);

    if (out_path) {
        FILE *fo = fopen(out_path, "w");
        if (fo) { fprintf(fo, "%s\n", lcs); fclose(fo); }
        else perror(out_path);
    }

    free(L); free(lcs); free(X); free(Y);
    return EXIT_SUCCESS;
}
