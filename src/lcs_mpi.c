/*
 * lcs_mpi.c — Longest Common Subsequence : version parallèle MPI
 * ----------------------------------------------------------------
 * Auteur  : Hamza Mezzene — UIR, Programmation parallèle, Projet 1
 *
 * STRATÉGIE : front d'onde (wavefront) par blocs, sur les diagonales de tuiles
 * ---------------------------------------------------------------------------
 *  - Les n colonnes de L (caractères de Y) sont réparties en P bandes
 *    verticales contiguës : le processus p possède les colonnes
 *    [c0_p, c0_p + w_p - 1].
 *  - Les m lignes sont découpées en blocs de B lignes. La tuile (b, p) =
 *    (bloc de lignes b) x (bande de colonnes p).
 *  - Dépendances : la tuile (b, p) a besoin
 *        * de la tuile (b-1, p)  -> déjà calculée localement par p ;
 *        * de la dernière colonne de la tuile (b, p-1) -> reçue de p-1.
 *    Toutes les tuiles d'une même anti-diagonale b + p = k sont donc
 *    indépendantes : à l'étape k, le processus p calcule le bloc b = k - p.
 *    C'est le calcul "par diagonales", appliqué à des tuiles pour que le
 *    coût de communication (1 message par tuile) reste faible devant le
 *    calcul (B x w_p cellules par tuile).
 *  - Synchronisation : purement point à point (MPI_Recv bloquant de la
 *    frontière gauche) — pas de barrière globale par diagonale.
 *  - Chaque processus stocke sa bande de (m+1) x (w_p+1) entiers : la
 *    colonne locale 0 est une colonne "halo" = dernière colonne du voisin
 *    gauche (colonne globale c0_p - 1), indispensable au calcul ET au
 *    backtracking.
 *
 *  BACKTRACKING DISTRIBUÉ (phase 2)
 *  - Le chemin part de (m, n), situé chez le dernier processus, et se
 *    déplace uniquement vers le haut / la gauche. Il traverse donc les
 *    bandes de droite à gauche, une seule fois chacune.
 *  - Quand le chemin sort de la bande de p (j < c0_p), p envoie la ligne
 *    courante i à p-1, qui reprend le parcours. Chaque processus collecte
 *    ses caractères ; MPI_Gatherv les rassemble sur le rang 0.
 *  - Aucun processus ne stocke la matrice complète : la mémoire est
 *    réellement distribuée (≈ 4(m+1)(n/P+1) octets par processus).
 *
 * Compilation : mpicc -O2 lcs_mpi.c -o lcs_mpi
 * Exécution   : mpirun -np 4 ./lcs_mpi [fichier_entree | -] [-b B] [-o fichier_lcs]
 *   - sans fichier : exemple du sujet (X = GAATTCAGTTA, Y = GGATCGA, LCS = 6)
 *   - -b B         : hauteur des blocs de lignes (défaut : ceil(m / (16 P)))
 *   - -o fichier   : écrit la LCS complète (vérification)
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAG_BORDER 100   /* frontière entre tuiles (phase 1) */
#define TAG_BACK   200   /* passage de relais du backtracking (phase 2) */

/* ------------------------------------------------------------------ */
/* Utilitaires d'entrée (exécutés uniquement par le rang 0)             */
/* ------------------------------------------------------------------ */
static char *read_stream(FILE *f)
{
    size_t cap = 1 << 16, len = 0, r;
    char *buf = malloc(cap);
    if (!buf) return NULL;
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

static int load_input(const char *path, char **X, char **Y)
{
    FILE *f = (strcmp(path, "-") == 0) ? stdin : fopen(path, "r");
    if (!f) { perror(path); return -1; }
    char *all = read_stream(f);
    if (f != stdin) fclose(f);
    if (!all) return -1;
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

/* Arrêt propre de tous les processus en cas d'erreur fatale. */
static void fatal(const char *msg)
{
    fprintf(stderr, "Erreur fatale : %s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
}

/* ------------------------------------------------------------------ */
/* Programme principal                                                 */
/* ------------------------------------------------------------------ */
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   /* identifiant du processus */
    MPI_Comm_size(MPI_COMM_WORLD, &size);   /* nombre total P de processus */

    /* ---------- Arguments ---------- */
    const char *in_path = NULL, *out_path = NULL;
    long B_user = 0;
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "-o") == 0 && a + 1 < argc) out_path = argv[++a];
        else if (strcmp(argv[a], "-b") == 0 && a + 1 < argc) B_user = atol(argv[++a]);
        else in_path = argv[a];
    }

    /* ---------- Lecture par le rang 0 puis diffusion ---------- */
    char *X = NULL, *Y = NULL;
    long dims[2] = {0, 0};                  /* dims[0] = m, dims[1] = n */
    int ok = 1;
    if (rank == 0) {
        if (in_path) ok = (load_input(in_path, &X, &Y) == 0);
        else { X = strdup("GAATTCAGTTA"); Y = strdup("GGATCGA"); }
        if (ok) { dims[0] = (long)strlen(X); dims[1] = (long)strlen(Y); }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok) { MPI_Finalize(); return EXIT_FAILURE; }
    MPI_Bcast(dims, 2, MPI_LONG, 0, MPI_COMM_WORLD);
    const long m = dims[0], n = dims[1];

    if (rank != 0) {
        X = malloc((size_t)m + 1);
        Y = malloc((size_t)n + 1);
        if (!X || !Y) fatal("allocation des sequences");
    }
    /* Chaque processus a besoin de X en entier (toutes les lignes) et de Y
     * (on diffuse Y entier pour simplifier ; seule la bande locale est lue). */
    MPI_Bcast(X, (int)m + 1, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Bcast(Y, (int)n + 1, MPI_CHAR, 0, MPI_COMM_WORLD);

    /* ---------- Répartition des colonnes : bandes équilibrées ---------- */
    const long base = n / size, rem = n % size;
    const long w  = base + (rank < rem ? 1 : 0);                 /* nb colonnes locales */
    const long c0 = 1 + rank * base + (rank < rem ? rank : rem); /* 1re colonne globale */
    const long LW = w + 1;              /* largeur locale : halo + w colonnes */

    /* Hauteur des blocs de lignes : ~16 blocs par processus par défaut,
     * pour que le remplissage/vidage du pipeline reste négligeable. */
    long B = (B_user > 0) ? B_user : (m + 16L * size - 1) / (16L * size);
    if (B < 1) B = 1;

    /* Bande locale : (m+1) x (w+1). memset (hors chronométrage) => ligne 0 et
     * halo initialisés à 0, et pages physiques allouées avant la mesure. */
    int *L   = malloc((size_t)(m + 1) * (size_t)LW * sizeof(int));
    int *buf = malloc((size_t)B * sizeof(int));   /* tampon de frontière */
    if (!L || !buf) fatal("allocation de la bande locale");
    memset(L, 0, (size_t)(m + 1) * (size_t)LW * sizeof(int));

    /* =================================================================
     * PHASE 1 : remplissage par front d'onde de tuiles
     * ================================================================= */
    MPI_Barrier(MPI_COMM_WORLD);                   /* départ synchronisé */
    double t0 = MPI_Wtime();

    for (long r0 = 1; r0 <= m; r0 += B) {
        const long r1 = (r0 + B - 1 <= m) ? r0 + B - 1 : m;
        const int  h  = (int)(r1 - r0 + 1);

        /* (1) Réception de la frontière gauche : colonne c0-1, lignes r0..r1.
         *     Le processus 0 n'a pas de voisin : sa colonne halo est la
         *     colonne 0 de L, identiquement nulle. */
        if (rank > 0) {
            MPI_Recv(buf, h, MPI_INT, rank - 1, TAG_BORDER, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            for (int t = 0; t < h; t++) L[(size_t)(r0 + t) * LW] = buf[t];
        }

        /* (2) Calcul de la tuile : récurrence LCS classique, parcours
         *     ligne par ligne (accès mémoire contigus). */
        for (long i = r0; i <= r1; i++) {
            const char xi = X[i - 1];
            int *row  = L + (size_t)i * LW;
            int *prev = L + (size_t)(i - 1) * LW;
            for (long k = 1; k <= w; k++) {       /* k : colonne locale */
                const long j = c0 + k - 1;        /* j : colonne globale */
                if (xi == Y[j - 1])
                    row[k] = prev[k - 1] + 1;
                else
                    row[k] = (prev[k] >= row[k - 1]) ? prev[k] : row[k - 1];
            }
        }

        /* (3) Envoi de la frontière droite (colonne locale w) au voisin
         *     droit, qui peut alors calculer SA tuile du même bloc. */
        if (rank < size - 1) {
            for (int t = 0; t < h; t++) buf[t] = L[(size_t)(r0 + t) * LW + w];
            MPI_Send(buf, h, MPI_INT, rank + 1, TAG_BORDER, MPI_COMM_WORLD);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    /* =================================================================
     * PHASE 2 : backtracking distribué (de droite à gauche)
     * ================================================================= */
    long i;                                 /* ligne courante du chemin */
    if (rank == size - 1) i = m;            /* départ en (m, n) */
    else MPI_Recv(&i, 1, MPI_LONG, rank + 1, TAG_BACK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    long j = c0 + w - 1;                    /* on entre par la dernière colonne locale */
    long cap = (w < m ? w : m) + 1;
    char *piece = malloc((size_t)cap);      /* caractères trouvés (ordre inverse) */
    if (!piece) fatal("allocation du backtracking");
    int cnt = 0;

    while (i > 0 && j >= c0 && j > 0) {
        const long k = j - c0 + 1;          /* colonne locale (0 = halo) */
        if (X[i - 1] == Y[j - 1]) {
            piece[cnt++] = X[i - 1];
            i--; j--;
        } else if (L[(size_t)(i - 1) * LW + k] >= L[(size_t)i * LW + k - 1]) {
            i--;
        } else {
            j--;
        }
    }
    /* Passage de relais : le chemin entre dans la bande du voisin gauche
     * (si i == 0, le voisin ne fera rien mais doit être débloqué). */
    if (rank > 0) MPI_Send(&i, 1, MPI_LONG, rank - 1, TAG_BACK, MPI_COMM_WORLD);

    /* Rassemblement des morceaux sur le rang 0. */
    int *counts = NULL, *displs = NULL;
    char *all = NULL;
    if (rank == 0) {
        counts = malloc((size_t)size * sizeof(int));
        displs = malloc((size_t)size * sizeof(int));
        if (!counts || !displs) fatal("allocation gather");
    }
    MPI_Gather(&cnt, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int total = 0;
    if (rank == 0) {
        for (int p = 0; p < size; p++) { displs[p] = total; total += counts[p]; }
        all = malloc((size_t)total + 1);
        if (!all) fatal("allocation LCS");
    }
    MPI_Gatherv(piece, cnt, MPI_CHAR, all, counts, displs, MPI_CHAR, 0, MPI_COMM_WORLD);

    /* Longueur L[m][n] : détenue par le dernier processus. */
    int len = (rank == size - 1) ? L[(size_t)m * LW + w] : 0;
    if (size > 1) {
        if (rank == size - 1) MPI_Send(&len, 1, MPI_INT, 0, 300, MPI_COMM_WORLD);
        if (rank == 0) MPI_Recv(&len, 1, MPI_INT, size - 1, 300, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    /* =================================================================
     * Résultats (rang 0)
     * ================================================================= */
    if (rank == 0) {
        /* Chaque morceau est en ordre inverse ; le rang p couvre des colonnes
         * antérieures au rang p+1 => LCS = rev(piece_0) rev(piece_1) ... */
        char *lcs = malloc((size_t)total + 1);
        if (!lcs) fatal("allocation LCS");
        int pos = 0;
        for (int p = 0; p < size; p++)
            for (int t = counts[p] - 1; t >= 0; t--) lcs[pos++] = all[displs[p] + t];
        lcs[total] = '\0';

        double mem_proc = (double)((size_t)(m + 1) * (size_t)(base + 2) * sizeof(int)) / 1048576.0;
        printf("Implementation : MPI (%d processus, blocs de %ld lignes)\n", size, B);
        printf("m = %ld, n = %ld\n", m, n);
        printf("Longueur LCS   : %d%s\n", len,
               (len == total) ? "" : "  [ATTENTION : incoherence backtracking]");
        if (total <= 80) printf("LCS            : %s\n", lcs);
        else printf("LCS            : %.80s... (%d caracteres)\n", lcs, total);
        printf("Memoire/proc.  : %.2f Mo (max)\n", mem_proc);
        printf("Temps phase 1  : %.6f s\n", t1 - t0);
        printf("Temps phase 2  : %.6f s\n", t2 - t1);
        printf("RESULT impl=mpi procs=%d m=%ld n=%ld len=%d t_fill=%.6f t_back=%.6f t_total=%.6f mem_mb=%.2f block=%ld\n",
               size, m, n, len, t1 - t0, t2 - t1, t2 - t0, mem_proc * size, B);

        if (out_path) {
            FILE *fo = fopen(out_path, "w");
            if (fo) { fprintf(fo, "%s\n", lcs); fclose(fo); }
            else perror(out_path);
        }
        free(lcs); free(all); free(counts); free(displs);
    }

    free(piece); free(L); free(buf); free(X); free(Y);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
