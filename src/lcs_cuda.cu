/*
 * lcs_cuda.cu — Longest Common Subsequence : version parallèle CUDA
 * -------------------------------------------------------------------
 * Auteur  : Hamza Mezzene — UIR, Programmation parallèle, Projet 1
 *
 * Deux versions sont fournies (option -k) :
 *
 * v1 « naive » (-k naive) : front d'onde CELLULE par cellule
 *  - Un kernel par anti-diagonale d = i + j, un thread par cellule. Les
 *    cellules d'une même diagonale sont indépendantes ; les lancements
 *    successifs dans le même stream sont sérialisés par le GPU, ce qui
 *    synchronise les diagonales entre elles.
 *  - Stockage « diagonal-major » (matrice biaisée) : D[off[d] + i - imin(d)]
 *    = L[i][j]. Les threads voisins lisent des adresses voisines sur les
 *    diagonales d-1 et d-2 : accès coalescés.
 *  - Backtracking sur le CPU après copie de toute la matrice (GPU -> CPU).
 *  - Limites mesurées : m + n - 1 lancements (~6 µs chacun sous WSL2) et
 *    copie de 4mn octets vers l'hôte.
 *
 * v2 « tiled » (-k tiled, défaut) : front d'onde par TUILES + backtracking GPU
 *  - La matrice (row-major, (m+1) x (n+1)) est découpée en tuiles TILE x TILE.
 *    Un kernel est lancé par anti-diagonale de TUILES : seulement
 *    ceil(m/TILE) + ceil(n/TILE) - 1 lancements (~313 pour m = n = 10^4).
 *  - Chaque bloc calcule une tuile en mémoire partagée, avec un front d'onde
 *    INTERNE : le thread r traite la ligne r ; à l'étape s il calcule la
 *    colonne s - r, puis __syncthreads(). Lecture des frontières (ligne du
 *    dessus, colonne de gauche) et écriture du résultat en global.
 *  - Phase 2 sur le GPU (kernel à un seul thread) : la matrice ne quitte
 *    jamais le GPU, seule la LCS (|LCS| octets) est copiée vers l'hôte.
 *
 * Compilation : nvcc -O2 lcs_cuda.cu -o lcs_cuda
 *               (RTX 40xx : nvcc -O2 -arch=sm_89 lcs_cuda.cu -o lcs_cuda)
 * Exécution   : ./lcs_cuda [fichier | -] [-k tiled|naive] [-t threads] [-o fichier_lcs]
 *   - sans fichier : exemple du sujet (X = GAATTCAGTTA, Y = GGATCGA, LCS = 6)
 *   - -t : threads par bloc de la version naive (défaut 256)
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

#ifndef TILE
#define TILE 64              /* côté d'une tuile = nombre de threads par bloc (v2) */
#endif
#define SSTRIDE (TILE + 2)   /* pas de la tuile en mémoire partagée : +2 évite
                                les conflits de banques (65r + s distincts mod 32) */

/* ------------------------------------------------------------------ */
/* Vérification systématique des appels CUDA                           */
/* ------------------------------------------------------------------ */
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "Erreur CUDA %s:%d : %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err__));                                 \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

static double wall_time(void)
{
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

/* ------------------------------------------------------------------ */
/* Entrées                                                              */
/* ------------------------------------------------------------------ */
static char *read_stream(FILE *f)
{
    size_t cap = 1 << 16, len = 0, r;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    while ((r = fread(buf + len, 1, cap - len - 1, f)) > 0) {
        len += r;
        if (len + 1 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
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
    char *s = (char *)malloc(len + 1);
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


/* ------------------------------------------------------------------ */
/* Géométrie des anti-diagonales (v1)                                   */
/* ------------------------------------------------------------------ */
static inline long imin_of(long d, long n) { return (d - n > 1) ? d - n : 1; }
static inline long imax_of(long d, long m) { return (d - 1 < m) ? d - 1 : m; }

struct DiagInfo {
    long long off;    /* position du 1er élément de la diagonale dans D */
    long      imin;   /* plus petit indice de ligne de la diagonale     */
    long      imax;   /* plus grand indice de ligne                    */
};

/* ================================================================== */
/* v1 : un thread par cellule de l'anti-diagonale d                     */
/*   cur = diagonale d, p1 = d-1 (haut, gauche), p2 = d-2 (diagonale)    */
/* ================================================================== */
__global__ void lcs_diagonal_kernel(int *__restrict__ D,
                                    const char *__restrict__ X,
                                    const char *__restrict__ Y,
                                    long d, DiagInfo cur, DiagInfo p1, DiagInfo p2)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long count = cur.imax - cur.imin + 1;
    if (t >= count) return;                 /* threads excédentaires */

    const long i = cur.imin + t;            /* ligne   de la cellule */
    const long j = d - i;                   /* colonne de la cellule */
    int value;
    if (X[i - 1] == Y[j - 1]) {
        int diag = 0;                       /* L[i-1][j-1] (diagonale d-2) */
        if (i > 1 && j > 1) diag = D[p2.off + (i - 1 - p2.imin)];
        value = diag + 1;
    } else {
        int up = 0, left = 0;               /* L[i-1][j], L[i][j-1] (diagonale d-1) */
        if (i > 1) up   = D[p1.off + (i - 1 - p1.imin)];
        if (j > 1) left = D[p1.off + (i     - p1.imin)];
        value = (up >= left) ? up : left;
    }
    D[cur.off + t] = value;                 /* écriture coalescée */
}

/* ================================================================== */
/* v2 : un bloc = une tuile TILE x TILE, front d'onde interne            */
/*   L : matrice row-major (m+1) x (n+1), ligne 0 et colonne 0 à zéro    */
/*   k : indice de l'anti-diagonale de tuiles (bi + bj = k)              */
/* ================================================================== */
__global__ void lcs_tile_kernel(int *__restrict__ L,
                                const char *__restrict__ X,
                                const char *__restrict__ Y,
                                long m, long n, long k, long bi_min)
{
    __shared__ int  S[(TILE + 1) * SSTRIDE];  /* tuile + ligne/colonne de bord */
    __shared__ char Ys[TILE];                 /* caractères de Y de la tuile    */

    const int  r  = threadIdx.x;              /* ligne locale traitée par ce thread */
    const long bi = bi_min + blockIdx.x;      /* tuile (bi, bj) */
    const long bj = k - bi;
    const long i0 = 1 + bi * TILE;            /* 1re ligne / colonne globale */
    const long j0 = 1 + bj * TILE;
    const int  h  = (int)((m - i0 + 1 < TILE) ? m - i0 + 1 : TILE);  /* tuiles de bord */
    const int  w  = (int)((n - j0 + 1 < TILE) ? n - j0 + 1 : TILE);
    const long W  = n + 1;                    /* largeur d'une ligne de L */

    /* (1) Chargement des frontières calculées par les tuiles précédentes :
     *     S[0][c]   = L[i0-1][j0-1+c]   (ligne du dessus + coin), c = 0..w
     *     S[r+1][0] = L[i0+r][j0-1]     (colonne de gauche)                */
    for (int c = r; c <= w; c += TILE) S[c] = L[(i0 - 1) * W + j0 - 1 + c];
    if (r < h) S[(r + 1) * SSTRIDE] = L[(i0 + r) * W + j0 - 1];
    if (r < w) Ys[r] = Y[j0 - 1 + r];
    const char xr = (r < h) ? X[i0 - 1 + r] : 0;
    __syncthreads();

    /* (2) Front d'onde interne : à l'étape s, le thread r calcule la cellule
     *     (r, s - r). Ses trois dépendances ont été produites à l'étape s-1
     *     (haut : thread r-1 ; gauche : lui-même) ou s-2 (diagonale).        */
    for (int s = 0; s < h + w - 1; s++) {
        const int c = s - r;
        if (r < h && c >= 0 && c < w) {
            int v;
            if (xr == Ys[c]) {
                v = S[r * SSTRIDE + c] + 1;
            } else {
                const int up   = S[r * SSTRIDE + c + 1];
                const int left = S[(r + 1) * SSTRIDE + c];
                v = (up >= left) ? up : left;
            }
            S[(r + 1) * SSTRIDE + c + 1] = v;
        }
        __syncthreads();                      /* fin de l'étape s pour tout le bloc */
    }

    /* (3) Écriture de la tuile en mémoire globale (lignes contiguës). */
    for (int idx = r; idx < h * w; idx += TILE) {
        const int rr = idx / w, cc = idx % w;
        L[(i0 + rr) * W + j0 + cc] = S[(rr + 1) * SSTRIDE + cc + 1];
    }
}

/* ================================================================== */
/* v2 : backtracking sur le GPU (un seul thread : chemin séquentiel)    */
/* ================================================================== */
__global__ void lcs_traceback_kernel(const int *__restrict__ L,
                                     const char *__restrict__ X,
                                     const char *__restrict__ Y,
                                     long m, long n, char *out, int len)
{
    const long W = n + 1;
    long i = m, j = n;
    int k = len;
    while (i > 0 && j > 0) {
        if (X[i - 1] == Y[j - 1]) {
            out[--k] = X[i - 1]; i--; j--;
        } else if (L[(i - 1) * W + j] >= L[i * W + j - 1]) {
            i--;
        } else {
            j--;
        }
    }
}

/* Accès hôte à L[i][j] dans le stockage diagonal de v1 (0 sur les bords). */
static inline int host_get(const int *D, const long long *off, long i, long j, long n)
{
    if (i == 0 || j == 0) return 0;
    const long d = i + j;
    return D[off[d] + (i - imin_of(d, n))];
}

/* ------------------------------------------------------------------ */
/* Programme principal                                                 */
/* ------------------------------------------------------------------ */
int main(int argc, char **argv)
{
    const char *in_path = NULL, *out_path = NULL;
    int threads = 256;
    int tiled = 1;                                   /* v2 par défaut */
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "-o") == 0 && a + 1 < argc) out_path = argv[++a];
        else if (strcmp(argv[a], "-t") == 0 && a + 1 < argc) threads = atoi(argv[++a]);
        else if (strcmp(argv[a], "-k") == 0 && a + 1 < argc) tiled = (strcmp(argv[++a], "naive") != 0);
        else in_path = argv[a];
    }
    if (threads < 32 || threads > 1024) threads = 256;

    char *X, *Y;
    if (in_path) {
        if (load_input(in_path, &X, &Y) != 0) return EXIT_FAILURE;
    } else {
        X = strdup("GAATTCAGTTA");
        Y = strdup("GGATCGA");
    }
    const long m = (long)strlen(X), n = (long)strlen(Y);

    /* Détection explicite du GPU : message clair si aucun GPU n'est visible
     * (machine virtuelle, pilote NVIDIA absent, WSL sans pilote Windows...). */
    int ndev = 0;
    cudaError_t derr = cudaGetDeviceCount(&ndev);
    if (derr != cudaSuccess || ndev == 0) {
        fprintf(stderr,
                "Aucun GPU CUDA utilisable (%s).\n"
                "Verifier : 1) la commande nvidia-smi affiche le GPU ;\n"
                "           2) le programme ne tourne pas dans une VM (VirtualBox/VMware n'exposent pas le GPU) ;\n"
                "           3) sous WSL2 : pilote NVIDIA installe cote Windows, aucun pilote NVIDIA installe dans Linux.\n",
                derr != cudaSuccess ? cudaGetErrorString(derr) : "0 peripherique");
        return 2;
    }
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaFree(0));            /* création du contexte hors chronométrage */

    int len = 0;
    char *lcs = NULL;
    double t_h2d = 0, t_fill = 0, t_d2h = 0, t_back = 0;
    long launches = 0;
    size_t gpu_bytes = 0;

    if (m == 0 || n == 0) {             /* une séquence vide : LCS vide */
        lcs = strdup("");
    } else if (!tiled) {
        /* ======================= v1 : naive ======================= */
        const size_t cells = (size_t)m * (size_t)n;
        long long *off = (long long *)calloc((size_t)(m + n + 2), sizeof(long long));
        if (!off) { fprintf(stderr, "Erreur : allocation\n"); return EXIT_FAILURE; }
        long long acc = 0;
        for (long d = 2; d <= m + n; d++) { off[d] = acc; acc += imax_of(d, m) - imin_of(d, n) + 1; }

        int *d_D; char *d_X, *d_Y;
        CUDA_CHECK(cudaMalloc((void **)&d_D, cells * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&d_X, (size_t)m));
        CUDA_CHECK(cudaMalloc((void **)&d_Y, (size_t)n));
        gpu_bytes = cells * sizeof(int) + (size_t)(m + n);
        int *h_D = (int *)malloc(cells * sizeof(int));
        if (!h_D) { fprintf(stderr, "Erreur : allocation hote\n"); return EXIT_FAILURE; }
        memset(h_D, 0, cells * sizeof(int));          /* pages physiques hors mesure */

        double a = wall_time();
        CUDA_CHECK(cudaMemcpy(d_X, X, (size_t)m, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Y, Y, (size_t)n, cudaMemcpyHostToDevice));
        t_h2d = wall_time() - a;

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0));
        for (long d = 2; d <= m + n; d++) {
            DiagInfo cur = { off[d], imin_of(d, n), imax_of(d, m) };
            DiagInfo p1 = (d - 1 >= 2) ? DiagInfo{ off[d - 1], imin_of(d - 1, n), imax_of(d - 1, m) }
                                       : DiagInfo{ 0, 1, 0 };
            DiagInfo p2 = (d - 2 >= 2) ? DiagInfo{ off[d - 2], imin_of(d - 2, n), imax_of(d - 2, m) }
                                       : DiagInfo{ 0, 1, 0 };
            const long count = cur.imax - cur.imin + 1;
            const unsigned blocks = (unsigned)((count + threads - 1) / threads);
            lcs_diagonal_kernel<<<blocks, threads>>>(d_D, d_X, d_Y, d, cur, p1, p2);
            launches++;
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        t_fill = ms / 1000.0;

        a = wall_time();                              /* copie de toute la matrice */
        CUDA_CHECK(cudaMemcpy(h_D, d_D, cells * sizeof(int), cudaMemcpyDeviceToHost));
        t_d2h = wall_time() - a;

        a = wall_time();                              /* backtracking CPU */
        len = h_D[off[m + n] + (m - imin_of(m + n, n))];
        lcs = (char *)malloc((size_t)len + 1);
        lcs[len] = '\0';
        long i = m, j = n;
        int k = len;
        while (i > 0 && j > 0) {
            if (X[i - 1] == Y[j - 1]) { lcs[--k] = X[i - 1]; i--; j--; }
            else if (host_get(h_D, off, i - 1, j, n) >= host_get(h_D, off, i, j - 1, n)) i--;
            else j--;
        }
        t_back = wall_time() - a;

        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaFree(d_D));
        CUDA_CHECK(cudaFree(d_X));
        CUDA_CHECK(cudaFree(d_Y));
        free(h_D); free(off);
    } else {
        /* ======================= v2 : tiled ======================= */
        const size_t Lsize = (size_t)(m + 1) * (size_t)(n + 1);
        int *d_L; char *d_X, *d_Y, *d_out;
        CUDA_CHECK(cudaMalloc((void **)&d_L, Lsize * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&d_X, (size_t)m));
        CUDA_CHECK(cudaMalloc((void **)&d_Y, (size_t)n));
        CUDA_CHECK(cudaMalloc((void **)&d_out, (size_t)(m < n ? m : n) + 1));
        CUDA_CHECK(cudaMemset(d_L, 0, Lsize * sizeof(int)));   /* ligne 0 et colonne 0 */
        CUDA_CHECK(cudaDeviceSynchronize());
        gpu_bytes = Lsize * sizeof(int) + (size_t)(m + n) + (size_t)(m < n ? m : n) + 1;

        double a = wall_time();
        CUDA_CHECK(cudaMemcpy(d_X, X, (size_t)m, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Y, Y, (size_t)n, cudaMemcpyHostToDevice));
        t_h2d = wall_time() - a;

        const long TM = (m + TILE - 1) / TILE, TN = (n + TILE - 1) / TILE;
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0));
        for (long k = 0; k <= TM + TN - 2; k++) {     /* anti-diagonales de tuiles */
            const long bi_min = (k - TN + 1 > 0) ? k - TN + 1 : 0;
            const long bi_max = (k < TM - 1) ? k : TM - 1;
            lcs_tile_kernel<<<(unsigned)(bi_max - bi_min + 1), TILE>>>(d_L, d_X, d_Y, m, n, k, bi_min);
            launches++;
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        t_fill = ms / 1000.0;

        /* Phase 2 sur le GPU : lecture de L[m][n], backtracking, copie de la LCS. */
        a = wall_time();
        CUDA_CHECK(cudaMemcpy(&len, d_L + (size_t)m * (size_t)(n + 1) + (size_t)n, sizeof(int),
                              cudaMemcpyDeviceToHost));
        lcs = (char *)malloc((size_t)len + 1);
        lcs[len] = '\0';
        lcs_traceback_kernel<<<1, 1>>>(d_L, d_X, d_Y, m, n, d_out, len);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(lcs, d_out, (size_t)len, cudaMemcpyDeviceToHost));
        t_back = wall_time() - a;

        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaFree(d_L));
        CUDA_CHECK(cudaFree(d_X));
        CUDA_CHECK(cudaFree(d_Y));
        CUDA_CHECK(cudaFree(d_out));
    }

    const double t_total = t_h2d + t_fill + t_d2h + t_back;
    const double mem_mb = (double)gpu_bytes / 1048576.0;
    const char *impl = tiled ? "cuda" : "cuda_naive";
    printf("Implementation : CUDA %s (%s, %d SM, %d threads/bloc)\n",
           tiled ? "v2 tuiles + backtracking GPU" : "v1 une diagonale par kernel",
           prop.name, prop.multiProcessorCount, tiled ? TILE : threads);
    printf("m = %ld, n = %ld\n", m, n);
    printf("Longueur LCS   : %d\n", len);
    if (len <= 80) printf("LCS            : %s\n", lcs);
    else printf("LCS            : %.80s... (%d caracteres)\n", lcs, len);
    printf("Memoire GPU    : %.2f Mo\n", mem_mb);
    printf("Temps H2D      : %.6f s\n", t_h2d);
    printf("Temps kernels  : %.6f s (%ld lancements)\n", t_fill, launches);
    printf("Temps D2H      : %.6f s\n", t_d2h);
    printf("Temps phase 2  : %.6f s\n", t_back);
    printf("RESULT impl=%s procs=1 m=%ld n=%ld len=%d t_fill=%.6f t_back=%.6f t_total=%.6f mem_mb=%.2f t_h2d=%.6f t_d2h=%.6f launches=%ld\n",
           impl, m, n, len, t_fill, t_back, t_total, mem_mb, t_h2d, t_d2h, launches);

    if (out_path) {
        FILE *fo = fopen(out_path, "w");
        if (fo) { fprintf(fo, "%s\n", lcs); fclose(fo); }
        else perror(out_path);
    }
    free(lcs); free(X); free(Y);
    return EXIT_SUCCESS;
}
