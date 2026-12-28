# Projet 1 — Longest Common Subsequence (MPI & CUDA)

Hamza Mezzene — Génie Informatique & Cybersécurité, ESIN / UIR — Programmation parallèle 2026-2027

## Contenu

| Chemin | Rôle |
|---|---|
| `src/lcs_seq.c` | Version séquentielle de référence (phases 1 et 2) |
| `src/lcs_mpi.c` | Version MPI : front d'onde par tuiles + backtracking distribué |
| `src/lcs_cuda.cu` | Version CUDA : v1 = un kernel par anti-diagonale (stockage diagonal coalescé) ; v2 = tuiles en mémoire partagée + backtracking sur GPU (défaut) |
| `tests/gen_tests.py` | Générateur de séquences aléatoires (tailles 100, 1000, 5000, 10000 ; alphabets ADN, protéine, binaire, texte) |
| `tests/verify.py` | Vérifie qu'une LCS est une sous-séquence de X et Y et de longueur optimale |
| `tests/check_correctness.sh` | Validation croisée seq / MPI (P = 1..5) / CUDA sur 11 instances |
| `tests/data/` | Jeux de tests générés (graine fixe 2026) |
| `scripts/bench.sh` | Benchmark complet (temps, speedup, efficacité, expériences complémentaires) |
| `scripts/aggregate.py` | Médianes, speedup, efficacité ; génère tableaux et courbes du rapport |
| `results/` | Mesures brutes (`raw*.csv`), synthèse (`summary.md`, `summary.csv`), machine (`env.txt`) |
| `report/report.pdf` | Rapport (en anglais) |

## Compilation

```bash
# Séquentiel
gcc -O2 src/lcs_seq.c -o lcs_seq
# MPI
mpicc -O2 src/lcs_mpi.c -o lcs_mpi
# CUDA  (RTX 4060 : architecture sm_89)
nvcc -O2 -arch=sm_89 src/lcs_cuda.cu -o lcs_cuda
```

Ou simplement : `make` (compile aussi CUDA si `nvcc` est présent). Les binaires sont alors dans `bin/`.

## Exécution

Sans argument, chaque programme traite l'exemple du sujet (X = GAATTCAGTTA, Y = GGATCGA → LCS = GATCGA, longueur 6).

```bash
./lcs_seq                                   # exemple du sujet
./lcs_seq tests/data/test_1000.txt          # fichier : 2 lignes (X puis Y)
mpirun -np 4 ./lcs_mpi
mpirun -np 4 ./lcs_mpi tests/data/test_10000.txt -b 128 -o lcs.txt
./lcs_cuda
./lcs_cuda tests/data/test_10000.txt -t 256 -o lcs.txt
```

Options communes : `-o fichier` écrit la LCS complète ; `-` lit l'entrée standard.
MPI : `-b B` fixe la hauteur des blocs de lignes (défaut ⌈m / 16P⌉).
CUDA : `-k tiled` (v2, défaut) ou `-k naive` (v1) ; `-t T` threads par bloc pour v1 (défaut 256) ;
taille des tuiles de v2 modifiable à la compilation (`-DTILE=32`, défaut 64).

Si `mpirun` refuse plus de processus que de cœurs : `mpirun --oversubscribe -np 4 ...`.

## Tests et benchmark

```bash
python3 tests/gen_tests.py              # génère tests/data/test_{100,1000,5000,10000}.txt
make test                               # validation croisée (176 tests sans GPU, 209 avec CUDA)
make bench                              # mesures + régénération de report/data/
```

Variables utiles pour `bench.sh` : `REPS=5`, `NP_LIST="1 2 4 8"`, `SIZES="100 1000 5000 10000"`,
`MPIRUN_FLAGS="--oversubscribe"`.

## Mesures livrées

Les fichiers `results/` et le rapport correspondent à une exécution sur un ASUS ROG
(Intel i9-13980HX, 24 cœurs / 32 threads, RTX 4060 Laptop GPU 8 Go), sous Ubuntu WSL2,
avec `NP_LIST="1 2 4 8 16" REPS=5 bash scripts/bench.sh`.
Pour m = n = 10 000 : séquentiel 149,5 ms ; MPI P = 16 : 25,6 ms (S = 5,84) ;
CUDA v1 : 185,5 ms (S = 0,81) ; CUDA v2 : 9,8 ms (S = 15,21).

Pour refaire les mesures sur une autre machine : `make clean && make NVFLAGS="-O2 -arch=sm_89"`,
`make test`, `bash scripts/bench.sh`. Les tableaux et courbes sont régénérés
automatiquement ; les commentaires des sections 8 à 10 du rapport décrivent ces mesures-ci et
doivent être relus si les résultats changent.

Remarque WSL2 : le GPU n'est visible que si la « Plateforme d'ordinateur virtuel » est activée
et que l'hyperviseur Windows est lancé (`bcdedit /set hypervisorlaunchtype auto`, puis redémarrage).
Une machine virtuelle VMware ou VirtualBox ne donne pas accès au GPU.

## Choix techniques (résumé)

- **MPI** : colonnes réparties en bandes, lignes en blocs de B ; la tuile (b, p) est calculée à
  l'étape b + p (front d'onde de tuiles), avec une seule communication point à point par tuile.
  Le backtracking est distribué (relais de droite à gauche + `MPI_Gatherv`) : la matrice n'est jamais
  rassemblée.
- **CUDA v1** : un thread par cellule, un lancement de kernel par anti-diagonale (ordre des lancements =
  synchronisation). Stockage « diagonal-major » pour des accès coalescés. Backtracking sur l'hôte après
  copie de la matrice. Limité par les m+n-1 lancements et par la copie de 4mn octets.
- **CUDA v2** : front d'onde par tuiles de 64x64 (un bloc = une tuile, front d'onde interne en mémoire
  partagée avec `__syncthreads`), soit ~2m/64 lancements seulement ; backtracking exécuté sur le GPU,
  la matrice ne quitte jamais la carte.
- Les temps excluent lecture des fichiers et allocation ; la mémoire est initialisée avant la mesure
  (les défauts de page ne sont pas comptés).

---
**Hamza Mezzene** · [Portfolio](https://hamza-mzn.github.io/) · [LinkedIn](https://www.linkedin.com/in/hamza-mezzene/) · [GitHub](https://github.com/hamza-mzn)
