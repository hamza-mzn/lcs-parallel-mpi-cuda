#!/usr/bin/env bash
# bench.sh — Benchmark complet : séquentiel, MPI, CUDA
# ----------------------------------------------------
# 1. compile (make) ;  2. génère les jeux de tests ;  3. exécute chaque
# implémentation REPS fois par taille ;  4. vérifie que toutes les versions
# donnent la même LCS ;  5. agrège (médianes, speedup, efficacité) et produit
# les tableaux/données du rapport (scripts/aggregate.py).
#
# Variables d'environnement (valeurs par défaut entre parenthèses) :
#   SIZES        tailles m = n                     ("100 1000 5000 10000")
#   NP_LIST      nombres de processus MPI          ("1 2 4", + 8 si >= 8 coeurs)
#   REPS         répétitions par mesure            (5)
#   BLOCK_SWEEP  hauteurs de bloc testées (MPI, plus grande taille, P max)
#                                                  ("8 32 128 512 2048")
#   MPIRUN_FLAGS options supplémentaires de mpirun ("" ; ajouter --oversubscribe
#                si P dépasse le nombre de coeurs)
#   SKIP_CUDA=1  ignore la version CUDA
# Exemple : REPS=3 NP_LIST="1 2 4 8 16" bash scripts/bench.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SIZES="${SIZES:-100 1000 5000 10000}"
NCORES="$(nproc 2>/dev/null || echo 4)"
if [ -z "${NP_LIST:-}" ]; then
  NP_LIST="1 2 4"; [ "$NCORES" -ge 8 ] && NP_LIST="1 2 4 8"
fi
REPS="${REPS:-5}"
BLOCK_SWEEP="${BLOCK_SWEEP:-8 32 128 512 2048}"
# OpenMPI refuse de s'executer en root sans autorisation explicite (cas frequent sous WSL)
if [ "$(id -u)" = 0 ]; then export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 PRTE_ALLOW_RUN_AS_ROOT=1 PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1; fi
MPIRUN="${MPIRUN:-mpirun}"
MPIRUN_FLAGS="${MPIRUN_FLAGS:-}"
mkdir -p results

echo "== Compilation"
make -s all
HAVE_CUDA=0
if [ "${SKIP_CUDA:-0}" != 1 ] && [ -x bin/lcs_cuda ] && nvidia-smi >/dev/null 2>&1; then HAVE_CUDA=1; fi
echo "   CUDA disponible : $HAVE_CUDA"

echo "== Jeux de tests"
python3 tests/gen_tests.py --sizes $SIZES >/dev/null

# ---- Description de la machine (reprise dans le rapport) ----
{
  echo "cpu=$( (lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -1) || echo inconnu)"
  echo "cores=$NCORES"
  echo "mem_gb=$(awk '/MemTotal/{printf "%.0f", $2/1048576}' /proc/meminfo 2>/dev/null || echo ?)"
  echo "os=$(uname -sr)"
  echo "cc=$(gcc --version | head -1)"
  echo "mpi=$($MPIRUN --version 2>&1 | grep -m1 -iE 'open mpi|mpich|intel')"
  if [ $HAVE_CUDA = 1 ]; then
    echo "gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
    echo "nvcc=$(nvcc --version | tail -2 | head -1)"
  fi
  echo "np_list=$NP_LIST"
  echo "reps=$REPS"
  echo "date=$(date +%Y-%m-%d)"
} > results/env.txt

RAW=results/raw.csv
echo "impl,procs,m,n,len,t_fill,t_back,t_total,mem_mb,block,t_h2d,t_d2h,rep" > "$RAW"

# Extrait la ligne RESULT et l'ajoute au CSV
record() {  # $1 = sortie du programme, $2 = numéro de répétition
  echo "$1" | awk -v rep="$2" '/^RESULT/{
      for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
      b = ("block" in v) ? v["block"] : 0
      h = ("t_h2d" in v) ? v["t_h2d"] : 0; d = ("t_d2h" in v) ? v["t_d2h"] : 0
      printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n", v["impl"], v["procs"], v["m"], v["n"],
             v["len"], v["t_fill"], v["t_back"], v["t_total"], v["mem_mb"], b, h, d, rep }' >> "$RAW"
}

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
for s in $SIZES; do
  in="tests/data/test_$s.txt"
  echo "== Taille $s"
  for r in $(seq 1 "$REPS"); do
    out=$(bin/lcs_seq "$in" -o "$TMP/seq.txt"); record "$out" "$r"
    for p in $NP_LIST; do
      out=$($MPIRUN $MPIRUN_FLAGS -np "$p" bin/lcs_mpi "$in" -o "$TMP/mpi$p.txt"); record "$out" "$r"
      cmp -s "$TMP/seq.txt" "$TMP/mpi$p.txt" || { echo "ERREUR : LCS MPI (P=$p) differente"; exit 1; }
    done
    if [ $HAVE_CUDA = 1 ]; then
      for kern in tiled naive; do       # v2 (tuiles + backtracking GPU) et v1 (une diagonale/kernel)
        out=$(bin/lcs_cuda "$in" -k "$kern" -o "$TMP/cuda.txt"); record "$out" "$r"
        cmp -s "$TMP/seq.txt" "$TMP/cuda.txt" || { echo "ERREUR : LCS CUDA ($kern) differente"; exit 1; }
      done
    fi
  done
  python3 tests/verify.py "$in" "$TMP/seq.txt" "$(awk -F, -v s="$s" '$1=="seq"&&$3==s{print $5; exit}' "$RAW")"
done

# ---- Influence de la hauteur de bloc B (MPI) ----
BIG="$(echo $SIZES | tr ' ' '\n' | sort -n | tail -1)"
PMAX="$(echo $NP_LIST | tr ' ' '\n' | sort -n | tail -1)"
RAWB=results/raw_block.csv
echo "impl,procs,m,n,len,t_fill,t_back,t_total,mem_mb,block,rep" > "$RAWB"
echo "== Balayage de la hauteur de bloc (m = $BIG, P = $PMAX)"
for b in $BLOCK_SWEEP; do
  for r in $(seq 1 "$REPS"); do
    out=$($MPIRUN $MPIRUN_FLAGS -np "$PMAX" bin/lcs_mpi "tests/data/test_$BIG.txt" -b "$b")
    echo "$out" | awk -v rep="$r" '/^RESULT/{
      for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
      printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n", v["impl"], v["procs"], v["m"], v["n"],
             v["len"], v["t_fill"], v["t_back"], v["t_total"], v["mem_mb"], v["block"], rep }' >> "$RAWB"
  done
done

# ---- Effet de cache : coût par cellule en fonction de la largeur n (m*n = 1e8) ----
# Explique les speedups super-linéaires : une bande MPI plus étroite = lignes
# plus courtes = meilleur taux de réussite en cache L1/L2.
RAWS=results/raw_shape.csv
echo "n,m,t_fill,rep" > "$RAWS"
echo "== Effet de cache (sequentiel, m*n = 1e8)"
for n in ${SHAPE_N:-1250 2500 5000 10000 20000}; do
  m=$((100000000 / n))
  python3 tests/gen_tests.py --m "$m" --n "$n" --outdir "$TMP" >/dev/null
  for r in $(seq 1 "$REPS"); do
    t=$(bin/lcs_seq "$TMP/test_${m}x${n}.txt" | sed -n 's/.*t_fill=\([0-9.]*\).*/\1/p')
    echo "$n,$m,$t,$r" >> "$RAWS"
  done
done

# ---- Influence du contenu des données (m = n = 5000, séquentiel et MPI P max) ----
# La complexité Θ(mn) ne dépend pas des données, mais le taux de correspondances
# (1/s pour un alphabet de taille s) change la prédiction de branchement.
RAWD=results/raw_data.csv
echo "kind,impl,procs,t_fill,rep" > "$RAWD"
echo "== Influence des donnees (m = n = 5000)"
for kind in binary dna protein text identical; do
  if [ "$kind" = identical ]; then
    python3 tests/gen_tests.py --m 5000 --identical --outdir "$TMP" >/dev/null
  else
    python3 tests/gen_tests.py --m 5000 --alphabet "$kind" --outdir "$TMP" >/dev/null
  fi
  for r in $(seq 1 "$REPS"); do
    t=$(bin/lcs_seq "$TMP/test_5000x5000.txt" | sed -n 's/.*t_fill=\([0-9.]*\).*/\1/p')
    echo "$kind,seq,1,$t,$r" >> "$RAWD"
    t=$($MPIRUN $MPIRUN_FLAGS -np "$PMAX" bin/lcs_mpi "$TMP/test_5000x5000.txt" | sed -n 's/.*t_fill=\([0-9.]*\).*/\1/p')
    echo "$kind,mpi,$PMAX,$t,$r" >> "$RAWD"
  done
done

echo "== Agregation"
python3 scripts/aggregate.py
echo "Termine. Resultats : results/summary.md ; donnees du rapport : report/data/"
