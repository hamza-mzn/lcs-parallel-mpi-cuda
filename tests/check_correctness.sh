#!/usr/bin/env bash
# check_correctness.sh — Tests de validation croisée seq / MPI / CUDA
# -------------------------------------------------------------------
# Génère des instances aléatoires (carrées, rectangulaires, alphabets variés,
# cas limites) et vérifie que :
#   - la LCS séquentielle est valide (verify.py : sous-séquence + optimalité) ;
#   - MPI (P = 1..5 processus, plusieurs tailles de blocs) produit EXACTEMENT
#     la même LCS que la version séquentielle ;
#   - CUDA (si disponible) produit exactement la même LCS.
# Usage : bash tests/check_correctness.sh   (depuis la racine du projet, après make)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/bin"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
# OpenMPI refuse de s'executer en root sans autorisation explicite (cas frequent sous WSL)
if [ "$(id -u)" = 0 ]; then export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 PRTE_ALLOW_RUN_AS_ROOT=1 PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1; fi
MPIRUN="${MPIRUN:-mpirun}"
MPIRUN_FLAGS="${MPIRUN_FLAGS:---oversubscribe}"
CUDA_BIN="${CUDA_BIN:-$BIN/lcs_cuda}"
HAVE_CUDA=0
if [ -x "$CUDA_BIN" ] && { [ "${FORCE_CUDA:-0}" = 1 ] || nvidia-smi >/dev/null 2>&1; }; then HAVE_CUDA=1; fi

pass=0; fail=0
check() {   # $1 = description, $2 = fichier de référence, $3 = fichier à comparer
    if cmp -s "$2" "$3"; then pass=$((pass+1)); else fail=$((fail+1)); echo "  KO : $1"; fi
}

cases=(
  "1 1 dna" "1 50 dna" "50 1 dna" "7 11 dna" "100 100 dna" "257 131 binary"
  "131 257 protein" "500 500 dna" "999 1001 text" "1500 700 binary" "3 3 binary"
)
k=0
for c in "${cases[@]}"; do
  set -- $c; m=$1; n=$2; alpha=$3; k=$((k+1))
  python3 "$ROOT/tests/gen_tests.py" --m "$m" --n "$n" --alphabet "$alpha" --seed $((100+k)) --outdir "$TMP" >/dev/null
  in="$TMP/test_${m}x${n}.txt"
  "$BIN/lcs_seq" "$in" -o "$TMP/ref.txt" >/dev/null
  if python3 "$ROOT/tests/verify.py" "$in" "$TMP/ref.txt" >/dev/null; then pass=$((pass+1)); else fail=$((fail+1)); echo "  KO : seq $c"; fi
  for p in 1 2 3 4 5; do
    for b in 0 1 7; do
      bopt=""; [ "$b" -gt 0 ] && bopt="-b $b"
      rm -f "$TMP/mpi.txt"
      if ! $MPIRUN $MPIRUN_FLAGS -np $p "$BIN/lcs_mpi" "$in" $bopt -o "$TMP/mpi.txt" >"$TMP/mpi.log" 2>&1; then
        echo "  ERREUR mpirun (np=$p) :"; head -5 "$TMP/mpi.log" | sed 's/^/    /'
      fi
      check "mpi np=$p b=$b ($c)" "$TMP/ref.txt" "$TMP/mpi.txt"
    done
  done
  if [ $HAVE_CUDA = 1 ]; then
    for opt in "-k naive -t 32" "-k naive -t 256" "-k tiled"; do
      "$CUDA_BIN" "$in" $opt -o "$TMP/cuda.txt" >/dev/null
      check "cuda $opt ($c)" "$TMP/ref.txt" "$TMP/cuda.txt"
    done
  fi
  echo "cas $k/${#cases[@]} (m=$m n=$n $alpha) termine"
done
echo "----------------------------------------"
echo "Tests reussis : $pass   Echecs : $fail   (CUDA teste : $HAVE_CUDA)"
[ $fail -eq 0 ]
