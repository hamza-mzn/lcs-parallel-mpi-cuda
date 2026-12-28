#!/usr/bin/env python3
"""
gen_tests.py — Générateur de jeux de tests pour le projet LCS
--------------------------------------------------------------
Chaque fichier contient deux lignes : la séquence X (longueur m) puis la
séquence Y (longueur n), tirées aléatoirement et uniformément dans un alphabet.

Exemples :
    python3 gen_tests.py                      # jeux standards : 100, 1000, 5000, 10000 (ADN)
    python3 gen_tests.py --sizes 2000 20000   # tailles personnalisées (m = n)
    python3 gen_tests.py --m 3000 --n 1500    # une instance rectangulaire
    python3 gen_tests.py --alphabet protein   # alphabet de 20 acides aminés
    python3 gen_tests.py --m 5000 --identical # Y = X

La graine est fixe par défaut (reproductibilité des mesures).
"""
import argparse
import os
import random

ALPHABETS = {
    "dna": "ACGT",                           # s = 4
    "protein": "ACDEFGHIKLMNPQRSTVWY",       # s = 20
    "binary": "01",                          # s = 2
    "text": "abcdefghijklmnopqrstuvwxyz",    # s = 26
}

STANDARD = [("small", 100), ("medium", 1000), ("large", 5000), ("xlarge", 10000)]


def random_seq(rng, length, alphabet):
    return "".join(rng.choice(alphabet) for _ in range(length))


def write_case(path, x, y):
    with open(path, "w") as f:
        f.write(x + "\n" + y + "\n")
    print(f"  {path:40s} m={len(x):6d} n={len(y):6d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="*", help="tailles m = n à générer")
    ap.add_argument("--m", type=int, help="longueur de X (instance unique)")
    ap.add_argument("--n", type=int, help="longueur de Y (instance unique)")
    ap.add_argument("--alphabet", default="dna", choices=ALPHABETS.keys())
    ap.add_argument("--identical", action="store_true", help="Y = X (cas le plus favorable, LCS = m)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    alphabet = ALPHABETS[args.alphabet]
    rng = random.Random(args.seed)
    print(f"Alphabet '{args.alphabet}' (s = {len(alphabet)}), graine = {args.seed}")

    if args.m is not None:
        n = args.n if args.n is not None else args.m
        x = random_seq(rng, args.m, alphabet)
        y = x if args.identical else random_seq(rng, n, alphabet)
        write_case(os.path.join(args.outdir, f"test_{args.m}x{len(y)}.txt"), x, y)
        return

    cases = [(f"s{v}", v) for v in args.sizes] if args.sizes else STANDARD
    for name, size in cases:
        x = random_seq(rng, size, alphabet)
        y = random_seq(rng, size, alphabet)
        write_case(os.path.join(args.outdir, f"test_{size}.txt"), x, y)


if __name__ == "__main__":
    main()
