#!/usr/bin/env python3
"""
verify.py — Vérifie qu'une LCS produite est correcte.

    python3 verify.py <fichier_entree> <fichier_lcs> [<longueur_attendue>]

Contrôles :
  1. la chaîne est une sous-séquence de X ET de Y ;
  2. sa longueur est égale à la longueur attendue (si fournie), sinon à la
     longueur optimale recalculée ici (programmation dynamique en O(n) mémoire,
     uniquement pour les petites instances, m*n <= 4e6).
Code de retour 0 si tout est correct, 1 sinon.
"""
import sys


def is_subsequence(s, t):
    it = iter(t)
    return all(c in it for c in s)


def lcs_length(x, y):
    prev = [0] * (len(y) + 1)
    for xi in x:
        cur = [0] * (len(y) + 1)
        for j, yj in enumerate(y, 1):
            cur[j] = prev[j - 1] + 1 if xi == yj else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    with open(sys.argv[1]) as f:
        lines = [l.strip() for l in f if l.strip()]
    x, y = lines[0], lines[1]
    with open(sys.argv[2]) as f:
        s = f.read().strip()

    ok = True
    if not is_subsequence(s, x):
        print("ECHEC : la LCS n'est pas une sous-sequence de X"); ok = False
    if not is_subsequence(s, y):
        print("ECHEC : la LCS n'est pas une sous-sequence de Y"); ok = False

    if len(sys.argv) > 3:
        expected = int(sys.argv[3])
    elif len(x) * len(y) <= 4_000_000:
        expected = lcs_length(x, y)
    else:
        expected = None
    if expected is not None and len(s) != expected:
        print(f"ECHEC : longueur {len(s)} != {expected}"); ok = False

    print(("OK" if ok else "KO") + f" : |LCS| = {len(s)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
