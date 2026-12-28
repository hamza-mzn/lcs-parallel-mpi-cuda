#!/usr/bin/env python3
"""
aggregate.py — Agrégation des mesures et génération des données du rapport
--------------------------------------------------------------------------
Entrées  : results/raw.csv, results/raw_block.csv, results/env.txt
Sorties  : results/summary.csv, results/summary.md
           report/data/*.tex  (macros, tableaux, courbes PGFPlots)

Pour chaque (implémentation, P, m) on retient la MÉDIANE des répétitions
(robuste aux perturbations ponctuelles du système).
    Speedup    S = T_seq / T_par        (sur le temps total phases 1 + 2)
    Efficacité E = S / P                (MPI uniquement)
"""
import csv
import os
import statistics as st
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "report", "data")
os.makedirs(DATA, exist_ok=True)

COLORS = {1: "c2", 2: "c3", 4: "c4", 8: "c5", 16: "c6", 32: "c7"}
MARKS = {1: "square*", 2: "triangle*", 4: "diamond*", 8: "pentagon*", 16: "star", 32: "x"}


def tex_escape(s):
    for a, b in [("\\", "/"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"),
                 ("$", "\\$"), ("{", "("), ("}", ")"), ("~", "-"), ("^", "")]:
        s = s.replace(a, b)
    return s


def load(path):
    groups = defaultdict(list)
    if not os.path.exists(path):
        return groups
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["impl"], int(r["procs"]), int(r["m"]), int(r.get("block") or 0))
            groups[key].append(r)
    return groups


def med(rows, field):
    return st.median(float(r.get(field) or 0) for r in rows)


def fmt_t(t):
    if t < 1e-3:
        return f"{t*1e6:.0f}\\,\\textmu s"
    if t < 1:
        return f"{t*1e3:.1f}\\,ms"
    return f"{t:.2f}\\,s"


def main():
    raw = load(os.path.join(RES, "raw.csv"))
    env = {}
    if os.path.exists(os.path.join(RES, "env.txt")):
        for line in open(os.path.join(RES, "env.txt")):
            if "=" in line:
                k, v = line.rstrip("\n").split("=", 1)
                env[k] = v

    # mpirun --version d'Open MPI 5 (PRRTE) ne se laisse pas toujours analyser
    if "mpi" not in env.get("mpi", "").lower():
        env["mpi"] = "Open MPI 5 (mpirun/PRRTE)"

    # ---------- médianes par (impl, P, m) ----------
    agg = {}
    for (impl, p, m, _b), rows in raw.items():
        agg[(impl, p, m)] = {k: med(rows, k) for k in
                             ("t_fill", "t_back", "t_total", "mem_mb", "t_h2d", "t_d2h", "len")}
        agg[(impl, p, m)]["reps"] = len(rows)
    sizes = sorted({m for (_, _, m) in agg})
    nps = sorted({p for (i, p, _) in agg if i == "mpi"})
    has_cuda = any(i == "cuda" for (i, _, _) in agg)
    # Versions GPU présentes : v1 (une diagonale par kernel) puis v2 (tuiles)
    GPU = [(i, lab) for i, lab in (("cuda_naive", "CUDA v1"), ("cuda", "CUDA v2"))
           if any(x == i for (x, _, _) in agg)]
    big = sizes[-1]

    def T(impl, p, m, f="t_total"):
        return agg.get((impl, p, m), {}).get(f)

    # ---------- summary.csv / summary.md ----------
    with open(os.path.join(RES, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["impl", "procs", "m", "len", "t_fill", "t_back", "t_total", "mem_mb",
                    "speedup_total", "speedup_fill", "efficiency"])
        for (impl, p, m), a in sorted(agg.items()):
            ts, tf = T("seq", 1, m), T("seq", 1, m, "t_fill")
            s_tot = ts / a["t_total"] if a["t_total"] > 0 else float("nan")
            s_fill = tf / a["t_fill"] if a["t_fill"] > 0 else float("nan")
            eff = s_tot / p if impl == "mpi" else ""
            w.writerow([impl, p, m, int(a["len"]), f"{a['t_fill']:.6f}", f"{a['t_back']:.6f}",
                        f"{a['t_total']:.6f}", f"{a['mem_mb']:.2f}", f"{s_tot:.3f}", f"{s_fill:.3f}",
                        f"{eff:.3f}" if eff != "" else ""])

    md = ["# Résultats (médianes)", "", f"Machine : {env.get('cpu','?')} ({env.get('cores','?')} coeurs)"
          + (f", GPU : {env['gpu']}" if "gpu" in env else ""), "",
          "| m | T_seq (s) | " + " | ".join(f"T_MPI P={p}" for p in nps) + "".join(f" | T_{lab}" for _, lab in GPU) + " |",
          "|---|---|" + "---|" * (len(nps) + len(GPU))]
    for m in sizes:
        row = f"| {m} | {T('seq',1,m):.5f} | " + " | ".join(f"{T('mpi',p,m):.5f}" for p in nps)
        row += "".join(f" | {T(i,1,m):.5f}" for i, _ in GPU) + " |"
        md.append(row)
    md += ["", "| m | " + " | ".join(f"S_MPI P={p} (E)" for p in nps) + "".join(f" | S_{lab}" for _, lab in GPU) + " |",
           "|---|" + "---|" * (len(nps) + len(GPU))]
    for m in sizes:
        ts = T("seq", 1, m)
        row = f"| {m} | " + " | ".join(f"{ts/T('mpi',p,m):.2f} ({ts/T('mpi',p,m)/p:.2f})" for p in nps)
        row += "".join(f" | {ts/T(i,1,m):.2f}" for i, _ in GPU) + " |"
        md.append(row)
    open(os.path.join(RES, "summary.md"), "w").write("\n".join(md) + "\n")

    # ---------- Tableau des temps (LaTeX) ----------
    gcols = GPU if GPU else [("cuda", "CUDA")]
    ncol = 2 + len(nps) + len(gcols)
    lines = [f"\\begin{{tabular}}{{r{'r' * (ncol - 1)}}}", "\\toprule",
             "$m=n$ & $T_{\\text{seq}}$ & " + " & ".join(f"$T_{{\\text{{MPI}}}}^{{P={p}}}$" for p in nps)
             + "".join(f" & $T_{{\\text{{{lab}}}}}$" for _, lab in gcols) + " \\\\", "\\midrule"]
    for m in sizes:
        cells = [f"{m:,}".replace(",", "\\,"), fmt_t(T("seq", 1, m))]
        cells += [fmt_t(T("mpi", p, m)) for p in nps]
        cells += [fmt_t(T(i, 1, m)) if T(i, 1, m) else "--" for i, _ in gcols]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(DATA, "table_times.tex"), "w").write("\n".join(lines) + "\n")

    # ---------- Tableau speedup / efficacité ----------
    lines = [f"\\begin{{tabular}}{{r{'rr' * len(nps)}{'r' * len(gcols)}}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{MPI, $P={p}$}}" for p in nps)
             + "".join(" & " + lab for _, lab in gcols) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2+2*k}-{3+2*k}}}" for k in range(len(nps))),
             "$m=n$ & " + " & ".join("$S$ & $E$" for _ in nps) + " & $S$" * len(gcols) + " \\\\", "\\midrule"]
    for m in sizes:
        ts = T("seq", 1, m)
        cells = [f"{m:,}".replace(",", "\\,")]
        for p in nps:
            s = ts / T("mpi", p, m)
            cells += [f"{s:.2f}", f"{s/p:.2f}"]
        cells += [f"{ts/T(i,1,m):.2f}" if T(i, 1, m) else "--" for i, _ in gcols]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(DATA, "table_speedup.tex"), "w").write("\n".join(lines) + "\n")

    # ---------- Tableau des phases pour la plus grande taille ----------
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
             "Version & Phase 1 & Phase 2 & Transfers & Total & Memory (MB) \\\\", "\\midrule"]
    def phase_row(label, impl, p):
        a = agg.get((impl, p, big))
        if not a:
            return f"{label} & -- & -- & -- & -- & -- \\\\"
        tr = a["t_h2d"] + a["t_d2h"]
        return (f"{label} & {fmt_t(a['t_fill'])} & {fmt_t(a['t_back'])} & "
                f"{fmt_t(tr) if impl.startswith('cuda') else '--'} & {fmt_t(a['t_total'])} & {a['mem_mb']:.0f} \\\\")
    lines.append(phase_row("Sequential", "seq", 1))
    for p in nps:
        lines.append(phase_row(f"MPI, $P={p}$", "mpi", p))
    for i, lab in gcols:
        lines.append(phase_row(lab, i, 1))
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(DATA, "table_phases.tex"), "w").write("\n".join(lines) + "\n")

    # ---------- Courbes PGFPlots ----------
    def coords(pairs):
        return " ".join(f"({x},{y:.6g})" for x, y in pairs if y is not None and y > 0)

    pt = [f"\\addplot[c1, thick, mark=*] coordinates {{{coords((m, T('seq',1,m)) for m in sizes)}}};",
          "\\addlegendentry{Sequential}"]
    for p in nps:
        pt += [f"\\addplot[{COLORS.get(p,'c7')}, thick, mark={MARKS.get(p,'o')}] coordinates "
               f"{{{coords((m, T('mpi',p,m)) for m in sizes)}}};", f"\\addlegendentry{{MPI $P={p}$}}"]
    for i, lab in GPU:
        sty = "c8, very thick, mark=o, dashed" if i == "cuda" else "c5, thick, mark=x, densely dashed"
        pt += [f"\\addplot[{sty}] coordinates {{{coords((m, T(i,1,m)) for m in sizes)}}};",
               f"\\addlegendentry{{{lab}}}"]
    open(os.path.join(DATA, "plot_times.tex"), "w").write("\n".join(pt) + "\n")

    # Speedup en fonction de P (scalabilité forte), une courbe par taille
    ps = []
    size_colors = ["c1", "c2", "c3", "c4", "c5", "c6"]
    for k, m in enumerate(sizes):
        ts = T("seq", 1, m)
        ps += [f"\\addplot[{size_colors[k % 6]}, thick, mark=*] coordinates "
               f"{{{coords((p, ts / T('mpi',p,m)) for p in nps)}}};",
               f"\\addlegendentry{{$m={m}$}}"]
    ps += [f"\\addplot[black, dashed, domain=1:{nps[-1]}, samples=2] {{x}};", "\\addlegendentry{ideal}"]
    open(os.path.join(DATA, "plot_scaling.tex"), "w").write("\n".join(ps) + "\n")

    # Speedup en fonction de m (MPI P max et CUDA)
    pm = []
    for p in nps:
        pm += [f"\\addplot[{COLORS.get(p,'c7')}, thick, mark={MARKS.get(p,'o')}] coordinates "
               f"{{{coords((m, T('seq',1,m) / T('mpi',p,m)) for m in sizes)}}};",
               f"\\addlegendentry{{MPI $P={p}$}}"]
    for i, lab in GPU:
        sty = "c8, very thick, mark=o, dashed" if i == "cuda" else "c5, thick, mark=x, densely dashed"
        pm += [f"\\addplot[{sty}] coordinates "
               f"{{{coords((m, T('seq',1,m) / T(i,1,m)) for m in sizes)}}};",
               f"\\addlegendentry{{{lab}}}"]
    pm += [f"\\addplot[gray, densely dotted, domain={sizes[0]}:{sizes[-1]}, samples=2] {{1}};"]
    open(os.path.join(DATA, "plot_speedup_m.tex"), "w").write("\n".join(pm) + "\n")

    # Balayage de la hauteur de bloc
    rawb = load(os.path.join(RES, "raw_block.csv"))
    blk = sorted(((b, med(rows, "t_fill"), p, m) for (i, p, m, b), rows in rawb.items()), key=lambda x: x[0])
    if blk:
        bp = [f"\\addplot[c4, thick, mark=diamond*] coordinates {{{coords((b, t) for b, t, _, _ in blk)}}};"]
        blk_p, blk_m = blk[0][2], blk[0][3]
        best_b = min(blk, key=lambda x: x[1])
    else:
        bp, blk_p, blk_m, best_b = ["\\addplot coordinates {(1,1)};"], 0, 0, (0, 0, 0, 0)
    open(os.path.join(DATA, "plot_block.tex"), "w").write("\n".join(bp) + "\n")

    # Effet de cache (coût par cellule vs largeur de ligne)
    shape = defaultdict(list)
    sp = os.path.join(RES, "raw_shape.csv")
    if os.path.exists(sp):
        with open(sp) as f:
            for r in csv.DictReader(f):
                shape[(int(r["n"]), int(r["m"]))].append(float(r["t_fill"]))
    lines = ["\\begin{tabular}{rrrr}", "\\toprule",
             "$n$ (width) & $m$ & $2n\\times 4$ bytes & ns per cell \\\\", "\\midrule"]
    ns_cell = {}
    for (n, m), ts in sorted(shape.items()):
        v = st.median(ts) / (n * m) * 1e9
        ns_cell[n] = v
        lines.append(f"{n:,} & {m:,} & {2*n*4/1024:.0f}\\,KiB & {v:.2f} \\\\".replace(",", "\\,")
                     .replace("\\\\,KiB", "\\,KiB"))
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(DATA, "table_cache.tex"), "w").write("\n".join(lines) + "\n")

    # Influence du contenu des données
    dd = defaultdict(list)
    dp = os.path.join(RES, "raw_data.csv")
    if os.path.exists(dp):
        with open(dp) as f:
            for r in csv.DictReader(f):
                dd[(r["kind"], r["impl"])].append(float(r["t_fill"]))
    labels = {"binary": "Binary ($s=2$)", "dna": "DNA ($s=4$)", "protein": "Protein ($s=20$)",
              "text": "Latin text ($s=26$)", "identical": "Identical ($Y=X$)"}
    lines = ["\\begin{tabular}{lrr}", "\\toprule",
             f"Input (random unless stated) & $T_{{\\text{{seq}}}}$ & $T_{{\\text{{MPI}}}}^{{P={nps[-1]}}}$ \\\\", "\\midrule"]
    for kind in ["binary", "dna", "protein", "text", "identical"]:
        if (kind, "seq") in dd:
            lines.append(f"{labels[kind]} & {fmt_t(st.median(dd[(kind,'seq')]))} & "
                         f"{fmt_t(st.median(dd[(kind,'mpi')]))} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(DATA, "table_data.tex"), "w").write("\n".join(lines) + "\n")

    # ---------- Macros ----------
    pmax = nps[-1]
    s_best = T("seq", 1, big) / T("mpi", pmax, big)
    best_mpi = max(((T("seq",1,big) / T("mpi",p,big), p) for p in nps))
    mac = [
        "% Fichier généré automatiquement par scripts/aggregate.py — ne pas éditer",
        f"\\newcommand{{\\EnvCPU}}{{{tex_escape(env.get('cpu','?'))}}}",
        f"\\newcommand{{\\EnvCores}}{{{env.get('cores','?')}}}",
        f"\\newcommand{{\\EnvMem}}{{{env.get('mem_gb','?')}}}",
        f"\\newcommand{{\\EnvOS}}{{{tex_escape(env.get('os','?'))}}}",
        f"\\newcommand{{\\EnvCC}}{{{tex_escape(env.get('cc','?'))}}}",
        f"\\newcommand{{\\EnvMPI}}{{{tex_escape(env.get('mpi','?'))}}}",
        f"\\newcommand{{\\EnvGPU}}{{{tex_escape(env.get('gpu','not available'))}}}",
        f"\\newcommand{{\\EnvNVCC}}{{{tex_escape(env.get('nvcc','--'))}}}",
        f"\\newcommand{{\\EnvReps}}{{{env.get('reps','?')}}}",
        f"\\newcommand{{\\EnvDate}}{{{env.get('date','?')}}}",
        f"\\newcommand{{\\NPList}}{{{', '.join(map(str, nps))}}}",
        f"\\newcommand{{\\PMax}}{{{pmax}}}",
        f"\\newcommand{{\\BigM}}{{{big:,}}}".replace(",", "\\,"),
        f"\\newcommand{{\\SeqBig}}{{{fmt_t(T('seq',1,big))}}}",
        f"\\newcommand{{\\SeqRate}}{{{big*big/T('seq',1,big,'t_fill')/1e6:.0f}}}",
        f"\\newcommand{{\\MPIPmaxBig}}{{{fmt_t(T('mpi',pmax,big))}}}",
        f"\\newcommand{{\\SMPIPmaxBig}}{{{s_best:.2f}}}",
        f"\\newcommand{{\\EMPIPmaxBig}}{{{s_best/pmax:.2f}}}",
        f"\\newcommand{{\\SMPIBest}}{{{best_mpi[0]:.2f}}}",
        f"\\newcommand{{\\PMPIBest}}{{{best_mpi[1]}}}",
        f"\\newcommand{{\\MPIOneOverhead}}{{{(T('mpi',1,big)/T('seq',1,big)-1)*100:.0f}}}",
        f"\\newcommand{{\\SMPISmall}}{{{T('seq',1,sizes[0])/T('mpi',pmax,sizes[0]):.2f}}}",
        f"\\newcommand{{\\SmallM}}{{{sizes[0]}}}",
        f"\\newcommand{{\\SeqSmall}}{{{fmt_t(T('seq',1,sizes[0]))}}}",
        f"\\newcommand{{\\LaunchSmall}}{{{2*sizes[0]-1}}}",
        f"\\newcommand{{\\BlockP}}{{{blk_p}}}",
        f"\\newcommand{{\\BlockBest}}{{{best_b[0]}}}",
        f"\\newcommand{{\\SeqMemBig}}{{{T('seq',1,big,'mem_mb'):.0f}}}",
        f"\\newcommand{{\\MPIMemProcBig}}{{{T('mpi',pmax,big,'mem_mb')/pmax:.0f}}}",
        f"\\newcommand{{\\SeqBackBig}}{{{fmt_t(T('seq',1,big,'t_back'))}}}",
        f"\\newcommand{{\\NsCellMin}}{{{min(ns_cell.values()) if ns_cell else 0:.2f}}}",
        f"\\newcommand{{\\NsCellMax}}{{{max(ns_cell.values()) if ns_cell else 0:.2f}}}",
        *[f"\\newcommand{{\\NsSeq{r}}}{{{T('seq',1,m,'t_fill')/(m*m)*1e9:.2f}}}"
          for r, m in zip(["I", "II", "III", "IV", "V", "VI"], sizes)],
        *[f"\\newcommand{{\\SizeM{r}}}{{{m:,}}}".replace(",", "\\,")
          for r, m in zip(["I", "II", "III", "IV", "V", "VI"], sizes)],
        *[f"\\newcommand{{\\RatioSeq{r}}}{{{T('seq',1,sizes[k+1])/T('seq',1,sizes[k]):.1f}}}"
          for k, r in zip(range(len(sizes) - 1), ["I", "II", "III", "IV", "V"])],
        *[f"\\newcommand{{\\RatioTh{r}}}{{{(sizes[k+1]/sizes[k])**2:.0f}}}"
          for k, r in zip(range(len(sizes) - 1), ["I", "II", "III", "IV", "V"])],
        "\\newif\\ifcudadata",
        "\\cudadatatrue" if has_cuda else "\\cudadatafalse",
    ]
    if has_cuda:
        mac += [f"\\newcommand{{\\SCUDABig}}{{{T('seq',1,big)/T('cuda',1,big):.2f}}}",
                f"\\newcommand{{\\SCUDAFillBig}}{{{T('seq',1,big,'t_fill')/T('cuda',1,big,'t_fill'):.2f}}}",
                f"\\newcommand{{\\CUDABig}}{{{fmt_t(T('cuda',1,big))}}}",
                f"\\newcommand{{\\SCUDASmall}}{{{T('seq',1,sizes[0])/T('cuda',1,sizes[0]):.2f}}}"]
    else:
        mac += ["\\newcommand{\\SCUDABig}{--}", "\\newcommand{\\SCUDAFillBig}{--}",
                "\\newcommand{\\CUDABig}{--}", "\\newcommand{\\SCUDASmall}{--}"]
    # Macros spécifiques aux deux versions GPU (v1 = cuda_naive, v2 = cuda)
    def gm(name, val):
        mac.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    n_v1 = 2 * big - 1
    n_v2 = 2 * ((big + 63) // 64) - 1
    gm("LaunchVOne", f"{n_v1:,}".replace(",", "\\,"))
    gm("LaunchVTwo", n_v2)
    has_v1 = (("cuda_naive", 1, big) in agg)
    mac += ["\\newif\\ifcudavone", "\\cudavonetrue" if has_v1 else "\\cudavonefalse"]
    if has_v1:
        a1 = agg[("cuda_naive", 1, big)]
        gm("CUDAvOneBig", fmt_t(a1["t_total"]))
        gm("CUDAvOneFill", fmt_t(a1["t_fill"]))
        gm("CUDAvOneXfer", fmt_t(a1["t_h2d"] + a1["t_d2h"]))
        gm("SCUDAvOneBig", f"{T('seq',1,big)/a1['t_total']:.2f}")
        gm("UsPerLaunch", f"{a1['t_fill']/n_v1*1e6:.1f}")
        gm("CUDAvOneXferRate", f"{4*big*big/1e9/max(a1['t_d2h'],1e-9):.1f}")
    else:
        for nm in ("CUDAvOneBig", "CUDAvOneFill", "CUDAvOneXfer", "SCUDAvOneBig", "UsPerLaunch", "CUDAvOneXferRate"):
            gm(nm, "--")
    if has_cuda:
        a2 = agg[("cuda", 1, big)]
        gm("CUDAvTwoFill", fmt_t(a2["t_fill"]))
        gm("CUDAvTwoBack", fmt_t(a2["t_back"]))
        gm("SCUDAvTwoMid", f"{T('seq',1,sizes[-2])/T('cuda',1,sizes[-2]):.2f}" if len(sizes) > 1 else "--")
        if has_v1:
            gm("GainVTwo", f"{agg[('cuda_naive',1,big)]['t_total']/a2['t_total']:.1f}")
        else:
            gm("GainVTwo", "--")
        best = max(((T('seq',1,big)/T('mpi',p,big), p) for p in nps))
        gm("CUDAvsMPI", f"{T('mpi',best[1],big)/a2['t_total']:.2f}")
    else:
        for nm in ("CUDAvTwoFill", "CUDAvTwoBack", "SCUDAvTwoMid", "GainVTwo", "CUDAvsMPI"):
            gm(nm, "--")
    open(os.path.join(DATA, "macros.tex"), "w").write("\n".join(mac) + "\n")

    print(open(os.path.join(RES, "summary.md")).read())


if __name__ == "__main__":
    main()
