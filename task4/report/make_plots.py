"""Generuje wykresy i tabele do sprawozdania z zadania 4.

Uruchomienie (z folderu task4/report):  python make_plots.py
Wejście: data/grid.csv (hmat --grid, r = 1), data/grid_r4.csv (r = 4), data/check.txt,
         out/grid_k<k>_{H,HH}.ppm (rysunki z rysowacza).
Wynik: fig_matvec_time.pdf, fig_mul_time.pdf, fig_compressed.pdf, fig_compressed_sq.pdf,
       liczby.tex (współczynniki dopasowania), tab_*.tex.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                     "legend.fontsize": 7.5, "figure.dpi": 150})

d = np.genfromtxt("data/grid.csv", delimiter=",", names=True)
d4 = np.genfromtxt("data/grid_r4.csv", delimiter=",", names=True)
N = d["N"]


def fit(x, y):
    """Dopasowanie y = alpha * x^beta metodą najmniejszych kwadratów w skali log-log."""
    beta, loga = np.polyfit(np.log(x), np.log(y), 1)
    return np.exp(loga), beta


def num(v, digits=3):
    """Liczba w notacji LaTeX: 1.23 \\cdot 10^{-4}, z przecinkiem dziesiętnym."""
    if v == 0:
        return "0"
    mant, exp = f"{v:.{digits - 1}e}".split("e")
    return f"{mant.replace('.', '{,}')}\\cdot 10^{{{int(exp)}}}"


def dec(v, digits=2):
    return f"{v:.{digits}f}".replace(".", "{,}")


def thousands(v):
    return f"{int(v):,}".replace(",", "\\,")


macros = {}
for key, col, flops, title, macro in (("matvec", "matvec_ms", "matvec_flops", "czas $Hx$ [ms]", "MV"),
                                      ("mul", "mul_ms", "mul_flops", "czas $H\\cdot H$ [ms]", "MM")):
    t = d[col]
    a, b = fit(N, t)
    fa, fb = fit(N, d[flops])
    a4, b4 = fit(d4["N"], d4[col])
    macros[f"alfa{macro}"], macros[f"beta{macro}"] = num(a), dec(b)
    macros[f"betaOps{macro}"], macros[f"betaCzteryR{macro}"] = dec(fb), dec(b4)
    print(f"{key}: czas = {a:.3e} * N^{b:.3f} ms;  operacje: N^{fb:.3f};  r=4: czas N^{b4:.3f}")

    xs = np.geomspace(N[0], N[-1], 200)
    fig, axs = plt.subplots(1, 2, figsize=(5.8, 2.5))
    for ax, scale in zip(axs, ("linear", "log")):
        ax.plot(N, t, "o", ms=5, color="tab:blue", label="pomiar")
        ax.plot(xs, a * xs**b, "-", lw=1, color="tab:red",
                label=f"$\\alpha N^\\beta$, $\\alpha={num(a, 2)}$, $\\beta={dec(b)}$")
        ax.set_xscale(scale)
        ax.set_yscale(scale)
        ax.set_xlabel("rozmiar macierzy $N=2^{3k}$")
        ax.set_ylabel(title)
        ax.set_title("skala liniowa" if scale == "linear" else "skala logarytmiczna", fontsize=8)
        if scale == "log":
            ax.set_xticks(N, [f"{int(n)}\n$k={int(k)}$" for n, k in zip(N, d["k"])])
            ax.minorticks_off()
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(f"fig_{key}_time.pdf")

macros["czasMMmaxR"] = f"{d['mul_ms'][-1]:.0f}"
macros["czasMMmaxCzteryR"] = f"{d4['mul_ms'][-1]:.0f}"

with open("liczby.tex", "w") as f:
    for name, value in macros.items():
        f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")


def table(path, spec, header, rows):
    with open(path, "w") as f:
        f.write(f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\\toprule\n{header}\\\\\n\\midrule\n")
        f.write("".join(" & ".join(r) + " \\\\\n" for r in rows))
        f.write("\\bottomrule\n\\end{tabular}\n")


table("tab_macierze.tex", "rrrrrr",
      "$k$ & $N=2^{3k}$ & niezerowe & liście & liczb w drzewie & \\% macierzy gęstej",
      [[f"{int(r['k'])}", thousands(r["N"]), thousands(r["nnz"]), thousands(r["leaves"]), thousands(r["storage"]),
        f"${dec(100 * r['storage'] / r['N']**2)}$"] for r in d])

for key, ms, flops, err, norm in (("matvec", "matvec_ms", "matvec_flops", "matvec_error", "\\|Ax-Hx\\|^2"),
                                  ("mul", "mul_ms", "mul_flops", "mul_error", "\\|A^2-H^2\\|^2")):
    table(f"tab_{key}.tex", "rrrrrr",
          f"$k$ & $N$ & czas [ms] & operacje & ${norm}$, $r=1$ & ${norm}$, $r=4$",
          [[f"{int(r['k'])}", thousands(r["N"]), f"${r[ms]:.{4 if r[ms] < 1 else 1}f}$".replace(".", "{,}"),
            thousands(r[flops]), f"${num(r[err])}$", f"${num(q[err])}$"] for r, q in zip(d, d4)])


def shrink(img, size=1024):
    """Zmniejsza duży rysunek, biorąc najciemniejszy piksel z bloku, żeby cienkie linie nie znikły."""
    a = np.array(img.convert("L"))
    f = a.shape[0] // size
    if f < 2:
        return a
    return a.reshape(size, f, size, f).min(axis=(1, 3))


for suffix, out, sym in (("H", "fig_compressed.pdf", "H"), ("HH", "fig_compressed_sq.pdf", "H^2")):
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4))
    for ax, k in zip(axs, (2, 3, 4)):
        ax.imshow(shrink(Image.open(f"out/grid_k{k}_{suffix}.ppm")), cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest" if k == 2 else "antialiased")
        ax.set_title(f"${sym}$, $k={k}$, $N={8**k}$", fontsize=8)
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=450, bbox_inches="tight")

# Tabela testu poprawności (hmat --check): check_table.tex
rows = []
for line in open("data/check.txt"):
    parts = line.split()
    if len(parts) >= 9 and "x" in parts[0] and parts[1] == "*":
        dims = f"${parts[0].replace('x', chr(92) + 'times ')}$ $\\cdot$ ${parts[2].replace('x', chr(92) + 'times ')}$"
        r, e1, e2, e3, f1, f2 = parts[3:9]
        rows.append([dims, r, f"${num(float(e1), 2)}$", f"${num(float(e2), 2)}$", f"${num(float(e3), 2)}$",
                     thousands(f1), thousands(f2)])
table("check_table.tex", "lrrrrrr",
      "$A\\cdot B$ & $r$ & błąd $Ax$ & błąd $A+A_2$ & błąd $AB$ & operacje $AB$ & klasycznie", rows)
