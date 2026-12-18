"""Практическая работа № 4."""

from pathlib import Path
import numpy as np
import scipy.stats as st
from scipy.optimize import curve_fit
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
A = np.array


def cols(rows, i, j):
    return A([r[i:j] for r in rows], float).T


crime = [
    (19, 100),
    (15, 40),
    (22, 112),
    (13, 60),
    (9, 58),
    (16, 90),
    (10, 32),
    (17, 68),
    (5, 26),
    (11, 30),
]
u, v = cols(crime, 0, 2)
prod = [
    (4.8, 58, 1.5),
    (12, 111, 1.6),
    (6.5, 71, 1.8),
    (9.5, 93, 1.9),
    (10.3, 99.5, 2.1),
    (11.2, 106, 1.9),
    (12, 112, 2.1),
    (12.9, 119, 2.5),
    (13.7, 125, 2.7),
    (4.5, 44, 1.2),
    (2.1, 35, 1.8),
    (3.2, 55, 1.3),
    (2.8, 48, 1.3),
    (4.9, 59, 1.3),
    (4.5, 57, 1.9),
    (26, 2, 1.1),
    (4.8, 58, 1.5),
    (12, 111, 1.6),
    (6.5, 71, 1.9),
    (2, 34, 1.7),
    (2.2, 36, 1.8),
    (2.9, 41, 1.2),
    (2.6, 46, 1.2),
    (4.2, 47, 1.1),
    (4.7, 47, 1.3),
    (3, 53, 1.2),
    (4.6, 59, 1.2),
    (3.3, 59, 1.2),
    (5.1, 88, 1.2),
    (6.9, 94, 1.8),
    (2.1, 47, 1.9),
]
cost, y, work = cols(prod, 0, 3)
ok = cost < np.percentile(cost, 75) + 1.5 * st.iqr(cost)
defects = [
    (9.28, 0.085),
    (9.8, 0.09),
    (9.78, 0.09),
    (8.93, 0.081),
    (10.72, 0.099),
    (10.7, 0.098),
    (9.76, 0.09),
    (10.2, 0.092),
    (9.88, 0.094),
    (10.34, 0.0942),
    (9.07, 0.086),
    (9.76, 0.088),
    (9.64, 0.0875),
    (9.76, 0.088),
    (9.56, 0.089),
    (9.02, 0.084),
    (10.42, 0.094),
    (10.58, 0.095),
    (9.12, 0.0847),
    (9.99, 0.0921),
    (9.88, 0.094),
    (9.28, 0.084),
    (10.54, 0.096),
    (9.46, 0.088),
    (9.78, 0.091),
    (9.09, 0.083),
    (9.9, 0.091),
    (10.59, 0.095),
    (9.61, 0.0885),
    (9.47, 0.085),
    (9.99, 0.091),
]
pressure, fail = cols(defects, 0, 2)
fail *= 100
temp = [
    (100, 127),
    (104, 139),
    (108, 147),
    (113, 151),
    (117, 155),
    (121, 154),
    (125, 153),
    (129, 148),
    (133, 146),
    (138, 136),
    (142, 129),
]
T, Y = cols(temp, 0, 2)
spill = [(1, 12.1), (3, 4.4), (5, 2), (6, 1.4), (7, 1), (8, 0.3)]
time, c = cols(spill, 0, 2)


def r2(y, pred):
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def decay(t, a, b):
    return a * np.exp(-b * t)


ab = curve_fit(decay, time, c, p0=[18, 0.5])[0]


def f(x, n=2):
    return ("%.*f" % (n, x)).replace(".", ",")


def pval(p):
    return "<0,0001" if p < 0.0001 else f(p, 4)


mpl.rcParams.update(
    {
        "font.size": 10,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#666666",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.2,
        "axes.unicode_minus": False,
    }
)
ink = "black"
teal = "#365677"
orange = "#b14d25"
colors = [orange, "#ad842c", teal, ink]


def table(header, rows):
    print()
    print(header.replace("|", "  |  "))
    for row in rows:
        print("  |  ".join(map(str, row)))


def plots(n=2, height=145):
    fig, axes = plt.subplots(
        1,
        n,
        figsize=(7.1, max(2.15, height / 72 + 0.7)),
        layout="constrained",
        squeeze=False,
    )
    return axes[0]


def save_plot():
    fig = plt.gcf()
    target = out / f"{Path(__file__).stem}_{fig.number}.png"
    fig.savefig(target, dpi=240, bbox_inches="tight", pad_inches=0.06)
    print("График:", target.name)


def scatter(a, x, z, xlabel, ylabel, fn=None, left=None):
    a.scatter(x, z, s=20, color=teal)
    t = np.linspace(x.min() if left is None else left, x.max(), 160)
    a.plot(
        t, (fn if fn is not None else np.poly1d(np.polyfit(x, z, 1)))(t), color=orange
    )
    a.set(xlabel=xlabel, ylabel=ylabel)


a, b = plots(2, 125)
scatter(a, u, v, "Незанятые на 1 000", "Преступления на 10 000")
scatter(b, pressure, fail, "Давление, кгс/см²", "Дефекты, %")
save_plot()


def corrow(name, x, z):
    r, p = st.pearsonr(x, z, alternative="greater")
    return [
        name,
        len(x),
        f(r, 3),
        pval(p),
        "отвергается" if p < 0.05 else "не отвергается",
    ]


def main():
    table(
        "Фактор → результат|n|r|p|H0",
        [
            corrow("Незанятость → преступность", u, v),
            corrow("Давление → доля дефектов", pressure, fail),
        ],
    )
    table(
        "Фактор → выпуск|n|r|p|H0",
        [
            corrow(label, x[m], y[m])
            for m, tag in [(np.ones(len(y), bool), "все"), (ok, "без 16.08")]
            for x, label in [(cost, "Затраты, " + tag), (work, "Выработка, " + tag)]
        ],
    )
    a, b = plots(2, 125)
    scatter(a, cost[ok], y[ok], "Затраты, млн руб.", "Выпуск, тыс. шт./день")
    a.scatter(cost[~ok], y[~ok], color=orange)
    scatter(b, work[ok], y[ok], "Выработка, тыс. шт./ч", "Выпуск, тыс. шт./день")
    b.scatter(work[~ok], y[~ok], color=orange)
    save_plot()
    slope, offset = np.polyfit(cost[ok], y[ok], 1)
    poly = np.poly1d(np.polyfit(T, Y, 2))
    peak = -poly[1] / (2 * poly[2])
    a, b = plots(2, 116)
    scatter(a, T, Y, "Температура, °C", "Выпуск, шт./день", poly)
    a.set(xlim=(100, 143), ylim=(120, 160))
    scatter(
        b, time, c, "После выброса, ч", "Концентрация, мг/л", lambda t: decay(t, *ab), 0
    )
    save_plot()

    for label, x, z in [
        ("Преступность", u, v),
        ("Дефекты", pressure, fail),
        ("Затраты", cost, y),
        ("Затраты без выброса", cost[ok], y[ok]),
        ("Температура", T, Y),
    ]:
        fit = st.linregress(x, z)
        print(
            label,
            "наклон, сдвиг, R² и двустороннее p:",
            fit.slope,
            fit.intercept,
            fit.rvalue**2,
            fit.pvalue,
        )
    print(
        "Корреляции затрат и выработки:",
        st.pearsonr(cost, work).statistic,
        st.pearsonr(cost[ok], work[ok]).statistic,
    )
    print(
        "Граница по затратам, исключённый день:",
        np.percentile(cost, 75) + 1.5 * st.iqr(cost),
        np.flatnonzero(~ok) + 1,
    )
    print("Затраты при выпуске 120 тысяч:", (120 - offset) / slope)
    print(
        "Коэффициенты параболы, R², оптимум, выпуск:",
        poly.c,
        r2(Y, poly(T)),
        peak,
        poly(peak),
    )
    print(
        "C(0), скорость спада, R² экспоненты и прямой:",
        *ab,
        r2(c, decay(time, *ab)),
        st.pearsonr(time, c).statistic ** 2,
    )

    plt.close("all")


if __name__ == "__main__":
    main()