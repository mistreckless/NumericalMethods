"""Практическая работа № 2."""

from pathlib import Path
import numpy as np
import scipy.stats as st
from collections import Counter
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
A = np.array
results = [
    [
        385,
        378,
        518,
        366,
        315,
        498,
        308,
        340,
        271,
        216,
        386,
        397,
        254,
        287,
        421,
        303,
        364,
        352,
        261,
        456,
        333,
    ],
    [533, 588, 567, 632, 512, 603, 599, 540, 614, 534],
    [690, 804, 726, 890, 801, 837, 828],
]
duration = [6, 5, 3, 9, 5, 9, 2, 4, 3, 6, 1, 9, 3, 5, 8, 2, 5, 7, 3, 6, 4]
jumps = list(map(A, results))
months = A(duration)
beg = jumps[0]


def f(x, n=2):
    return ("%.*f" % (n, x)).replace(".", ",")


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


def box(a, g, names, unit):
    a.boxplot(
        g,
        tick_labels=names,
        whis=(0, 100),
        patch_artist=True,
        boxprops={"facecolor": "#afe0da"},
        medianprops={"color": orange, "linewidth": 2},
    )
    a.set_ylabel(unit)


def summary(x):
    mode, count = Counter(x).most_common(1)[0]
    return [
        str(len(x)),
        f(x.mean()),
        str(int(mode)) if count > 1 else "нет",
        *[f(j) for j in np.percentile(x, [0, 25, 50, 75, 100])],
    ]


def var(x):
    s = x.std(ddof=1)
    d = abs(x - x.mean()).mean()
    return [
        f(v)
        for v in [
            np.ptp(x),
            st.iqr(x),
            d,
            s * s,
            s,
            100 * np.ptp(x) / x.mean(),
            100 * d / x.mean(),
            100 * s / x.mean(),
        ]
    ]


def stats(names, xs):
    table(
        "Признак|n|Среднее|Мода|min|Q1|Me|Q3|max",
        [[n] + summary(x) for n, x in zip(names, xs)],
    )
    table(
        "Признак|R|IQR|d|s²|s|Vr, %|Vd, %|CV, %",
        [[n] + var(x) for n, x in zip(names, xs)],
    )


def main():
    names = ["Начинающие", "Продолжающие", "Мастера"]
    stats(names, jumps)
    (a,) = plots(1, 150)
    box(a, jumps, names, "Лучший результат, см")
    edges = np.arange(200, 551, 50)
    cnt = np.histogram(beg, edges)[0]
    save_plot()
    table(
        "Длина, см|Число прыгунов|Доля, %|Накоплено, %",
        [
            [f"[{e}, {e + 50})", n, f(n * 100 / 21), f(total * 100 / 21)]
            for e, n, total in zip(edges, cnt, cnt.cumsum())
        ],
    )
    a, b = plots()
    a.hist(beg, edges, color=teal, edgecolor="white")
    a.set(xlabel="Длина, см", ylabel="Спортсмены")
    scatter(b, months, beg, "Стаж, мес.", "Длина, см")
    save_plot()
    q = st.norm.ppf(0.95, beg.mean(), beg.std(ddof=1))

    print("Регрессия по стажу, наклон, сдвиг, r и p:", st.linregress(months, beg))
    print("95-й перцентиль по нормальной модели и порог в см:", q, np.ceil(q))
    print(
        "Эмпирический P95, место Шуры и разница до порога:",
        np.percentile(beg, 95),
        1 + sum(beg > 456),
        np.ceil(q) - 456,
    )

    plt.close("all")


if __name__ == '__main__':
    main()