"""Практическая работа № 1
"""

from pathlib import Path
import numpy as np
import scipy.stats as st
from collections import Counter
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
A = np.array


def cols(rows, i, j):
    return A([r[i:j] for r in rows], float).T


observations = [
    (2, 16),
    (1, 12),
    (2, 21),
    (2, 9),
    (2, 20),
    (2, 22),
    (2, 21),
    (1, 16),
    (2, 11),
    (5, 17),
    (2, 24),
    (2, 22),
    (3, 21),
    (2, 14),
    (2, 22),
    (2, 16),
    (2, 4),
    (2, 1),
    (2, 22),
    (2, 11),
    (3, 16),
    (2, 22),
    (2, 13),
    (2, 21),
    (3, 22),
    (2, 7),
]
cars, km = cols(observations, 0, 2)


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
    bins = np.arange(0, 26, 5)
    counts = np.histogram(km, bins)[0]
    nums = [sum(cars == j) for j in range(1, 6)]
    table(
        "Число ТС|ДТП|Доля, %|Участок, км|ДТП|Доля, %",
        [
            [i + 1, n, f(100 * n / 26), f"{i * 5}–{i * 5 + 5}", m, f(100 * m / 26)]
            for i, (n, m) in enumerate(zip(nums, counts))
        ],
    )
    a, b = plots(2, 100)
    a.bar(range(1, 6), nums, color=teal)
    a.set(xlabel="Число ТС", ylabel="ДТП", xticks=range(1, 6))
    b.hist(km, bins, color=teal, edgecolor="white")
    b.set(xlabel="Километр КАД", ylabel="ДТП", xticks=bins)
    save_plot()
    stats(["Число ТС", "Место, км"], [cars, km])

    plt.close("all")

if __name__ == "__main__":
    main()