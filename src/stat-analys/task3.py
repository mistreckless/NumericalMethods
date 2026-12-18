"""Практическая работа № 3.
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
    n = A([120, 30, 30, 20, 200, 100])
    t = A([40, 65, 100, 150, 15, 30])
    table(
        "Система|Режимы|Время, мин|Минут на режим",
        [
            [
                letter,
                n[j : j + 2].sum(),
                n[j : j + 2] @ t[j : j + 2],
                f(np.average(t[j : j + 2], weights=n[j : j + 2])),
            ]
            for j, letter in zip([0, 2, 4], "АБВ")
        ],
    )
    rates = A([60, 120, 180, 360, 720])
    rt = A([22, 19, 45, 12, 10, 20, 55, 14, 25, 35, 28, 15, 30, 18, 24])
    crit = st.t.ppf(0.975, len(rt) - 1)
    delta = crit * st.sem(rt)
    (a,) = plots(1, 95)
    a.scatter(range(1, 16), rt, color=teal)
    a.axhline(20, color=orange, ls="--", label="Норматив среднего")
    a.axhline(rt.mean(), color=ink, label="Среднее")
    a.axhspan(
        rt.mean() - delta,
        rt.mean() + delta,
        color=teal,
        alpha=0.13,
        label="95% ДИ среднего",
    )
    a.set(xlabel="Номер опыта", ylabel="Отклик, мин", xticks=range(1, 16), xlim=(0.5, 21))
    a.legend(fontsize=9, loc="upper right")
    save_plot()
    sigma = (2048 - 512) / 6
    cycles = int(np.ceil((1.96 * sigma / 50) ** 2))
    raw = A(
        [
            480,
            510,
            495,
            520,
            470,
            505,
            490,
            530,
            485,
            515,
            498,
            502,
            475,
            525,
            492,
            508,
            499,
            6500,
            8200,
            12500,
        ]
    )
    center = np.median(raw)
    mad = st.median_abs_deviation(raw)
    radius = 3 * 1.4826 * mad
    keep = abs(raw - center) <= radius
    clean = raw[keep]
    stats(["До, мкс", "После, мкс"], [raw, clean])
    table(
        "Поток|P95, мкс|P99, мкс|P99,9, мкс",
        [
            [label, *[f(k) for k in np.percentile(x, [95, 99, 99.9])]]
            for label, x in [("До", raw), ("После", clean)]
        ],
    )
    a, b = plots(2, 100)
    a.scatter(range(1, 21), raw, c=np.where(keep, teal, orange))
    a.set(yscale="log", xlabel="Номер импульса", ylabel="Время, мкс")
    a.set_yticks([500, 2000, 10000], ["500", "2000", "10000"])
    a.minorticks_off()
    b.scatter(range(1, 18), clean, color=teal)
    b.axhspan(center - radius, center + radius, color=teal, alpha=0.13)
    b.set(xlabel="Оставшиеся импульсы", ylabel="Время, мкс")
    save_plot()

    print(
        "Среднее время, скорость и коэффициент сжатия:",
        np.average(t, weights=n),
        st.hmean(rates),
        st.gmean([2, 0.5, 8]),
    )
    print("Среднее время отклика, s и t:", rt.mean(), rt.std(ddof=1), crit)
    print("95% ДИ:", rt.mean() - delta, rt.mean() + delta)
    print("Испытания, длительность в часах:", cycles, cycles * 15 / 60)
    print("MAD, MADN, границы:", mad, radius / 3, center - radius, center + radius)
    print(
        "Выбросы:",
        raw[~keep],
        "Верхняя граница трёх сигм:",
        raw.mean() + 3 * raw.std(ddof=1),
    )
    
    plt.close("all")


if __name__ == "__main__":
    main()