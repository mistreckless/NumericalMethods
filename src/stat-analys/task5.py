"""Практическая работа № 5.
"""

import csv
from pathlib import Path
import numpy as np
import scipy.stats as st
from scipy.cluster.vq import kmeans2
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
data_dir = out / "data_05"


def read_data(name):
    path = data_dir / (name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file, delimiter=";")
        next(rows)  # Заголовки
        return [row for row in rows if row]


def samples(name):
    # Число наблюдений в группах разное, пропуски в конце столбцов не учитываем.
    return [
        np.array([float(x) for x in col if x.strip()])
        for col in zip(*read_data(name), strict=True)
    ]


sup = samples("suppliers")
vacc = samples("vaccine")
ad, sales = np.array(read_data("advertising"), dtype=float).T

fish = read_data("fish")
water = np.array([row[-1] for row in fish])
fishdata = np.array([row[1:4] for row in fish], dtype=float).T
groups = [
    [values[water == kind] for kind in ("Пресная", "Соленая")] for values in fishdata
]

shares = read_data("shares")
drug = read_data("drug")
countries = read_data("countries")
fund = np.array([row[1:-1] for row in shares], dtype=float)
med = np.array([row[1:] for row in drug], dtype=float)


def number(value):
    # В исходной таблице для Гаити в графе лет обучения записана дата.
    try:
        return float(value)
    except ValueError:
        return np.nan


world = np.array([[number(x) for x in row[2:]] for row in countries])


def cluster(data, k, order=0):
    z = st.zscore(data)
    rng = np.random.default_rng(42)
    runs = [kmeans2(z, k, iter=60, minit="++", seed=rng) for i in range(80)]
    centers, labels = min(runs, key=lambda pair: np.sum((z - pair[0][pair[1]]) ** 2))
    return centers[:, order].argsort().argsort()[labels]


L = cluster(fund, 3)
M = cluster(med, 2, 3)
features = world[:, 2:6].copy()
missing = np.isnan(features)
features[missing] = np.nanmedian(features, axis=0)[np.where(missing)[1]]
W = cluster(features, 4)


def cross(labels, rows, idx, levels):
    return [
        [
            sum(
                l == i and r[idx].strip() == a
                for l, r in zip(labels, rows, strict=True)
            )
            for a in levels
        ]
        for i in range(max(labels) + 1)
    ]


levels = ["Low", "Medium", "High", "Very High"]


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


def anova(label, g):
    d1, d2 = len(g) - 1, sum(map(len, g)) - len(g)
    F, p = st.f_oneway(*g)
    return [
        label,
        f"{d1}, {d2}",
        f(F, 3),
        f(st.f.ppf(0.95, d1, d2), 3),
        pval(p),
        "различаются" if p < 0.05 else "нет оснований",
    ]


table(
    "Группа|Размер|Среднее|Станд. отклонение",
    [
        [name, len(g), f(g.mean()), f(g.std(ddof=1))]
        for name, g in zip(["Alfa", "Beta", "Gamma"], sup)
    ],
)
table(
    "Сравнение|df1, df2|F|F крит.|p|Средние",
    [
        anova(label, g)
        for label, g in zip(
            [
                "Все три",
                "Alfa и Beta",
                "Beta и Gamma",
                "Alfa и Gamma",
                "Вакцина и плацебо",
            ],
            [sup, sup[:2], sup[1:], sup[::2], vacc],
        )
    ],
)
a, b = plots(2, 145)
box(a, sup, ["Alfa", "Beta", "Gamma"], "Оценка качества")
box(b, vacc, ["Вакцина", "Плацебо"], "Уровень лейкоцитов")
save_plot()
sl, ic, r, p, _ = st.linregress(ad, sales)
a, b = plots(2, 127)
scatter(a, ad, sales, "Реклама, тыс. руб./мес.", "Продажи, тыс. шт.", left=20)
a.scatter(20, ic + sl * 20, color=orange)
b.axhline(0, color=ink, lw=1)
b.bar(ad, sales - ic - sl * ad, width=7, color=teal)
b.set(xlabel="Реклама, тыс. руб./мес.", ylabel="Остаток, тыс. шт.")
save_plot()
traits = ["Глубина, м", "Размер, см", "Давление, атм"]
table(
    "Признак|Пресная, n=6|Солёная, n=24|F(1, 28)|p",
    [
        [label, *[f(t.mean()) for t in g], *anova(label, g)[2:5:2]]
        for label, g in zip(traits, groups)
    ],
)
for ax, g, label in zip(plots(3, 106), groups, traits):
    box(ax, g, ["Пресн.", "Сол."], label)
save_plot()
table(
    "Кластер|n|За 5 лет|Риск|Расходы|Налоги|Buy / Hold / Sell",
    [
        [
            name,
            sum(L == i),
            *[f(k) for k in fund[L == i].mean(0)[[0, 1, 7, 8]]],
            " / ".join(map(str, row)),
        ]
        for i, (name, row) in enumerate(
            zip(
                ["Продать", "Удерживать", "Купить"],
                cross(L, shares, -1, ["Buy", "Hold", "Sell"]),
            )
        )
    ],
)
a, b = plots(2, 135)
for i in range(3):
    a.scatter(
        fund[L == i, 1],
        fund[L == i, 0],
        color=colors[i],
        label=["Продать", "Держать", "Купить"][i],
    )
a.set(xlabel="Риск", ylabel="Результат за 5 лет")
a.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.25),
    ncol=3,
    handlelength=0.7,
    columnspacing=0.6,
    handletextpad=0.2,
    frameon=False,
)
for i in range(2):
    b.scatter(
        med[M == i, :3].mean(1),
        med[M == i, 3:].mean(1),
        color=[teal, orange][i],
        label=["Препарат", "Плацебо"][i],
    )
b.set(xlabel="Среднее Resp", ylabel="Среднее Pulse")
b.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.25),
    ncol=2,
    handlelength=0.7,
    frameon=False,
)
save_plot()
table(
    "Кластер|Resp1|Resp2|Resp3|Pulse1|Pulse2|Pulse3",
    [
        [label, *map(f, med[M == i].mean(0))]
        for i, label in enumerate(["Низкий Pulse", "Высокий Pulse"])
    ],
)
match = cross(M, drug, 0, ["Новое лекарство", "Плацебо"])


def ks(x):
    z = np.sort(st.norm.cdf(st.zscore(x, axis=-1, ddof=1)), axis=-1)
    n = z.shape[-1]
    return np.maximum(
        (np.arange(1, n + 1) / n - z).max(-1), (z - np.arange(n) / n).max(-1)
    )


def main():
    rng = np.random.default_rng(124)
    null = {
        n: ks(rng.normal(size=(5000, n))) for n in np.unique(np.isfinite(world).sum(axis=0))
    }
    labels = [
        "Ранг уровня жизни",
        "Индекс уровня жизни",
        "Ожидаемая жизнь",
        "Ожидаемое обучение",
        "Фактическое обучение",
        "ВНД на человека",
        "Индекс жизни, женщины",
        "Ожидаемая жизнь, женщины",
        "Ожидаемое обучение, женщины",
        "Фактическое обучение, женщины",
        "Индекс жизни, мужчины",
        "Ожидаемая жизнь, мужчины",
        "Ожидаемое обучение, мужчины",
        "Фактическое обучение, мужчины",
        "Экономическое неравенство",
        "Ранг гендерного неравенства",
        "Материнская смертность",
        "Подростковые беременности",
        "Высшее образование, женщины",
        "Высшее образование, мужчины",
        "Занятость женщин",
        "Занятость мужчин",
    ]
    rows = []
    passed = []
    for j, x in enumerate(world.T):
        x = x[np.isfinite(x)]
        d = ks(x)
        prob = (1 + sum(null[len(x)] >= d)) / 5001
        sw = st.shapiro(x).pvalue
        if prob >= 0.05:
            passed.append(j)
        rows.append(
            [
                chr(67 + j) + "   " + labels[j],
                len(x),
                f(d, 3),
                pval(prob),
                pval(sw),
                "да" if prob >= 0.05 else "нет",
            ]
        )
    table("Столбец и показатель|n|D|p КС|p ШУ|H0 по КС", rows)
    letters = [chr(67 + j) for j in passed]
    corr = np.eye(len(passed))
    for i, j in enumerate(passed):
        for k, m in enumerate(passed[:i]):
            good = np.isfinite(world[:, j] + world[:, m])
            corr[i, k] = corr[k, i] = st.pearsonr(world[good, j], world[good, m]).statistic
    (a,) = plots(1, 340)
    a.imshow(corr, cmap="BrBG", vmin=-1, vmax=1)
    a.grid(False)
    a.set(
        xticks=range(len(letters)),
        yticks=range(len(letters)),
        xticklabels=letters,
        yticklabels=letters,
    )
    for i, row in enumerate(corr):
        for j, vv in enumerate(row):
            a.text(
                j,
                i,
                f(vv, 3),
                ha="center",
                va="center",
                color="white" if abs(vv) > 0.65 else ink,
                fontsize=9,
            )
    save_plot()
    names = ["Низкий", "Средний", "Высокий", "Очень высокий"]
    table(
        "Кластер|n|Жизнь, лет|Ожид. учёба|Факт. учёба|ВНД, $",
        [
            [
                label,
                sum(W == i),
                *[f(k, 1) for k in features[W == i].mean(0)[:3]],
                f(features[W == i, 3].mean(), 0),
            ]
            for i, label in enumerate(names)
        ],
    )
    a, b = plots(2, 162)
    for i, name in enumerate(names):
        xx = features[W == i]
        a.scatter(xx[:, 2], xx[:, 0], s=11, color=colors[i], label=name)
        b.scatter(xx[:, 1], xx[:, 3] / 1000, s=11, color=colors[i])
    a.set(xlabel="Фактическая учёба, лет", ylabel="Продолжительность жизни, лет")
    a.figure.legend(loc="outside lower center", ncol=4, frameon=False)
    b.set(xlabel="Ожидаемая учёба, лет", ylabel="ВНД на человека, тыс. $")
    save_plot()
    cm = cross(W, countries, 1, levels)
    table(
        "Кластер|Low|Medium|High|Very High",
        [[label, *row] for label, row in zip(names, cm)],
    )

    print("Лейкоциты, средние по группам:", [v.mean() for v in vacc])
    print("Реклама: наклон, сдвиг, r, p, R², прогноз:", sl, ic, r, p, r * r, ic + 20 * sl)
    print("Кластеры и группы препарата:", match, "p Фишера:", st.fisher_exact(match).pvalue)
    print("Столбцы:", letters, "Матрица корреляций:", corr.round(3))
    print("Совпадения категорий:", np.trace(cm), np.trace(cm) / len(W))
    for j in [3, 8, 12]:
        mask = np.isfinite(world[:, j])
        print(
            "Связь с занятостью мужчин:",
            labels[j],
            st.pearsonr(world[mask, j], world[mask, 21]),
        )

    plt.close("all")


if __name__ == "__main__":
    main()