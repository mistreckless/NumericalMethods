"""Пунктуальность рейсов из Нью-Йорка, 2013 год.
Установка: python -m pip install numpy pandas scipy matplotlib
Запуск: python flights.py
flights.csv — выборка столбцов из открытого набора nycflights13.
https://vincentarelbundock.github.io/Rdatasets/csv/nycflights13/flights.csv
Дата собрана из year, month, day. Исходные строки сохранены.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.vq import kmeans2
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter

base = Path(__file__).resolve().parent
charts = base / "Графики"
charts.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "axes.axisbelow": True,
    }
)
blue, red, gold = "#315476", "#b13922", "#c18a28"


def save(name):
    plt.savefig(charts / (name + ".png"), dpi=240, bbox_inches="tight", pad_inches=0.05)
    plt.close()


raw = pd.read_csv(base / "flights.csv", parse_dates=["date"])
cols = ["dep_delay", "arr_delay", "distance"]
df = raw.dropna(subset=cols).copy()
df["late"] = df.arr_delay >= 15
x, y, d = [df[c].to_numpy() for c in cols]
print("Всего, полных, опоздали:", len(raw), len(df), df.late.sum(), df.late.mean())
for col in ["origin", "carrier", "dest", "late"]:
    print(df[col].value_counts().to_string())
print("Пунктуальность, %:", 100 * (1 - df.late.mean()))
print("Частоты задержек прилёта")
print(
    pd.cut(df.arr_delay, [-np.inf, 0, 15, 60, np.inf], right=False).value_counts(
        sort=False
    )
)
# 1. Описательные показатели и проверка нормальности
fig, axes = plt.subplots(
    2, 3, figsize=(8, 3.35), layout="constrained", height_ratios=[2.3, 1]
)
for j, (z, title) in enumerate(
    zip([x, y, d], ["Вылет, мин", "Прилёт, мин", "Дальность, мили"])
):
    s = pd.Series(z)
    mad = stats.median_abs_deviation(z)
    print(title, "среднее, моды:", s.mean(), s.mode().tolist())
    print("Мин, Q1, Me, Q3, макс, P95:", np.percentile(z, [0, 25, 50, 75, 100, 95]))
    print(
        "Размах, IQR, s², s, MAD, NMAD:",
        np.ptp(z),
        stats.iqr(z),
        s.var(),
        s.std(),
        mad,
        mad * 1.4826,
    )
    print(
        "Асимметрия, эксцесс, тест нормальности:",
        s.skew(),
        s.kurt(),
        stats.normaltest(z),
    )
    a, b = axes[:, j]
    limits = (-60, 150) if j < 2 else (0, 5100)
    a.hist(z, bins=35, range=limits, weights=np.ones(len(z)) * 100 / len(z), color=blue)
    a.set_title(title)
    if j == 0:
        a.set_ylabel("Доля, %")
    b.boxplot(
        z,
        orientation="horizontal",
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#c8d7e4"},
        medianprops={"color": red},
    )
    b.set_yticks([])
save("01_Распределения")

# 2. Связи и парная регрессия
for label, z in [("Вылет", x), ("Расстояние", d)]:
    print(label, stats.spearmanr(z, y), stats.pearsonr(z, y))
fit = stats.linregress(x, y)
print(
    "Модель:",
    fit,
    "R²",
    fit.rvalue**2,
    "прогноз при 30 мин:",
    fit.intercept + 30 * fit.slope,
)
airports = df.groupby("origin").arr_delay
print(airports.agg(["size", "mean", "median", "std"]))
print(
    "Доля межгрупповой вариации:",
    sum(len(g) * (g.mean() - y.mean()) ** 2 for _, g in airports)
    / sum((y - y.mean()) ** 2),
)
print("ANOVA", stats.f_oneway(*(g.values for _, g in airports)))
fig, (a, b, c) = plt.subplots(1, 3, figsize=(8, 2.55), layout="constrained")
sample = df.sample(3500, random_state=42)
for ax, col, label in [
    (a, "dep_delay", "Вылет, мин"),
    (b, "distance", "Дальность, мили"),
]:
    ax.scatter(sample[col], sample.arr_delay, s=3, alpha=0.28, color=blue)
    ax.set(xlabel=label, ylim=(-80, 250))
a.set_xlim(-25, 220)
a.set_ylabel("Прилёт, мин")
xx = np.array([-25, 220])
a.plot(xx, fit.intercept + fit.slope * xx, color=red)
c.bar(airports.mean().index, airports.mean(), color=blue)
c.set(xlabel="Аэропорт", ylabel="Среднее, мин")
save("02_Связи")

# 3. Кластеры перевозчиков с достаточным количеством рейсов
carriers = df.groupby("carrier").agg(
    n=("late", "size"),
    share=("late", "mean"),
    p95=("arr_delay", lambda z: z.quantile(0.95)),
)
carriers = carriers[carriers.n >= 1000].copy()
carriers.share *= 100
z = stats.zscore(carriers[["share", "p95"]].to_numpy())
runs = [kmeans2(z, 3, minit="++", iter=50, seed=i) for i in range(30)]
centers, ids = min(runs, key=lambda pair: np.sum((z - pair[0][pair[1]]) ** 2))
carriers["group"] = centers[:, 0].argsort().argsort()[ids] + 1
print(carriers.sort_values("group"))
print(carriers.groupby("group")[["share", "p95"]].mean())
fig, a = plt.subplots(figsize=(7.8, 2.42), layout="constrained")
for k, row in carriers.iterrows():
    a.scatter(row.share, row.p95, color=[blue, gold, red][int(row.group) - 1])
    a.annotate(
        k,
        (row.share, row.p95),
        xytext={"DL": (-17, 3), "AA": (4, 4), "9E": (5, 3), "WN": (5, -5)}.get(
            k, (4, 2)
        ),
        textcoords="offset points",
    )
a.set(xlabel="Доля опозданий, %", ylabel="P95 прилёта, мин")
a.margins(0.12, 0.16)
save("03_Перевозчики")

# 4. Дневная p-карта и Парето по аэропортам назначения
day = df.groupby("date").late.agg(["size", "sum", "mean"]).sort_index()
p = df.late.mean()
err = 3 * np.sqrt(p * (1 - p) / day["size"])
lo = (p - err).clip(lower=0)
hi = (p + err).clip(upper=1)
print("Ниже и выше границ:", sum(day["mean"] < lo), sum(day["mean"] > hi))
print("День максимальной доли:", day.loc[day["mean"].idxmax()])
print("Дни с пунктуальностью от 80%:", (day["mean"] <= 0.20).sum())
fig, a = plt.subplots(figsize=(8, 2.4), layout="constrained")
a.plot(day.index, 100 * day["mean"], color=blue, lw=0.9, label="Доля за день")
a.plot(day.index, 100 * hi, color=red, lw=1, label="Контрольные границы")
a.plot(day.index, 100 * lo, color=red, lw=1)
a.axhline(100 * p, color="black", ls="--", lw=1, label="Средняя доля")
a.xaxis.set_major_formatter(DateFormatter("%d.%m"))
a.set_ylabel("Опоздали, %")
a.legend(ncol=3, fontsize=10, loc="upper center")
a.set_ylim(0, 100)
a.set_xlim(day.index.min(), day.index.max())
save("04_Карта")
dest = df.loc[df.late, "dest"].value_counts()
cum = dest.cumsum() / dest.sum() * 100
print(
    "Первые направления:",
    pd.concat([dest, 100 * dest / df.dest.value_counts(), cum], axis=1).head(),
)
print(
    "Парето:",
    dest.head(10),
    cum.iloc[[2, 9]],
    "80%:",
    np.argmax(cum.values >= 80) + 1,
    "из",
    len(dest),
)
fig, a = plt.subplots(figsize=(8, 2.7), layout="constrained")
b = a.twinx()
ranks = np.arange(1, len(dest) + 1)
a.bar(ranks, dest, color=blue)
b.plot(ranks, cum, color=red, lw=1.7)
b.axhline(80, ls="--", lw=0.9, color=red)
b.grid(False)
b.set(ylabel="Накоплено, %", ylim=(0, 105))
a.set(
    xlabel="Аэропорты назначения по убыванию числа опозданий",
    ylabel="Рейсов",
    xlim=(0, len(dest) + 1),
)
a.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
save("05_Парето")

# 5. Прогноз на сутки вперёд. В расчёт входят только предыдущие дни.
series = day["sum"].astype(float)
assert (np.diff(series.index.values) == np.timedelta64(1, "D")).all()
dynamic = pd.DataFrame(
    {
        "число": series,
        "прирост": series.diff(),
        "темп роста, %": series / series.shift() * 100,
        "темп прироста, %": series.pct_change() * 100,
        "базисный прирост": series - series.iloc[0],
    }
)
print(dynamic.head(), dynamic.tail(), series.describe())
print(
    "Средний прирост, средний темп роста:",
    series.diff().mean(),
    100 * (series.iloc[-1] / series.iloc[0]) ** (1 / (len(series) - 1)),
)
future = pd.Timestamp(series.index.values[-1] + np.timedelta64(1, "D"))
history = series.reindex(series.index.union([future])).shift()
models = pd.DataFrame(
    {
        "Вчера": history,
        "Неделю назад": history.shift(6),
        "Среднее за 7 дней": history.rolling(7).mean(),
        "Среднее за 28 дней": history.rolling(28).mean(),
    }
)
test = series.tail(60)
errors = models.loc[test.index].sub(test, axis=0)
mae = errors.abs().mean()
print(
    pd.DataFrame(
        {"MAE": mae, "RMSE": np.sqrt((errors**2).mean()), "прогноз": models.loc[future]}
    )
)
best = mae.idxmin()
print(best, future, round(models.loc[future, best]))
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 4.1), layout="constrained")
a.set_xlim(series.index.min(), series.index.max())
a.plot(series, color=blue, lw=0.85)
a.plot(series.rolling(7).mean(), color=red, label="Среднее за 7 дней")
a.legend(loc="upper right", fontsize=10)
a.set_ylim(0, 810)
b.plot(test, color=blue, label="Факт")
b.plot(models.loc[test.index, best], color=red, label="Прогноз")
b.legend(ncol=2, fontsize=10)
for ax in (a, b):
    ax.set_ylabel("Опозданий")
    ax.xaxis.set_major_formatter(DateFormatter("%d.%m"))
save("06_Динамика")
