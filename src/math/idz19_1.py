"""Рябушко, часть 4, ИДЗ 19.1, вариант 8.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, norm, t

# Таблица 1.8
data = np.array([
    37, 49, 43, 31, 44, 38, 40, 31, 28, 43,
    32, 44, 47, 29, 51, 25, 43, 38, 41, 32,
    38, 24, 49, 40, 32, 34, 31, 28, 37, 46,
    41, 35, 43, 25, 37, 46, 38, 24, 41, 50,
    38, 29, 41, 32, 34, 49, 44, 37, 31, 47,
    50, 34, 25, 37, 40, 32, 35, 28, 44, 43,
    46, 37, 41, 35, 29, 43, 38, 31, 26, 34,
    49, 32, 46, 26, 38, 35, 40, 51, 37, 46,
    37, 25, 40, 34, 24, 44, 32, 28, 34, 38,
    44, 34, 29, 47, 37, 49, 43, 35, 47, 50])
alpha, gamma = 0.025, 0.90
sample = np.sort(data)
size = sample.size
groups = 9
edges = np.linspace(sample.min(), sample.max(), groups + 1)
width = edges[1] - edges[0]
mid = (edges[1:] + edges[:-1]) / 2
# Все интервалы замкнуты слева. Последний включает и правый конец.
counts, _ = np.histogram(sample, bins=edges)
weights = counts / size
cumulative = np.r_[0, counts.cumsum()] / size

# Группированные оценки по серединам интервалов
first = mid * counts
second = mid**2 * counts
mean = first.sum() / size
variance = second.sum() / size - mean**2
sigma = np.sqrt(variance)
corrected = sigma * np.sqrt(size / (size - 1))

# Критерий Пирсона. Учитываем хвосты нормального распределения.
z = (edges - mean) / sigma
z[0], z[-1] = -np.inf, np.inf
prob = np.diff(norm.cdf(z))
expected = size * prob
assert expected.min() >= 5, "Для этой выборки нужно объединить малые группы"
parts = (counts - expected)**2 / expected
stat = parts.sum()
df = groups - 1 - 2
critical = chi2.ppf(1 - alpha, df)
p_value = chi2.sf(stat, df)
assert np.isclose(stat, (counts**2 / expected).sum() - size)
assert counts.sum() == size and np.isclose(expected.sum(), size)

# Доверительные интервалы
nu = size - 1
student = t.ppf((1 + gamma) / 2, nu)
delta = student * corrected / np.sqrt(size)
mean_ci = mean + np.array([-delta, delta])


def coverage(q):
    return chi2.cdf(nu / (1 - q)**2, nu) - chi2.cdf(nu / (1 + q)**2, nu)


q = brentq(lambda value: coverage(value) - gamma, 0, 0.999)
sigma_ci = corrected * np.array([1 - q, 1 + q])


def save_tables(folder):
    def csv(name, header, columns):
        np.savetxt(folder / name, np.column_stack(columns), delimiter=";",
                   header=header, comments="", fmt="%.10g", encoding="utf-8-sig")

    csv("intervals.csv", "Начало;Конец;Середина;Частота;Доля;Плотность;Накопленная доля;nc;nc²",
        [edges[:-1], edges[1:], mid, counts, weights, weights / width,
         cumulative[1:], first, second])
    csv("pearson.csv", "z1;z2;Вероятность;Частота;Ожидаемая частота;Вклад в χ²",
        [z[:-1], z[1:], prob, counts, expected, parts])
    result = f"""ИДЗ 19.1. Вариант 8
Вариационный ряд
{sample.reshape(10, 10)}
Размах = {np.ptp(sample)}, ширина = {width:g}
Суммы nc и nc² = {first.sum():g} и {second.sum():g}
По интервалам: среднее = {mean:.4f}, дисперсия = {variance:.4f}
σв = {sigma:.6f}, s = {corrected:.6f}
Без группировки: среднее = {sample.mean():.4f}, дисперсия = {sample.var():.4f}
χ² = {stat:.6f}, степеней свободы = {df}, критическое значение = {critical:.6f}
p = {p_value:.6f}, α = {alpha}. H₀ {'не отвергается' if stat < critical else 'отвергается'}.
γ = {gamma}, t = {student:.7f}, δ = {delta:.7f}, q = {q:.8f}
Интервал для μ: ({mean_ci[0]:.4f}, {mean_ci[1]:.4f})
Интервал для σ: ({sigma_ci[0]:.4f}, {sigma_ci[1]:.4f})"""
    print(result)
    (folder / "results.txt").write_text(result, encoding="utf-8")


def plot(folder):
    blue = "#111111"
    fmt = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
    for name, ylabel in [("polygon", "Частота"), ("histogram", "Плотность частоты"),
                         ("distribution", "F*(x)")]:
        fig, ax = plt.subplots(figsize=(7, 2.6 if name == "distribution" else 2.1),
                               constrained_layout=True)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dddddd")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_xticks(edges)
        if name == "polygon":
            ax.plot(mid, counts, "o-", color=blue)
            ax.set_xticks(mid)
            ax.set_ylim(0, counts.max() + 3)
            for x, y in zip(mid, counts):
                ax.text(x, y + 0.85, str(y), ha="center")
        elif name == "histogram":
            ax.bar(mid, weights / width, width=width, color="#d9d9d9", edgecolor=blue)
            ax.set_ylim(0, 0.065)
        else:
            values = np.r_[edges[0] - 2, np.unique(sample), edges[-1] + 2]
            empirical = np.searchsorted(sample, values, side="left") / size
            ax.step(values, empirical, where="pre", color=blue, label="Исходный ряд")
            ax.plot(edges, cumulative, "o--", color="#555555", ms=4,
                    label="Накопленные доли по интервалам")
            ax.legend(frameon=False, fontsize=9)
        fig.savefig(folder / (name + ".png"), dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "Результаты"
    output.mkdir(exist_ok=True)
    save_tables(output)
    plot(output)
