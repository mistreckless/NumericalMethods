"""Матричная игра.
"""
from fractions import Fraction as F
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

A = [[F(x, 1000) for x in row] for row in
     [(484, 392, 342), (410, 494, 470), (401, 430, 431)]]
out = Path(__file__).resolve().parent / "Графики"


def dec(x, digits=6):
    return f"{float(x):.{digits}f}".replace(".", ",")


def intersect(lines):
    # Каждая пара содержит значения прямой на левом и правом концах.
    (a, b), (c, d) = lines
    t = (c - a) / ((b - a) - (d - c))
    assert 0 < t < 1
    return t, a + (b - a) * t


def plot(lines, labels, var, envelope, filename):
    t, v = intersect(lines)
    fig, ax = plt.subplots(figsize=(7.4, 3.45), layout="constrained")
    for (a, b), label, color in zip(lines, labels, ["#315476", "#b13922"]):
        ax.plot([0, 1], [float(a), float(b)], lw=2, label=label, color=color)
    left, right = map(envelope, zip(*lines))
    ax.plot([0, float(t), 1], list(map(float, (left, v, right))),
            color="#171717", lw=2.1, ls=(0, (4, 3)),
            label=("Нижняя" if envelope == min else "Верхняя") + " огибающая")
    ax.vlines(float(t), .33, float(v), colors="0.35", linestyles=":")
    ax.hlines(float(v), 0, float(t), colors="0.35", linestyles=":")
    ax.scatter(float(t), float(v), s=56, color="#c18a28", edgecolor="black", zorder=5)
    ax.annotate(f"{var} = {t}\nV ≈ {dec(v)}", (float(t), float(v)),
                xytext=(0, 16 if envelope == min else -40),
                textcoords="offset points", ha="center", fontsize=11)
    ax.set(xlim=(0, 1), ylim=(.33, .49), xlabel=f"Вероятность {var}",
           ylabel="Выигрыш игрока A")
    ax.set_xticks([i / 10 for i in range(11)])
    ax.set_yticks([i / 100 for i in range(34, 49, 2)])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: dec(x, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: dec(y, 2)))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    ax.grid(alpha=.22)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / filename, dpi=240)
    plt.close(fig)


def main():
    low, high = max(map(min, A)), min(map(max, zip(*A)))
    print("Нижняя и верхняя цены:", dec(low, 3), dec(high, 3))
    # Вторая строка лучше третьей. В оставшихся строках B выбирает
    # третий столбец вместо второго, поскольку минимизирует выигрыш A.
    assert all(x > y for x, y in zip(A[1], A[2]))
    assert all(row[2] < row[1] for row in A[:2])
    p_lines = [(A[1][j], A[0][j]) for j in (0, 2)]
    q_lines = [(row[2], row[0]) for row in A[:2]]
    p, v = intersect(p_lines)
    q, w = intersect(q_lines)
    P, Q = (p, 1-p, F(0)), (q, F(0), 1-q)
    # Проверка всех чистых ответов в исходной игре 3 × 3.
    PA = [sum(x*y for x, y in zip(P, col)) for col in zip(*A)]
    AQ = [sum(x*y for x, y in zip(Q, row)) for row in A]
    assert sum(P) == sum(Q) == 1
    assert low <= min(PA) == v == w == max(AQ) <= high
    for name, values in [("P", P), ("Q", Q), ("P·A", PA), ("A·Q", AQ)]:
        print(name, "=", tuple(map(str, values)), "≈", "  ".join(map(dec, values)))
    print("V =", v, "≈", dec(v, 9))
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 11,
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})
    plot(p_lines, ["Столбец $B_1$", "Столбец $B_3$"], "p", min, "P.png")
    plot(q_lines, ["Строка $A_1$", "Строка $A_2$"], "q", max, "Q.png")


if __name__ == "__main__":
    main()
