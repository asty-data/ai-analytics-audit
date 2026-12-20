"""Общий вид графиков: серый фон данных и один акцентный цвет, заголовок — вывод."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRAY, LINE, ACCENT, SOFT = "#151917", "#4f5753", "#b4bab6", "#e1e4df", "#e8590c", "#f6b48f"
plt.rcParams.update({"font.family": ["PT Sans", "DejaVu Sans"], "font.size": 14, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": LINE, "grid.linewidth": .8, "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": "white", "lines.linewidth": 2})


def canvas(title, sub, size=(10, 5.4), top=.80, **kw):
    fig, ax = plt.subplots(figsize=size, **kw)
    fig.subplots_adjust(left=.08, right=.97, top=top, bottom=.12)
    fig.text(.03, .955, title, fontsize=19, fontweight="bold", va="top")
    fig.text(.03, .955 - .075 * (1 + title.count("\n")), sub, fontsize=12.5, color=INK2, va="top")
    return fig, ax


def save(fig, path):
    fig.savefig(path, dpi=170)
    plt.close(fig)
