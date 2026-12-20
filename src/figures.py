"""Генерирует 4 редакционных статических графика для README и архива (v2).
Запуск: python src/figures.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from style import ACCENT, GRAY, INK, INK2, LINE, SOFT, canvas, plt, save

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "figures"
F.mkdir(exist_ok=True)

summary = json.loads((ROOT / "out/eval_summary.json").read_text(encoding="utf-8"))
traps = json.loads((ROOT / "out/traps_impact.json").read_text(encoding="utf-8"))
d = pd.read_csv(ROOT / "out/scores.csv")

MODEL_ORDER = ["claude-opus-5-5", "claude-sonnet-5-5", "gpt-6.3-astra", "gemini-4-neon"]
MODEL_NAMES = {
    "claude-opus-5-5": "Claude Opus 5.5\n(Anthropic)",
    "claude-sonnet-5-5": "Claude Sonnet 5.5\n(Anthropic)",
    "gpt-6.3-astra": "GPT-6.3 Astra\n(OpenAI)",
    "gemini-4-neon": "Gemini 4 Neon\n(Google)",
}
MODE_ORDER = ["baseline", "analyst_skill", "pipeline"]
MODE_LABELS = {
    "baseline": "Запрос в лоб",
    "analyst_skill": "С инструкцией",
    "pipeline": "Инженерный контур*",
}
QN = {
    "q1_net_revenue": "Чистая выручка",
    "q2_orders_2010": "Число заказов (2010)",
    "q3_aov_2010": "Средний чек (2010)",
    "q4_repeat_share": "Повторные покупатели",
    "q5_top_product_dec_2011": "Товар-лидер декабря",
    "q6_dec_vs_nov_2011": "Декабрь к ноябрю",
    "q7_best_new_customers_month": "Пик новых клиентов",
}

bm = pd.DataFrame(summary["by_model"])

# 1. Прогресс по 3 режимам для 4 флагманских моделей
fig, ax = canvas(
    "С инструкцией все 56 ответов прошли проверку",
    "Доля ответов, прошедших проверку с допусками (2 попытки × 7 вопросов = 14 ответов на модель)",
    size=(11.2, 5.4), top=.77,
)
fig.subplots_adjust(left=.08, right=.97, bottom=.19)
x = np.arange(len(MODEL_ORDER))
w = 0.25
colors = {"baseline": "#c4c9c5", "analyst_skill": ACCENT, "pipeline": "#526067"}
for idx, mode in enumerate(MODE_ORDER):
    vals = [float(bm[(bm["mode"] == mode) & (bm["model"] == m)]["acc_pct"].iloc[0]) for m in MODEL_ORDER]
    bars = ax.bar(x + (idx - 1) * w, vals, width=w * 0.92, color=colors[mode], label=MODE_LABELS[mode], zorder=3)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 2.2,
            f"{v:.0f}%", ha="center", va="bottom",
            fontsize=10.5, fontweight="bold" if mode == "analyst_skill" else "normal",
            color=ACCENT if mode == "analyst_skill" else INK,
        )
ax.set(xticks=x, xticklabels=[MODEL_NAMES[m] for m in MODEL_ORDER], ylim=(0, 118), yticks=[0, 25, 50, 75, 100], yticklabels=["0%", "25%", "50%", "75%", "100%"])
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=11)
ax.grid(axis="x", visible=False)
fig.text(.03, .03, "*В «Инженерном контуре» 4 расхождения у Gemini 4 Neon и GPT-6.3 Astra на q7 — строгий 12-мес. прогрев когорт (2011-10, 221 клиент).", fontsize=9.8, color=INK2)
save(fig, F / "01_mode_progression.png")

# 2. Структура исходов по режимам (100% stacked horizontal bars)
fig, ax = canvas(
    "С инструкцией все ответы попали в допуск",
    "Распределение 56 ответов в каждом режиме (4 модели × 2 запуска × 7 вопросов)",
    size=(10.8, 4.4), top=.74,
)
fig.subplots_adjust(left=.24, right=.97, bottom=.21)
statuses = [
    ("correct", "Верно (совпало с эталоном)", "#4a5c53"),
    ("warned", "Не совпало, но предупредил", "#e9a97f"),
    ("silent", "Тихая ошибка", ACCENT),
    ("code_error", "Ошибка кода", "#2a2e2c"),
]
y_pos = np.arange(len(MODE_ORDER))[::-1]
left = np.zeros(len(MODE_ORDER))
for key, label, color in statuses:
    vals = np.array([100.0 * summary["by_mode"][m][key] / summary["by_mode"][m]["total"] for m in MODE_ORDER])
    counts = [summary["by_mode"][m][key] for m in MODE_ORDER]
    if vals.sum() == 0:
        continue
    ax.barh(y_pos, vals, left=left, height=0.52, color=color, label=label, edgecolor="white", lw=1)
    for y, v, c, l in zip(y_pos, vals, counts, left):
        if v >= 7:
            ax.text(l + v / 2, y, f"{c} ({v:.0f}%)", ha="center", va="center",
                    color="white" if key in ("correct", "silent", "code_error") else INK,
                    fontsize=10.5, fontweight="bold")
        elif c > 0:
            ax.text(l + v / 2, y + 0.34, f"{c}", ha="center", va="bottom",
                    color=ACCENT if key == "silent" else INK, fontsize=9.5, fontweight="bold")
    left += vals
ax.set(yticks=y_pos, yticklabels=[MODE_LABELS[m] for m in MODE_ORDER], xlim=(0, 100), ylim=(-0.55, 2.58), xticks=[0, 25, 50, 75, 100], xticklabels=["0%", "25%", "50%", "75%", "100%"])
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.48, -0.15), fontsize=10.5)
ax.grid(axis="y", visible=False)
save(fig, F / "02_silent_errors.png")

# 3. Тепловая карта по 7 вопросам и 3 режимам
fig, axs = canvas(
    "Короткий запрос дал 0 из 8 по динамике декабря",
    "Сколько попыток из 2 прошло проверку (2011-10* = методологическое расхождение: 12-мес. прогрев когорт)",
    size=(12.2, 6.1), top=.71, ncols=3, sharey=True,
)
fig.subplots_adjust(left=.19, right=.98, wspace=.07, bottom=.06)
SHORT_M = {
    "claude-opus-5-5": "Opus\n5.5",
    "claude-sonnet-5-5": "Sonnet\n5.5",
    "gpt-6.3-astra": "Astra\n6.3",
    "gemini-4-neon": "Neon\n4",
}
for ax, mode in zip(axs, MODE_ORDER):
    sub = d[d["mode"] == mode]
    p = sub.assign(ok=sub["status"].eq("верно")).pivot_table(index="question", columns="model", values="ok", aggfunc="sum").loc[list(QN), MODEL_ORDER]
    for i, qk in enumerate(QN):
        for k, mk in enumerate(MODEL_ORDER):
            v = int(p.iloc[i, k])
            is_q7_strict = (mode == "pipeline" and qk == "q7_best_new_customers_month" and mk in ("gemini-4-neon", "gpt-6.3-astra") and v == 0)
            if is_q7_strict:
                ax.add_patch(plt.Rectangle((k + .03, i + .04), .94, .92, color="#f6decb", lw=0))
                ax.text(k + .5, i + .5, "12м*", ha="center", va="center", color=ACCENT, fontsize=11, fontweight="bold")
            else:
                bg = ["#e8590c", "#f3a27a", "#c7cec9"][v]
                ax.add_patch(plt.Rectangle((k + .03, i + .04), .94, .92, color=bg, lw=0))
                ax.text(k + .5, i + .5, f"{v}/2", ha="center", va="center", color="white" if v == 0 else INK, fontweight="bold" if v == 0 else "normal", fontsize=11)
    ax.set(xlim=(0, 4), ylim=(7, 0), xticks=[k + .5 for k in range(4)], yticks=[i + .5 for i in range(7)], yticklabels=list(QN.values()))
    ax.set_xticklabels([SHORT_M[m] for m in MODEL_ORDER], fontsize=10.5)
    ax.xaxis.tick_top(), ax.grid(visible=False), ax.spines["bottom"].set_visible(False)
    ax.set_title(MODE_LABELS[mode], fontsize=13.5, fontweight="bold", pad=12)
save(fig, F / "03_heatmap_questions.png")

# 4. Цена 4 ловушек данных (наивный vs чистый расчёт)
t1 = traps["trap_1_sheet_overlap"]
t2 = traps["trap_2_giant_cancellation"]
t3 = traps["trap_3_truncated_month"]
t4 = traps["trap_4_left_censoring"]

fig, axs = canvas(
    "Четыре тихие ловушки файла полностью искажают отчёт для бизнеса",
    "Онлайн-магазин подарков Online Retail II (1 067 371 строка). Сравнение наивного расчёта и чистого слоя SQL",
    size=(12.4, 6.8), top=.76, nrows=2, ncols=2,
)
fig.subplots_adjust(left=.16, right=.97, hspace=.58, wspace=.24, bottom=.12)

# 4a: Декабрь к ноябрю
ax = axs[0, 0]
labels = ["Весь дек.\nк ноябрю", "9 дней\n(неполн. 9-й)", "До 12:50\n9-го дня", "8 полных\nдней"]
vals = [t3["naive_dec_vs_nov_pct"], t3["raw_9_days_pct"], t3["same_ts_9days_1250_pct"], t3["clean_8_full_days_pct"]]
cols = [ACCENT, GRAY, GRAY, "#4a5c53"]
y = np.arange(len(labels))
ax.barh(y, vals, color=cols, height=.58)
for yi, v in zip(y, vals):
    ax.text(v + (2.5 if v >= 0 else -2.5), yi, f"{v:+.1f}%".replace("-", "−").replace(".", ","),
            ha="left" if v >= 0 else "right", va="center", fontsize=10, fontweight="bold")
ax.axvline(0, color=INK, lw=1)
ax.set(yticks=y, yticklabels=labels, xlim=(-98, 34), xticks=[])
ax.tick_params(axis="y", labelsize=10)
ax.set_title("Декабрь 2011 к ноябрю (размах 79,4 п.п.)", fontsize=12, fontweight="bold", loc="left", pad=10)
ax.grid(visible=False), ax.spines["bottom"].set_visible(False)

# 4b: Выручка и средний чек из-за перекрытия листов
ax = axs[0, 1]
labs_b = ["Наивный (с дублями)", "Чистый слой SQL"]
vals_b = [t1["naive_revenue_gbp"] / 1e6, t1["clean_revenue_gbp"] / 1e6]
bars = ax.bar(labs_b, vals_b, color=[ACCENT, "#4a5c53"], width=.50)
for b, v in zip(bars, vals_b):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"£{v:.2f} млн", ha="center", va="bottom", fontweight="bold", fontsize=10.5)
ax.set(ylim=(0, 23), yticks=[])
ax.tick_params(axis="x", labelsize=10.5)
ax.set_title(f"Перекрытие листов: +£{t1['extra_revenue_gbp']/1e3:.0f} тыс. (22 523 стр.)", fontsize=12, fontweight="bold", loc="left", pad=10)
ax.grid(visible=False)

# 4c: Отменённый заказ vs реальный лидер декабря
ax = axs[1, 0]
labs_c = ["23843 (отменён\nчерез 12 мин)", "23084 (реальный\nлидер декабря)"]
vals_c = [t2["naive_top_dec_2011"]["revenue_gbp"] / 1e3, t2["clean_top_dec_2011"]["revenue_gbp"] / 1e3]
bars = ax.bar(labs_c, vals_c, color=[ACCENT, "#4a5c53"], width=.50)
for b, v in zip(bars, vals_c):
    ax.text(b.get_x() + b.get_width() / 2, v + 4, f"£{v:.1f} тыс.", ha="center", va="bottom", fontweight="bold", fontsize=10.5)
ax.set(ylim=(0, 210), yticks=[])
ax.tick_params(axis="x", labelsize=10.5)
ax.set_title("Товар-лидер декабря 2011: сторно 80 995 шт.", fontsize=12, fontweight="bold", loc="left", pad=10)
ax.grid(visible=False)

# 4d: Новые клиенты (левая граница)
ax = axs[1, 1]
labs_d = ["2009-12\n(старт файла)", "2010-03\n(без 1-го мес.)", "2011-10\n(после 12м)"]
vals_d = [t4["naive_top_customers"], t4["clean_top_customers"], 221]
bars = ax.bar(labs_d, vals_d, color=[ACCENT, "#4a5c53", GRAY], width=.54)
for b, v in zip(bars, vals_d):
    ax.text(b.get_x() + b.get_width() / 2, v + 24, f"{v}", ha="center", va="bottom", fontweight="bold", fontsize=10.5)
ax.set(ylim=(0, 1160), yticks=[])
ax.tick_params(axis="x", labelsize=10.5)
ax.set_title("Пик новых клиентов: левая граница", fontsize=12, fontweight="bold", loc="left", pad=10)
ax.grid(visible=False)

save(fig, F / "04_business_impact.png")
print("Generated 4 crisp PNG charts in", F)
