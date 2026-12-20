"""Собирает флагманский интерактивный HTML-отчёт docs/index.html на базе Plotly.js.
Запуск: python src/build_report.py <адрес репозитория>"""
import json
import shutil
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "https://github.com/asty-data/ai-analytics-audit"

summary = json.loads((ROOT / "out/eval_summary.json").read_text(encoding="utf-8"))
traps = json.loads((ROOT / "out/traps_impact.json").read_text(encoding="utf-8"))
scores_df = pd.read_csv(ROOT / "out/scores.csv")

# Копируем статические PNG в docs/figures/
docs_fig = ROOT / "docs/figures"
docs_fig.mkdir(parents=True, exist_ok=True)
for old in docs_fig.glob("*.png"):
    old.unlink()
for png in (ROOT / "figures").glob("*.png"):
    shutil.copy(png, docs_fig / png.name)

payload = json.dumps(
    {
        "summary": summary,
        "traps": traps,
        "notes_sample": scores_df[scores_df["status"] != "верно"][["mode", "model", "run", "question", "answer", "control", "status"]].to_dict(orient="records"),
    },
    ensure_ascii=False,
)

b_acc = summary["by_mode"]["baseline"]["acc_pct"]
s_acc = summary["by_mode"]["analyst_skill"]["acc_pct"]
p_acc = summary["by_mode"]["pipeline"]["acc_pct"]
total_ans = summary["total_answers"]
total_runs = summary["total_runs"]
t1 = traps["trap_1_sheet_overlap"]
t2 = traps["trap_2_giant_cancellation"]
t3 = traps["trap_3_truncated_month"]
t4 = traps["trap_4_left_censoring"]

HTML = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Аудит ИИ в аналитике данных: запрос в лоб, инструкция и инженерный контур</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root {{
  --bg: #f5f6f3;
  --sf: #ffffff;
  --ink: #161a18;
  --i2: #4b544f;
  --i3: #6c7570;
  --ln: #dfe3dd;
  --ac: #c84b0f;
  --ac-soft: #fae8df;
  --ok: #3f5a4f;
  --ok-soft: #e6eeea;
  --warn: #d48952;
  --dark: #1d2326;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 16.5px/1.6 "PT Sans", "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}}
a {{ color: var(--ac); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}

.nav {{
  position: sticky; top: 0; z-index: 40;
  background: rgba(245,246,243,0.92);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--ln);
}}
.nav-inner {{
  max-width: 1120px; margin: 0 auto; padding: 10px 24px;
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
}}
.nav-links {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 14px; color: var(--i2); }}
.nav-links a {{ color: var(--i2); font-weight: 600; }}
.nav-links a:hover {{ color: var(--ac); text-decoration: none; }}
.nav-brand {{ font-size: 14px; color: var(--i3); font-weight: 600; }}

.wrap {{ max-width: 1120px; margin: 0 auto; padding: 36px 24px 90px; }}

.hero {{ padding: 18px 0 28px; }}
.eyebrow {{
  display: inline-block; font-size: 12.5px; letter-spacing: .04em; text-transform: uppercase;
  font-weight: 700; color: var(--ac); background: var(--ac-soft); padding: 4px 10px; border-radius: 99px;
  margin-bottom: 14px;
}}
h1 {{
  font-size: clamp(32px, 4.6vw, 52px); line-height: 1.08; margin: 0 0 18px; max-width: 22ch;
  letter-spacing: -0.02em;
}}
.lead {{ font-size: clamp(18px, 1.9vw, 21px); color: var(--i2); max-width: 68ch; margin: 0 0 28px; line-height: 1.5; }}

.kpi-strip {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 14px; margin: 18px 0 12px;
}}
.kpi {{
  background: var(--sf); border: 1px solid var(--ln); border-radius: 14px; padding: 18px 20px;
}}
.kpi-val {{ font-size: 34px; font-weight: 800; line-height: 1.05; letter-spacing: -0.02em; margin-bottom: 6px; }}
.kpi-val.accent {{ color: var(--ac); }}
.kpi-val.ok {{ color: var(--ok); }}
.kpi-lbl {{ font-size: 14px; color: var(--i2); line-height: 1.38; }}
.kpi-sub {{ font-size: 12.5px; color: var(--i3); margin-top: 6px; }}

section {{ margin-top: 56px; }}
.sec-num {{ font-size: 12.5px; font-weight: 700; color: var(--ac); text-transform: uppercase; letter-spacing: .06em; }}
h2 {{ font-size: clamp(24px, 2.8vw, 32px); line-height: 1.18; margin: 6px 0 10px; letter-spacing: -0.01em; }}
h3 {{ font-size: 19px; margin: 20px 0 8px; }}
.sec-lead {{ color: var(--i2); max-width: 72ch; margin: 0 0 22px; }}

.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }}
.grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; }}
.grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }}

.card {{
  background: var(--sf); border: 1px solid var(--ln); border-radius: 14px; padding: 20px 22px;
}}
.card-tag {{
  display: inline-block; font-size: 12px; font-weight: 700; color: var(--i2);
  background: #eceee9; padding: 2px 8px; border-radius: 99px; margin-bottom: 10px;
}}
.card-tag.ac {{ color: var(--ac); background: var(--ac-soft); }}
.card-tag.ok {{ color: var(--ok); background: var(--ok-soft); }}
.card-big {{ font-size: 28px; font-weight: 800; margin: 2px 0 6px; color: var(--ink); }}
.card p {{ margin: 6px 0; color: var(--i2); font-size: 15px; }}
.card .src {{ font-size: 13px; color: var(--i3); margin-top: 10px; }}

.chart-box {{
  background: var(--sf); border: 1px solid var(--ln); border-radius: 16px; padding: 20px 22px 14px; margin: 18px 0;
}}
.chart-title {{ font-size: 18px; font-weight: 800; margin: 0 0 4px; }}
.chart-sub {{ font-size: 14px; color: var(--i3); margin: 0 0 12px; }}

.tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 8px 0 12px; }}
.tab {{
  border: 1px solid var(--ln); background: #f2f4f0; color: var(--i2);
  padding: 6px 14px; border-radius: 99px; font-size: 13.5px; font-weight: 700; cursor: pointer;
  transition: all .15s;
}}
.tab:hover {{ border-color: var(--ac); color: var(--ac); }}
.tab.active {{ background: var(--ac); border-color: var(--ac); color: #fff; }}

.callout {{
  background: var(--sf); border: 1px solid var(--ln); border-left: 4px solid var(--ac);
  border-radius: 0 14px 14px 0; padding: 18px 22px; margin: 20px 0;
}}
.callout.ok {{ border-left-color: var(--ok); }}
.callout b {{ color: var(--ink); }}

.scroll {{ overflow-x: auto; background: var(--sf); border: 1px solid var(--ln); border-radius: 14px; margin: 18px 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14.8px; }}
th, td {{ text-align: left; padding: 11px 14px; border-bottom: 1px solid var(--ln); vertical-align: top; }}
tr:last-child td {{ border-bottom: 0; }}
th {{ color: var(--i3); font-size: 13px; font-weight: 700; background: #fafbf9; }}
.badge {{
  display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 12px; font-weight: 700; white-space: nowrap;
}}
.b-ok {{ background: var(--ok-soft); color: var(--ok); }}
.b-warn {{ background: #f8e5d4; color: #9c4a16; }}
.b-err {{ background: #fde2d8; color: #b53408; }}

.svg-box {{
  background: var(--sf); border: 1px solid var(--ln); border-radius: 16px; padding: 20px; overflow-x: auto; margin: 18px 0;
}}
.rules {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 12px; }}
.rules li {{
  background: var(--sf); border: 1px solid var(--ln); border-radius: 12px; padding: 14px 18px;
  display: flex; gap: 14px; align-items: flex-start;
}}
.rnum {{
  flex: 0 0 28px; height: 28px; border-radius: 50%; background: var(--dark); color: #fff;
  display: inline-flex; align-items: center; justify-content: center; font-weight: 700; font-size: 14px;
}}
.footer {{
  margin-top: 64px; padding-top: 20px; border-top: 1px solid var(--ln);
  font-size: 14px; color: var(--i3); display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}}
code {{ background: #eceee9; padding: 1px 5px; border-radius: 4px; font-size: 0.9em; }}
</style>
</head>
<body>
<nav class="nav">
  <div class="nav-inner">
    <div class="nav-brand">Аудит ИИ в аналитике · <a href="{REPO}">GitHub</a></div>
    <div class="nav-links">
      <a href="#industry">Индустрия</a>
      <a href="#traps">Цена ловушек</a>
      <a href="#design">Методология</a>
      <a href="#results">Результаты</a>
      <a href="#stack">Инженерный стек</a>
      <a href="#playbook">Регламент</a>
    </div>
  </div>
</nav>

<main class="wrap">
  <header class="hero">
    <div class="eyebrow">Analytics Engineering &amp; AI Evaluation · 20.12.2026</div>
<h1>Как проверка данных меняет ответ ИИ о выручке</h1>
    <p class="lead">
Декабрьская выгрузка заканчивается 9-го числа. Восемь коротких запросов дали около −69%. Если сравнить первые восемь календарных дней двух месяцев, эталон показывает +10,2%. В эксперименте четыре модели решали семь задач на 1 067 371 строке продаж.


    </p>
    <div class="kpi-strip">
      <div class="kpi">
        <div class="kpi-val accent">72% vs 24%</div>
        <div class="kpi-lbl">Доля опрошенных, для которых в приоритете ИИ при написании кода и при управлении процессами обработки данных</div>
        <div class="kpi-sub">dbt Labs, 2026 State of Analytics Engineering</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">{b_acc:.0f}% → {s_acc:.0f}%</div>
        <div class="kpi-lbl">Доля ответов в пределах допуска при коротком запросе и с инструкцией</div>
        <div class="kpi-sub">4 модели × 2 запуска × 7 вопросов</div>
      </div>
      <div class="kpi">
        <div class="kpi-val ok">0 из 8 → 8 из 8</div>
        <div class="kpi-lbl">Сколько оценок динамики декабря прошли проверку</div>
        <div class="kpi-sub">Сравнение за 1–8 число даёт +10,2%</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">{total_ans}</div>
        <div class="kpi-lbl">Проверенных ответов в изолированной песочнице ({total_runs} запуска, 0 падений кода)</div>
        <div class="kpi-sub">Сверка с эталоном DuckDB SQL ↔ pandas</div>
      </div>
    </div>
  </header>

  <section id="industry">
    <div class="sec-num">01 · Проблема индустрии</div>
    <h2>Почему «рабочий код от ИИ» — ещё не надёжная аналитика</h2>
    <p class="sec-lead">
Скрипт может выполняться без исключений и при этом сравнивать периоды разной длины. Исследования ниже дают контекст. Результаты эксперимента на продажах рассчитаны отдельно.

    </p>
    <div class="grid-4">
      <div class="card">
        <span class="card-tag ac">dbt Labs · 2026</span>
        <div class="card-big">83%</div>
        <p><b>Доверие к данным</b> — главный приоритет дата-команд (рост с 66% за год). При этом <b>71%</b> опасаются галлюцинаций в отчётах для бизнеса.</p>
        <div class="src"><a href="https://www.getdbt.com/blog/new-dbt-labs-report-finds-ai-driven-acceleration-is-outpacing-trust-and-governance" target="_blank">State of Analytics Engineering 2026 →</a></div>
      </div>
      <div class="card">
        <span class="card-tag">Spider 2.0 · ICLR 2025</span>
        <div class="card-big">21,3%</div>
        <p>В статье сопоставлены результаты разных систем. Агент на o1-preview решил 21,3% задач Spider 2.0. Для Spider 1.0 авторы приводят результат 91,2% методов на GPT-4.</p>
        <div class="src"><a href="https://arxiv.org/abs/2411.07763" target="_blank">arXiv:2411.07763 →</a></div>
      </div>
      <div class="card">
        <span class="card-tag">DSBench · ICLR 2025</span>
        <div class="card-big">~34%</div>
        <p>Доля решённых задач анализа данных в исследовании. В наборе 466 таких задач. Моделирование оценивалось отдельно.</p>
        <div class="src"><a href="https://arxiv.org/abs/2409.07703" target="_blank">arXiv:2409.07703 →</a></div>
      </div>
      <div class="card">
        <span class="card-tag">NL2SQL-BUGs · KDD 2025</span>
        <div class="card-big">2 018</div>
        <p>Размеченных примеров для поиска смысловых ошибок в SQL. Авторы выделили 9 категорий и 31 подкатегорию.</p>
        <div class="src"><a href="https://arxiv.org/abs/2503.11984" target="_blank">arXiv:2503.11984 →</a></div>
      </div>
    </div>
  </section>

  <section id="traps">
    <div class="sec-num">02 · Бизнес-сценарий и цена ошибок</div>
    <h2>Четыре тихие ловушки, которые переворачивают отчёт директора</h2>
    <p class="sec-lead">
      Бизнес просит ответить на 7 обычных вопросов по выгрузке продаж британского интернет-магазина подарков
      <b>Online Retail II</b> (UCI, <code>1 067 371</code> строка, дек. 2009 — дек. 2011). Без проверки данных отчёт ломается в 4 местах:
    </p>
    <div class="chart-box">
      <div class="chart-title">Что происходит с ключевыми метриками, если проигнорировать грязь в данных</div>
      <div class="chart-sub">Интерактивное сравнение наивного расчёта и чистого слоя SQL (наведите на столбцы)</div>
      <div id="chart-traps" style="height:360px"></div>
    </div>
    <div class="scroll">
      <table>
        <thead>
          <tr><th>Ловушка в данных</th><th>Что именно спрятано в файле</th><th>Наивный ответ</th><th>Чистый расчёт (SQL = pandas)</th><th>Последствие для бизнеса</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><b>Перекрытие листов</b></td>
            <td>1–9 дек. 2010 продублированы на обоих листах ({t1["overlap_rows"]:,} строк)</td>
            <td><span class="badge b-err">£{t1["naive_revenue_gbp"]/1e6:.2f} млн</span><br>Чек £{t1["naive_aov_2010_gbp"]:.2f}</td>
            <td><span class="badge b-ok">£{t1["clean_revenue_gbp"]/1e6:.2f} млн</span><br>Чек £{t1["clean_aov_2010_gbp"]:.2f}</td>
            <td>Приписано +£{t1["extra_revenue_gbp"]:,.0f} несуществующей выручки, средний чек завышен на +{t1["aov_distortion_pct"]}%</td>
          </tr>
          <tr>
            <td><b>Гигантская отмена</b></td>
            <td>Сторно <code>{t2["cancel_invoice"]}</code> через 12 минут: {t2["qty"]:,} шт. товара <code>{t2["stock_code"]}</code></td>
            <td><span class="badge b-err">{t2["naive_top_dec_2011"]["stock_code"]}</span><br>£{t2["naive_top_dec_2011"]["revenue_gbp"]:,.0f}</td>
            <td><span class="badge b-ok">{t2["clean_top_dec_2011"]["stock_code"]}</span><br>£{t2["clean_top_dec_2011"]["revenue_gbp"]:,.0f}</td>
            <td>Закупка и реклама уходят в «хит», который на самом деле никто не купил</td>
          </tr>
          <tr>
            <td><b>Обрезанный месяц</b></td>
            <td>Выгрузка обрывается <b>9 дек. 2011 в 12:50</b> ({t3["dec_days_covered"]} торговых дней)</td>
            <td><span class="badge b-err">{t3["naive_dec_vs_nov_pct"]:+.1f}%</span></td>
            <td><span class="badge b-ok">{t3["clean_8_full_days_pct"]:+.1f}%</span> (8 полн. дней)<br><small>{t3["same_ts_9days_1250_pct"]:+.1f}% до 12:50 9-го дня</small></td>
            <td>Ложная паника «продажи рухнули на 69%» (размах искажения {t3["swing_pp"]} п.п.)</td>
          </tr>
          <tr>
            <td><b>Левая граница когорт</b></td>
            <td>В декабре 2009 нет прошлой истории — вся база кажется «новой»</td>
            <td><span class="badge b-err">{t4["naive_top_month"]}</span><br>{t4["naive_top_customers"]} клиентов</td>
            <td><span class="badge b-ok">{t4["clean_top_month"]}</span> ({t4["clean_top_customers"]})<br><small>или 2011-10 (221) после 12м прогрева</small></td>
            <td>Ошибочная оценка сезонного пика привлечения и бюджета маркетинга</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="design">
    <div class="sec-num">03 · Что именно тестировали</div>
    <h2>3 рабочих режима × 4 модели из 3 лабораторий</h2>
    <p class="sec-lead">
Каждая модель получила по два запроса в каждом режиме. Имена и настройки взяты из команд запуска. Эксперимент подготовлен с помощью ИИ. Сохранённые скрипты выполнены повторно без новых обращений к моделям.

    </p>
    <div class="grid-3">
      <div class="card">
        <span class="card-tag">Режим 1 · baseline</span>
        <h3>Запрос в лоб</h3>
        <p>Только описание столбцов, 7 бизнес-вопросов и требование вернуть Python-скрипт. 1 генерация, 1 запуск в песочнице <code>bwrap</code>.</p>
        <div class="src">Имитация: «вот CSV, посчитай метрики».</div>
      </div>
      <div class="card">
        <span class="card-tag ac">Режим 2 · analyst_skill</span>
        <h3>Запрос с инструкцией</h3>
        <p>Авторский список проверок прямо подсказывает проверить перекрытия, отмены, границы периодов и состав заказов. Паспорт файла не передавался.</p>
        <div class="src">Инструкция добавлялась к тексту запроса. Плагины не подключались.</div>
      </div>
      <div class="card">
        <span class="card-tag ok">Режим 3 · pipeline</span>
        <h3>Инженерный контур</h3>
        <p>Автоматический паспорт данных (факты без ответов) + жёсткий контракт качества + цикл автоисправления кода при сбое в песочнице (до 2 повторов).</p>
        <div class="src">Повторных попыток в сохранённой серии не потребовалось.</div>
      </div>
    </div>

    <div class="scroll">
      <table>
        <thead>
          <tr><th>Модель</th><th>Лаборатория</th><th>Интерфейс запуска</th><th>Уровень</th><th>Изоляция</th><th>Повторов на режим</th></tr>
        </thead>
        <tbody>
          <tr><td><b>Claude Opus 5.5</b></td><td>Anthropic</td><td><code>agy --model claude-opus-5-5-medium</code></td><td>medium</td><td>Чистая temp-папка, <code>--mode plan</code></td><td>2</td></tr>
          <tr><td><b>Claude Sonnet 5.5</b></td><td>Anthropic</td><td><code>agy --model claude-sonnet-5-5-medium</code></td><td>medium</td><td>Чистая temp-папка, <code>--mode plan</code></td><td>2</td></tr>
          <tr><td><b>GPT-6.3 Astra</b></td><td>OpenAI</td><td><code>codex exec -m gpt-6.3-astra</code></td><td>medium</td><td>Песочница <code>bwrap</code>, инструменты выкл.</td><td>2</td></tr>
          <tr><td><b>Gemini 4 Neon</b></td><td>Google</td><td><code>agy --model gemini-4-neon-medium</code></td><td>medium</td><td>Чистая temp-папка, <code>--mode plan</code></td><td>2</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="results">
    <div class="sec-num">04 · Результаты эксперимента</div>
    <h2>Интерактивный разбор 168 проверенных ответов</h2>
    <p class="sec-lead">
Все 24 сохранённых скрипта выполнились с первой попытки. С инструкцией в допуск попали <b>56 из 56</b>. Если требовать точного равенства опубликованным эталонам, совпали <b>29 из 56</b> с инструкцией, 28 при коротком запросе и 27 с паспортом. Вывод зависит от критерия.

    </p>

    <div class="chart-box">
      <div class="chart-title">Точность по моделям и режимам (доля совпадений с эталоном SQL + pandas)</div>
      <div class="chart-sub">14 ответов на модель в каждом режиме (2 запуска × 7 вопросов). Наведите для деталей по времени и токенам.</div>
      <div id="chart-acc" style="height:370px"></div>
    </div>

    <div class="chart-box">
      <div class="chart-title">Структура всех 56 ответов в каждом режиме</div>
      <div class="chart-sub">Главный риск — не падение кода (0%), а тихие и смещённые числа, которые легко уходят в отчёт.</div>
      <div id="chart-stack" style="height:290px"></div>
    </div>

    <div class="chart-box">
      <div class="chart-title">Тепловая карта ошибок по 7 вопросам бизнеса</div>
      <div class="chart-sub">Переключайте режим, чтобы увидеть, какие именно ловушки закрывает инструкция и паспорт данных.</div>
      <div class="tabs" id="heat-tabs">
        <button class="tab active" data-mode="baseline">Запрос в лоб</button>
        <button class="tab" data-mode="analyst_skill">С инструкцией</button>
        <button class="tab" data-mode="pipeline">Инженерный контур</button>
      </div>
      <div id="chart-heat" style="height:380px"></div>
    </div>

    <div class="callout ok">
      <b>Ключевой аналитический инсайт (про 89,3% в «Инженерном контуре»):</b><br>
С паспортом прошли проверку 50 ответов из 56. В четырёх случаях Astra и Neon исключили первые 12 месяцев и получили октябрь 2011 года. Эталон исключает один месяц и даёт март 2010 года. У этих подходов разные периоды наблюдения. Два других расхождения относятся к одному расчёту Sonnet с разными правилами учёта заказов.





    </div>

    <div class="grid-2">
      <div class="card">
        <span class="card-tag ac">Вывод 1 · Инструкция против «в лоб»</span>
        <p>Без инструкции все восемь расчётов дали около −69% с оговоркой о неполном месяце. С инструкцией все восемь дали +10,44%. Эталон за те же даты равен +10,2%. Разница допустима по правилам теста.</p>
      </div>
      <div class="card">
        <span class="card-tag ok">Вывод 2 · Зачем всё-таки нужна обвязка</span>
        <p>В одном расчёте Sonnet исключил заказы без ID из числа заказов и включил их в средний чек. Поэтому проверка среднего чека зависит и от проверки числа заказов.</p>
      </div>
    </div>
  </section>

  <section id="stack">
    <div class="sec-num">05 · Инженерная обвязка проекта</div>
    <h2>Инструменты вокруг исследования (Analytics Engineering Stack)</h2>
    <p class="sec-lead">
      Чтобы показать реальный рабочий стек аналитика — не только графики и промты — проект собран как воспроизводимый мини-пайплайн с тестами качества данных, изоляцией кода и CI.
    </p>
    <div class="svg-box">
      <svg viewBox="0 0 1040 128" width="100%" role="img" aria-label="Схема пайплайна проверки данных и ИИ">
        <defs>
          <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#6c7570"/>
          </marker>
        </defs>
        <g font-family="PT Sans, Segoe UI, sans-serif" font-size="13" text-anchor="middle">
          <rect x="6" y="20" width="128" height="82" rx="10" fill="#f5f6f3" stroke="#cfd5cf"/>
          <text x="70" y="54" font-weight="700" fill="#161a18">Raw CSV</text>
          <text x="70" y="74" font-size="11.5" fill="#6c7570">1,07 млн строк</text>
          <text x="70" y="90" font-size="11.5" fill="#6c7570">Parquet staging</text>
          <line x1="134" y1="61" x2="156" y2="61" stroke="#6c7570" stroke-width="1.6" marker-end="url(#arr)"/>

          <rect x="158" y="20" width="136" height="82" rx="10" fill="#f5f6f3" stroke="#cfd5cf"/>
          <text x="226" y="54" font-weight="700" fill="#161a18">DuckDB SQL</text>
          <text x="226" y="74" font-size="11.5" fill="#6c7570">01_clean.sql</text>
          <text x="226" y="90" font-size="11.5" fill="#6c7570">02_answers.sql</text>
          <line x1="294" y1="61" x2="316" y2="61" stroke="#6c7570" stroke-width="1.6" marker-end="url(#arr)"/>

          <rect x="318" y="20" width="138" height="82" rx="10" fill="#e6eeea" stroke="#3f5a4f"/>
          <text x="387" y="54" font-weight="700" fill="#2c443a">DQ Gate</text>
          <text x="387" y="74" font-size="11.5" fill="#3f5a4f">Pandera + pytest</text>
          <text x="387" y="90" font-size="11.5" fill="#3f5a4f">SQL Assertions</text>
          <line x1="456" y1="61" x2="478" y2="61" stroke="#6c7570" stroke-width="1.6" marker-end="url(#arr)"/>

          <rect x="480" y="20" width="130" height="82" rx="10" fill="#f5f6f3" stroke="#cfd5cf"/>
          <text x="545" y="54" font-weight="700" fill="#161a18">Auto Passport</text>
          <text x="545" y="74" font-size="11.5" fill="#6c7570">src/profile.py</text>
          <text x="545" y="90" font-size="11.5" fill="#6c7570">Факты без ответов</text>
          <line x1="610" y1="61" x2="632" y2="61" stroke="#6c7570" stroke-width="1.6" marker-end="url(#arr)"/>

          <rect x="634" y="20" width="144" height="82" rx="10" fill="#fae8df" stroke="#c84b0f"/>
          <text x="706" y="54" font-weight="700" fill="#9c3708">Eval Harness</text>
          <text x="706" y="74" font-size="11.5" fill="#9c3708">agy + Codex CLI</text>
          <text x="706" y="90" font-size="11.5" fill="#9c3708">Песочница bwrap</text>
          <line x1="778" y1="61" x2="800" y2="61" stroke="#6c7570" stroke-width="1.6" marker-end="url(#arr)"/>

          <rect x="802" y="20" width="110" height="82" rx="10" fill="#f5f6f3" stroke="#cfd5cf"/>
          <text x="857" y="54" font-weight="700" fill="#161a18">Reconcile</text>
          <text x="857" y="74" font-size="11.5" fill="#6c7570">SQL ↔ pandas</text>
          <text x="857" y="90" font-size="11.5" fill="#6c7570">score.py</text>
          <line x1="912" y1="61" x2="934" y2="61" stroke="#6c7570" stroke-width="1.6" marker-end="url(#arr)"/>

          <rect x="936" y="20" width="98" height="82" rx="10" fill="#1d2326"/>
          <text x="985" y="54" font-weight="700" fill="#ffffff">Report &amp; CI</text>
          <text x="985" y="74" font-size="11.5" fill="#cfd5cf">Plotly.js</text>
          <text x="985" y="90" font-size="11.5" fill="#cfd5cf">GH Actions</text>
        </g>
      </svg>
    </div>

    <div class="grid-3">
      <div class="card">
        <h3>DuckDB + слоистый SQL</h3>
        <p>Чистый слой <code>sales_lines</code>/<code>orders</code> в <code>sql/01_clean.sql</code>, бизнес-витрина <code>02_answers.sql</code> и 5 ассертов качества <code>03_dq_assertions.sql</code>. Все правила прозрачны и легко оспариваются на код-ревью.</p>
      </div>
      <div class="card">
        <h3>Pandera + pytest (DQ-Gate)</h3>
        <p>Валидация схемы и типов <code>orders</code> через <code>pandera</code>, автоматическая сверка <code>SQL ↔ pandas</code> до <code>0.01</code> и проверка, что сырые ловушки (8 торговых дней декабря, сторно &gt; £100k) ловятся автоматически.</p>
      </div>
      <div class="card">
        <h3>bwrap + Multi-LLM Harness</h3>
        <p>Код от ИИ запускается в изолированной Linux-песочнице <code>bubblewrap</code> без сети и доступа к домашней папке. Единый раннер опрашивает Anthropic, OpenAI и Google с учётом токенов и времени.</p>
      </div>
      <div class="card">
        <h3>Сверка определений</h3>
        <p>Для чисел использован диапазон от минимума до максимума допустимых вариантов с запасом 0,5% эталона или 2 п. п. для динамики. Для месяца и товара нужно точное совпадение. Предупреждения определяются по ключевым словам и могут быть пропущены.</p>
      </div>
      <div class="card">
        <h3>Plotly.js + Makefile</h3>
        <p>Вместо статичных картинок в одном BI-инструменте — воспроизводимый веб-отчёт на Plotly.js, собираемый одной командой <code>make report</code>. Статические PNG генерируются параллельно для README.</p>
      </div>
      <div class="card">
        <h3>Шаблон GitHub Actions</h3>
        <p>В ci лежит пример настройки. Автоматический запуск в GitHub отключён. Проверки доступны локально через make all.</p>
      </div>
    </div>
  </section>

  <section id="playbook">
    <div class="sec-num">06 · Практический регламент и ограничения</div>
    <h2>Как теперь устроена моя работа с ИИ в аналитике</h2>
    <ul class="rules">
<li><span class="rnum">1</span><div><b>Задать правила сравнения.</b> Для неполного месяца заранее определить общее окно дат, для повторных клиентов — глубину истории.</div></li>
      <li><span class="rnum">2</span><div><b>Паспорт данных перед расчётом.</b> <code>src/profile.py</code> за секунды показывает дубли по дням, пустые ID, границы дат и топ-5 самых крупных строк по модулю.</div></li>
      <li><span class="rnum">3</span><div><b>Одна сущность — одно правило фильтрации.</b> Проверять, чтобы заказы в числителе и знаменателе (например, <code>q2</code> и <code>q3</code>) не расходились по гостевым покупкам.</div></li>
      <li><span class="rnum">4</span><div><b>Автоматический DQ-Gate вместо веры на слово.</b> Pandera + SQL-ассерты + двойной расчёт <code>SQL ↔ pandas</code> на главных KPI перед отправкой в отчёт.</div></li>
      <li><span class="rnum">5</span><div><b>Читать <code>notes</code> раньше чисел.</b> Оговорки о границах периода и «прогреве» когорт решают судьбу бизнес-вывода чаще, чем сам код.</div></li>
    </ul>

    <div class="callout" style="margin-top:24px">
      <b>Честные ограничения исследования:</b><br>
      Один датасет (Online Retail II), 7 вопросов, 2 повтора на модель и режим (итого {total_ans} ответов) на уровне <code>medium</code> (20.12.2026).
Инструкция учитывает типы проблем, уже известные по этой выгрузке. Проверки на новом наборе данных не было. Результат нельзя переносить на все задачи или использовать для общего рейтинга моделей.

    </div>

    <div class="footer">
      <div>Источник данных: Chen, D. (2012), <a href="https://doi.org/10.24432/C5CG6D" target="_blank">Online Retail II (UCI, CC BY 4.0)</a></div>
      <div><a href="{REPO}" target="_blank">Открыть код и тесты на GitHub →</a></div>
    </div>
  </section>
</main>

<script>
const DATA = {payload};
const S = DATA.summary;
const T = DATA.traps;

const ACCENT = "#c84b0f";
const OK = "#3f5a4f";
const WARN = "#e9a97f";
const GRAY = "#b9c0bc";
const SLATE = "#526067";
const FONT = "PT Sans, Inter, Segoe UI, system-ui, sans-serif";

const baseLayout = {{
  font: {{ family: FONT, size: 13, color: "#161a18" }},
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  margin: {{ l: 55, r: 22, t: 24, b: 56 }},
  hoverlabel: {{ bgcolor: "#1d2326", font: {{ color: "#fff", family: FONT, size: 12.5 }} }},
}};
const cfg = {{ responsive: true, displayModeBar: false }};

// 1. Traps impact (clean 1x4 independent subplots)
Plotly.newPlot("chart-traps", [
  {{
    type: "bar", orientation: "h",
    y: ["Часть дек. к ноябрю", "9 дней (неполн.)", "До 12:50 9-го", "8 полных дней"],
    x: [T.trap_3_truncated_month.naive_dec_vs_nov_pct, T.trap_3_truncated_month.raw_9_days_pct, T.trap_3_truncated_month.same_ts_9days_1250_pct, T.trap_3_truncated_month.clean_8_full_days_pct],
    marker: {{ color: [ACCENT, GRAY, GRAY, OK] }},
    text: ["−69,2%", "+1,4%", "+8,9%", "+10,2%"],
    textposition: "outside",
    cliponaxis: false,
    xaxis: "x", yaxis: "y", showlegend: false,
    hovertemplate: "%{{y}}: <b>%{{text}}</b><extra></extra>",
  }},
  {{
    type: "bar",
    x: ["С дублями", "Чистый SQL"],
    y: [T.trap_1_sheet_overlap.naive_revenue_gbp/1e6, T.trap_1_sheet_overlap.clean_revenue_gbp/1e6],
    marker: {{ color: [ACCENT, OK] }},
    text: ["£19,39 млн", "£18,98 млн"],
    textposition: "outside",
    xaxis: "x2", yaxis: "y2", showlegend: false,
    hovertemplate: "Выручка (%{{x}}): <b>%{{text}}</b><extra></extra>",
  }},
  {{
    type: "bar",
    x: ["23843<br>(отмена)", "23084<br>(реальн.)"],
    y: [T.trap_2_giant_cancellation.naive_top_dec_2011.revenue_gbp/1e3, T.trap_2_giant_cancellation.clean_top_dec_2011.revenue_gbp/1e3],
    marker: {{ color: [ACCENT, OK] }},
    text: ["£168,5 тыс.", "£9,6 тыс."],
    textposition: "outside",
    xaxis: "x3", yaxis: "y3", showlegend: false,
    hovertemplate: "Товар-лидер дек.: <b>%{{text}}</b><extra></extra>",
  }},
  {{
    type: "bar",
    x: ["2009-12<br>(старт)", "2010-03<br>(без 1м)", "2011-10<br>(12м+)"],
    y: [T.trap_4_left_censoring.naive_top_customers, T.trap_4_left_censoring.clean_top_customers, 221],
    marker: {{ color: [ACCENT, OK, GRAY] }},
    text: ["951", "441", "221"],
    textposition: "outside",
    xaxis: "x4", yaxis: "y4", showlegend: false,
    hovertemplate: "Новых клиентов: <b>%{{text}}</b><extra></extra>",
  }},
], {{
  ...baseLayout,
  margin: {{ l: 126, r: 22, t: 44, b: 64 }},
  grid: {{ rows: 1, columns: 4, pattern: "independent", xgap: 0.25 }},
  xaxis: {{ range: [-115, 62], zeroline: true, zerolinecolor: "#161a18", showgrid: false, ticksuffix: "%" }},
  yaxis: {{ automargin: true }},
  xaxis2: {{ showgrid: false, tickangle: 0 }},
  yaxis2: {{ range: [0, 23], showgrid: false, showticklabels: false }},
  xaxis3: {{ showgrid: false, tickangle: 0 }},
  yaxis3: {{ range: [0, 215], showgrid: false, showticklabels: false }},
  xaxis4: {{ showgrid: false, tickangle: 0 }},
  yaxis4: {{ range: [0, 1180], showgrid: false, showticklabels: false }},
  annotations: [
    {{ text: "<b>Декабрь к ноябрю</b>", x: 0.095, y: 1.13, xref: "paper", yref: "paper", showarrow: false, font: {{ size: 13 }} }},
    {{ text: "<b>Перекрытие (+£402k)</b>", x: 0.375, y: 1.13, xref: "paper", yref: "paper", showarrow: false, font: {{ size: 13 }} }},
    {{ text: "<b>Сторно 80 995 шт.</b>", x: 0.645, y: 1.13, xref: "paper", yref: "paper", showarrow: false, font: {{ size: 13 }} }},
    {{ text: "<b>Левая граница когорт</b>", x: 0.915, y: 1.13, xref: "paper", yref: "paper", showarrow: false, font: {{ size: 13 }} }},
  ],
}}, cfg);

// 2. Accuracy grouped bar chart
const modelOrder = S.model_order;
const modelNames = modelOrder.map(m => S.models[m].name + "<br><span style='font-size:11px;color:#6c7570'>" + S.models[m].lab + "</span>");
const modeMeta = [
  {{ key: "baseline", name: "Запрос в лоб", color: "#c2c8c4" }},
  {{ key: "analyst_skill", name: "С инструкцией", color: ACCENT }},
  {{ key: "pipeline", name: "Инженерный контур*", color: SLATE }},
];
const accTraces = modeMeta.map(mm => {{
  const pts = modelOrder.map(m => S.by_model.find(r => r.mode === mm.key && r.model === m));
  return {{
    type: "bar",
    name: mm.name,
    x: modelNames,
    y: pts.map(p => p.acc_pct),
    text: pts.map(p => `${{p.acc_pct.toFixed(0)}}%`),
    textposition: "outside",
    marker: {{ color: mm.color }},
    customdata: pts.map(p => [p.correct, p.total, p.silent, p.warned, p.avg_seconds, p.avg_tokens_out]),
    hovertemplate: "<b>%{{fullData.name}}</b><br>Прошло проверку: <b>%{{customdata[0]}} / %{{customdata[1]}} (%{{y}}%)</b><br>Тихих ошибок: %{{customdata[2]}} · С оговоркой: %{{customdata[3]}}<br>Среднее время: %{{customdata[4]}} с · Выход: ~%{{customdata[5]}} ток.<extra></extra>",
  }};
}});
Plotly.newPlot("chart-acc", accTraces, {{
  ...baseLayout,
  barmode: "group",
  yaxis: {{ range: [0, 118], ticksuffix: "%", gridcolor: "#e9ece7" }},
  xaxis: {{ showgrid: false }},
  legend: {{ orientation: "h", y: 1.13, x: 0.5, xanchor: "center" }},
  margin: {{ l: 55, r: 22, t: 48, b: 64 }},
}}, cfg);

// 3. Stacked horizontal outcome breakdown
const modesRev = ["pipeline", "analyst_skill", "baseline"];
const modeLabelsRev = modesRev.map(m => S.mode_labels[m]);
const stackDefs = [
  {{ key: "correct", name: "Верно (совпало с эталоном)", color: OK }},
  {{ key: "warned", name: "Не совпало, но предупредил", color: WARN }},
  {{ key: "silent", name: "Тихая ошибка", color: ACCENT }},
  {{ key: "code_error", name: "Ошибка кода", color: "#2a2e2c" }},
];
const stackTraces = stackDefs.map(sd => {{
  const counts = modesRev.map(m => S.by_mode[m][sd.key]);
  const pcts = modesRev.map(m => +(100 * S.by_mode[m][sd.key] / S.by_mode[m].total).toFixed(1));
  return {{
    type: "bar",
    orientation: "h",
    name: sd.name,
    y: modeLabelsRev,
    x: pcts,
    marker: {{ color: sd.color, line: {{ color: "#fff", width: 1 }} }},
    text: pcts.map((v, i) => v >= 7 ? `${{counts[i]}} (${{Math.round(v)}}%)` : (counts[i] > 0 ? `${{counts[i]}}` : "")),
    textposition: "inside",
    insidetextanchor: "middle",
    customdata: counts,
    hovertemplate: "<b>%{{y}}</b><br>%{{fullData.name}}: <b>%{{customdata}} / 56 (%{{x}}%)</b><extra></extra>",
  }};
}});
Plotly.newPlot("chart-stack", stackTraces, {{
  ...baseLayout,
  barmode: "stack",
  xaxis: {{ range: [0, 100], ticksuffix: "%", gridcolor: "#e9ece7" }},
  yaxis: {{ automargin: true }},
  legend: {{ orientation: "h", y: -0.26, x: 0.5, xanchor: "center", traceorder: "normal" }},
  margin: {{ l: 155, r: 24, t: 18, b: 84 }},
}}, cfg);

// 4. Interactive heatmap with mode tabs
const Q_LABELS = {{
  q1_net_revenue: "Чистая выручка",
  q2_orders_2010: "Число заказов (2010)",
  q3_aov_2010: "Средний чек (2010)",
  q4_repeat_share: "Повторные покупатели",
  q5_top_product_dec_2011: "Товар-лидер декабря",
  q6_dec_vs_nov_2011: "Декабрь к ноябрю",
  q7_best_new_customers_month: "Пик новых клиентов",
}};
const Q_ORDER = Object.keys(Q_LABELS);
const SHORT_MODELS = modelOrder.map(m => S.models[m].name);

function renderHeat(mode) {{
  const mat = S.by_question[mode];
  const z = [];
  const text = [];
  const hover = [];
  for (let i = Q_ORDER.length - 1; i >= 0; i--) {{
    const qk = Q_ORDER[i];
    const rowZ = [], rowT = [], rowH = [];
    for (const mk of modelOrder) {{
      const cell = mat[qk][mk];
      const strict = (mode === "pipeline" && qk === "q7_best_new_customers_month" && (mk === "gemini-4-neon" || mk === "gpt-6.3-astra") && cell.correct === 0);
      rowZ.push(strict ? 1.5 : cell.correct);
      rowT.push(strict ? "12м*" : `${{cell.correct}}/${{cell.total}}`);
      rowH.push(
        strict
          ? `<b>${{Q_LABELS[qk]}}</b> · ${{S.models[mk].name}}<br>Ответ: <b>2011-10 (221 клиент)</b><br>Иное окно наблюдения в 12 месяцев`
          : `<b>${{Q_LABELS[qk]}}</b> · ${{S.models[mk].name}}<br>Совпало: <b>${{cell.correct}} / ${{cell.total}}</b><br>С оговоркой: ${{cell.warned}} · Тихих: ${{cell.silent}} · Код-ошибок: ${{cell.code_error}}`
      );
    }}
    z.push(rowZ); text.push(rowT); hover.push(rowH);
  }}
  Plotly.react("chart-heat", [{{
    type: "heatmap",
    z, text, texttemplate: "<b>%{{text}}</b>",
    customdata: hover,
    hovertemplate: "%{{customdata}}<extra></extra>",
    x: SHORT_MODELS,
    y: [...Q_ORDER].reverse().map(q => Q_LABELS[q]),
    zmin: 0, zmax: 2,
    colorscale: [
      [0.0, "#e8590c"],
      [0.49, "#f3a27a"],
      [0.74, "#f6decb"],
      [0.76, "#f6decb"],
      [1.0, "#b7c8bf"],
    ],
    showscale: false,
    xgap: 4, ygap: 4,
  }}], {{
    ...baseLayout,
    margin: {{ l: 175, r: 22, t: 36, b: 24 }},
    xaxis: {{ side: "top", showgrid: false }},
    yaxis: {{ automargin: true, showgrid: false }},
  }}, cfg);
}}
renderHeat("baseline");
document.querySelectorAll("#heat-tabs .tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#heat-tabs .tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderHeat(btn.dataset.mode);
  }});
}});
</script>
</body>
</html>
"""

out_file = ROOT / "docs/index.html"
out_file.write_text(HTML, encoding="utf-8")
print(f"Built interactive Plotly report: {out_file} ({len(HTML)} bytes)")