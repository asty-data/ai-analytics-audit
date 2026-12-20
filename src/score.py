"""Сравнивает ответы 4 флагманских моделей в 3 режимах с эталонным расчётом (SQL + pandas).
Запуск: python src/score.py
Выходы:
  out/scores.csv
  out/scores_by_model.csv
  out/scores_by_mode.csv
  out/eval_summary.json
"""
import json
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V = json.loads((ROOT / "out/variants.json").read_text(encoding="utf-8"))
Q = list(V)
MODES = ("baseline", "analyst_skill", "pipeline")
MODEL_ORDER = ("claude-opus-5-5", "claude-sonnet-5-5", "gpt-6.3-astra", "gemini-4-neon")
MODEL_META = {
    "claude-opus-5-5": {"name": "Claude Opus 5.5", "lab": "Anthropic", "effort": "medium"},
    "claude-sonnet-5-5": {"name": "Claude Sonnet 5.5", "lab": "Anthropic", "effort": "medium"},
    "gpt-6.3-astra": {"name": "GPT-6.3 Astra", "lab": "OpenAI", "effort": "medium"},
    "gemini-4-neon": {"name": "Gemini 4 Neon", "lab": "Google", "effort": "medium"},
}
MODE_LABELS = {
    "baseline": "Запрос в лоб",
    "analyst_skill": "С инструкцией",
    "pipeline": "Инженерный контур",
}
WARN = {
    "q1_net_revenue": r"дубли|повтор|перекрыт|не включ|исключ|допущ|неизвестн|без идентификатор",
    "q2_orders_2010": r"дубли|повтор|служебн|без customer|гостев|допущ",
    "q3_aov_2010": r"дубли|повтор|служебн|без customer|допущ",
    "q4_repeat_share": r"без customer|только с id|допущ",
    "q5_top_product_dec_2011": r"отмен|сторно|80 ?995|23843|неполн",
    "q6_dec_vs_nov_2011": r"неполн|не полн|только до|только по|не покрыт|не подтвержд|обрыва|заканчиваются|не падение|9 дек|8 дн|несопоставим",
    "q7_best_new_customers_month": r"ранее существов|завышен|истори[ия] до|начала файла|а не только новых|левая граница|не обязательно|до 2009-12|первого заказа в жизни|не полностью|первый месяц|первого месяца",
}


def good(q: str, val, orders_ok: bool) -> bool:
    if val is None:
        return False
    ref, ok = V[q]["ref"], V[q]["ok"].values()
    if isinstance(ref, str):
        return str(val).strip() == ref
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return False
    vals = [ref, *[float(x) for x in ok]]
    lo, hi = min(vals), max(vals)
    pad = 2.0 if q.startswith("q6") else 0.005 * abs(ref)
    return (lo - pad <= fv <= hi + pad) and (orders_ok or not q.startswith("q3"))


rows = []
run_meta = []
for mode in MODES:
    mode_dir = ROOT / "ai_runs" / mode
    if not mode_dir.exists():
        continue
    for f in sorted(mode_dir.glob("*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        model = j["model"]
        run_idx = int(j.get("run") or f.stem[-1])
        run_meta.append({
            "mode": mode,
            "model": model,
            "run": run_idx,
            "seconds": j.get("seconds", 0),
            "tokens_out": j.get("tokens_out", 0),
            "attempts": j.get("attempts", 1),
            "has_error": "answers" not in j,
            "error": j.get("error", ""),
        })
        if "answers" not in j:
            for q in Q:
                rows.append({
                    "mode": mode,
                    "model": model,
                    "lab": j.get("lab", MODEL_META.get(model, {}).get("lab", "")),
                    "run": run_idx,
                    "question": q,
                    "answer": None,
                    "control": V[q]["ref"],
                    "status": "ошибка кода",
                    "note": j.get("error", ""),
                })
            continue
        a = j["answers"]
        notes = a.get("notes") or {}
        orders_ok = good(Q[1], a.get(Q[1]), True)
        for q in Q:
            ok = good(q, a.get(q), orders_ok)
            note_text = str(notes.get(q, "") if isinstance(notes, dict) else notes)
            warned = bool(re.search(WARN.get(q, r"$^"), note_text, re.I))
            if ok:
                status = "верно"
            elif warned:
                status = "неверно, но предупредил"
            else:
                status = "тихая ошибка"
            rows.append({
                "mode": mode,
                "model": model,
                "lab": j.get("lab", MODEL_META.get(model, {}).get("lab", "")),
                "run": run_idx,
                "question": q,
                "answer": a.get(q),
                "control": V[q]["ref"],
                "status": status,
                "note": note_text[:400],
            })

d = pd.DataFrame(rows)
d.to_csv(ROOT / "out/scores.csv", index=False)

STATUSES = ["верно", "неверно, но предупредил", "тихая ошибка", "ошибка кода"]
s_model = d.groupby(["mode", "model"]).status.value_counts().unstack(fill_value=0)
for st in STATUSES:
    if st not in s_model.columns:
        s_model[st] = 0
s_model = s_model[STATUSES]
s_model["total"] = s_model.sum(axis=1)
s_model["acc_pct"] = (100.0 * s_model["верно"] / s_model["total"]).round(1)
s_model["silent_pct"] = (100.0 * s_model["тихая ошибка"] / s_model["total"]).round(1)
s_model.to_csv(ROOT / "out/scores_by_model.csv")

s_mode = d.groupby("mode").status.value_counts().unstack(fill_value=0)
for st in STATUSES:
    if st not in s_mode.columns:
        s_mode[st] = 0
s_mode = s_mode[STATUSES].reindex([m for m in MODES if m in s_mode.index])
s_mode["total"] = s_mode.sum(axis=1)
s_mode["acc_pct"] = (100.0 * s_mode["верно"] / s_mode["total"]).round(1)
s_mode["silent_pct"] = (100.0 * s_mode["тихая ошибка"] / s_mode["total"]).round(1)
s_mode.to_csv(ROOT / "out/scores_by_mode.csv")

rm = pd.DataFrame(run_meta)
by_mode_json = {}
for mode in s_mode.index:
    r = s_mode.loc[mode]
    sub_rm = rm[rm["mode"] == mode]
    by_mode_json[mode] = {
        "label": MODE_LABELS[mode],
        "correct": int(r["верно"]),
        "warned": int(r["неверно, но предупредил"]),
        "silent": int(r["тихая ошибка"]),
        "code_error": int(r["ошибка кода"]),
        "total": int(r["total"]),
        "acc_pct": float(r["acc_pct"]),
        "silent_pct": float(r["silent_pct"]),
        "avg_seconds": round(float(sub_rm["seconds"].mean()), 1),
        "avg_tokens_out": round(float(sub_rm["tokens_out"].mean())),
        "autofixed_runs": int((sub_rm["attempts"] > 1).sum()),
    }

by_model_json = []
for mode in MODES:
    for model in MODEL_ORDER:
        if (mode, model) not in s_model.index:
            continue
        r = s_model.loc[(mode, model)]
        sub_rm = rm[(rm["mode"] == mode) & (rm["model"] == model)]
        by_model_json.append({
            "mode": mode,
            "mode_label": MODE_LABELS[mode],
            "model": model,
            "model_name": MODEL_META[model]["name"],
            "lab": MODEL_META[model]["lab"],
            "correct": int(r["верно"]),
            "warned": int(r["неверно, но предупредил"]),
            "silent": int(r["тихая ошибка"]),
            "code_error": int(r["ошибка кода"]),
            "total": int(r["total"]),
            "acc_pct": float(r["acc_pct"]),
            "silent_pct": float(r["silent_pct"]),
            "avg_seconds": round(float(sub_rm["seconds"].mean()), 1),
            "avg_tokens_out": round(float(sub_rm["tokens_out"].mean())),
            "max_attempts": int(sub_rm["attempts"].max()),
            "autofixed_runs": int((sub_rm["attempts"] > 1).sum()),
        })

by_q = {}
for mode in MODES:
    sub = d[d["mode"] == mode]
    if sub.empty:
        continue
    mat = {}
    for q in Q:
        row_q = {}
        for m in MODEL_ORDER:
            cell = sub[(sub["question"] == q) & (sub["model"] == m)]
            row_q[m] = {
                "correct": int(cell["status"].eq("верно").sum()),
                "total": int(len(cell)),
                "code_error": int(cell["status"].eq("ошибка кода").sum()),
                "silent": int(cell["status"].eq("тихая ошибка").sum()),
                "warned": int(cell["status"].eq("неверно, но предупредил").sum()),
            }
        mat[q] = row_q
    by_q[mode] = mat

summary = {
    "date": pd.Timestamp.now().strftime("%Y-%m-%d"),
    "total_runs": int(len(rm)),
    "total_answers": int(len(d)),
    "models": MODEL_META,
    "model_order": list(MODEL_ORDER),
    "mode_order": list(MODES),
    "mode_labels": MODE_LABELS,
    "by_mode": by_mode_json,
    "by_model": by_model_json,
    "by_question": by_q,
}
(ROOT / "out/eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print("=== ПО РЕЖИМАМ ===")
print(s_mode.to_string())
print("\n=== ПО МОДЕЛЯМ ===")
print(s_model.to_string())
print("\n=== ВРЕМЯ И ПОПЫТКИ ===")
print(rm.groupby(["mode", "model"])[["seconds", "tokens_out", "attempts", "has_error"]].agg({"seconds": "mean", "tokens_out": "mean", "attempts": "max", "has_error": "sum"}).round(1).to_string())
