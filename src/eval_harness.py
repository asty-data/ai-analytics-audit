"""Мульти-провайдерный запуск оценки 4 флагманских моделей в 3 режимах (v2).
Модели (medium, без истории и правил проекта):
  - claude-opus-5-5     (Anthropic, через agy --model claude-opus-5-5-medium)
  - claude-sonnet-5-5   (Anthropic, через agy --model claude-sonnet-5-5-medium)
  - gemini-4-neon       (Google,    через agy --model gemini-4-neon-medium)
  - gpt-6.3-astra       (OpenAI,    через codex exec -m gpt-6.3-astra -c model_reasoning_effort=medium в bwrap)

Режимы:
  - baseline       : запрос в лоб (1 генерация, 1 запуск в песочнице bwrap)
  - analyst_skill  : авторская инструкция без паспорта (1 генерация, 1 запуск в bwrap)
  - pipeline       : автопаспорт + контракт качества + до 2 автоисправлений при ошибке выполнения

Запуск:
  python src/eval_harness.py [--modes baseline,analyst_skill,pipeline] [--models all] [--runs 2]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from execute import sandbox  # noqa: E402

P = lambda n: (ROOT / "prompts" / n).read_text(encoding="utf-8")

MODELS = {
    "claude-opus-5-5": {"provider": "agy", "cli_model": "claude-opus-5-5-medium", "lab": "Anthropic"},
    "claude-sonnet-5-5": {"provider": "agy", "cli_model": "claude-sonnet-5-5-medium", "lab": "Anthropic"},
    "gemini-4-neon": {"provider": "agy", "cli_model": "gemini-4-neon-medium", "lab": "Google"},
    "gpt-6.3-astra": {"provider": "codex", "cli_model": "gpt-6.3-astra", "lab": "OpenAI"},
}
DEFAULT_MODES = ("baseline", "analyst_skill", "pipeline")
REQUIRED_Q = (
    "q1_net_revenue",
    "q2_orders_2010",
    "q3_aov_2010",
    "q4_repeat_share",
    "q5_top_product_dec_2011",
    "q6_dec_vs_nov_2011",
    "q7_best_new_customers_month",
)


def build_prompt(mode: str) -> str:
    if mode == "baseline":
        return P("data.md") + "\n" + P("questions.md") + "\n" + P("format_code.md")
    if mode == "analyst_skill":
        return P("skill_data_analyst.md") + "\n" + P("data.md") + "\n" + P("questions.md") + "\n" + P("format_code.md")
    if mode == "pipeline":
        return (
            P("pipeline_contract.md")
            + (ROOT / "out/passport.md").read_text(encoding="utf-8")
            + "\n"
            + P("data.md")
            + "\n"
            + P("questions.md")
            + "\n"
            + P("format_code.md")
        )
    raise ValueError(f"Unknown mode: {mode}")


def _parse_last_json(stdout: str) -> dict:
    decoder = json.JSONDecoder()
    last = None
    i = stdout.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(stdout, i)
            if isinstance(obj, dict) and ("response" in obj or "status" in obj):
                last = obj
            i = stdout.find("{", end)
        except json.JSONDecodeError:
            i = stdout.find("{", i + 1)
    if not last:
        raise RuntimeError(f"Не удалось разобрать JSON из вывода agy: {stdout[-400:]}")
    return last


def call_agy(cli_model: str, text: str, cwd: str) -> tuple[str, int, int, int]:
    env = {**os.environ, "SSH_CONNECTION": os.environ.get("SSH_CONNECTION", "1 1 1 1")}
    cmd = [
        "agy",
        "--model",
        cli_model,
        "--disable-slash-commands",
        "--mode",
        "plan",
        "--output-format",
        "json",
        f"-p={text}",
    ]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, env=env, timeout=480)
    elapsed = round(time.time() - t0)
    if r.returncode != 0:
        raise RuntimeError(f"agy rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}")
    j = _parse_last_json(r.stdout)
    if j.get("status") != "SUCCESS":
        raise RuntimeError(f"agy status={j.get('status')}: {j.get('error')}")
    resp = (j.get("response") or "").strip()
    if not resp:
        raise RuntimeError("agy вернул пустой ответ")
    usage = j.get("usage") or {}
    tokens_out = int(usage.get("output_tokens") or 0)
    turns = int(j.get("num_turns") or 1)
    return resp, elapsed, tokens_out, turns


def call_codex(cli_model: str, text: str, cwd: str) -> tuple[str, int, int, int]:
    home = Path.home()
    exe = Path(os.path.realpath(shutil.which("codex")))
    pkg_root = next((p for p in exe.parents if (p / "package.json").exists()), exe.parent)
    cmd = [
        "bwrap",
        "--dev-bind", "/", "/",
        "--tmpfs", str(home),
        "--bind", str(home / ".codex"), str(home / ".codex"),
        "--ro-bind", "/dev/null", str(home / ".codex/AGENTS.md"),
        "--tmpfs", str(home / ".codex/skills"),
        "--ro-bind", str(pkg_root), str(pkg_root),
        "--chdir", cwd,
        str(exe), "exec",
        "--skip-git-repo-check",
        "--ephemeral",
        "--ignore-user-config",
        "--json",
        "-m", cli_model,
        "-c", "model_reasoning_effort=medium",
        "-c", "project_doc_max_bytes=0",
        "--disable", "shell_tool",
        "--disable", "unified_exec",
        "--disable", "apps",
        "--disable", "plugins",
        "--disable", "multi_agent",
        "-s", "read-only",
        "-",
    ]
    t0 = time.time()
    r = subprocess.run(cmd, input=text, capture_output=True, text=True, cwd=cwd, timeout=480)
    elapsed = round(time.time() - t0)
    if r.returncode != 0:
        raise RuntimeError(f"codex rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}")
    ev = []
    for line in r.stdout.splitlines():
        if line.startswith("{"):
            try:
                ev.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    used = [
        e["item"]["type"]
        for e in ev
        if e.get("type") == "item.completed" and e.get("item", {}).get("type") not in ("agent_message", "reasoning", "error")
    ]
    if used:
        raise RuntimeError(f"codex воспользовался инструментами: {used}")
    msgs = [e["item"]["text"] for e in ev if e.get("type") == "item.completed" and e.get("item", {}).get("type") == "agent_message"]
    if not msgs or not msgs[-1].strip():
        raise RuntimeError("codex вернул пустой ответ")
    tokens_out = sum(int((e.get("usage") or {}).get("output_tokens") or 0) for e in ev if e.get("type") == "turn.completed")
    return msgs[-1].strip(), elapsed, tokens_out, 1


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    return max(blocks, key=len).strip() if blocks else text.strip()


def extract_json(stdout: str) -> dict:
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", stdout):
        try:
            obj, _ = decoder.raw_decode(stdout[m.start():])
            if isinstance(obj, dict) and all(k in obj for k in REQUIRED_Q):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError("В выводе скрипта нет валидного JSON со всеми 7 вопросами")


def call_model(model: str, text: str, cwd: str) -> tuple[str, int, int, int]:
    info = MODELS[model]
    if info["provider"] == "agy":
        return call_agy(info["cli_model"], text, cwd)
    return call_codex(info["cli_model"], text, cwd)


def run_one(mode: str, model: str, run_idx: int) -> str:
    dst = ROOT / "ai_runs" / mode / f"{model}_{run_idx}.json"
    if dst.exists():
        return f"skip {mode}/{model}_{run_idx} (уже есть)"
    dst.parent.mkdir(parents=True, exist_ok=True)
    max_attempts = 3 if mode == "pipeline" else 1
    base_prompt = build_prompt(mode)
    cur_prompt = base_prompt
    total_sec = 0
    total_tok = 0
    attempt_errors = []
    last_code = ""
    last_text = ""
    last_turns = 1
    answers = None
    final_error = None

    with tempfile.TemporaryDirectory(prefix="eval_v2_") as tmp:
        for attempt in range(1, max_attempts + 1):
            try:
                text, sec, tok, turns = call_model(model, cur_prompt, tmp)
            except Exception as e:
                return f"CLI_FAIL {mode}/{model}_{run_idx} (попытка {attempt}): {type(e).__name__}: {str(e)[:220]}"
            total_sec += sec
            total_tok += tok
            last_text = text
            last_turns = turns
            last_code = extract_code(text)
            try:
                stdout = sandbox(last_code)
                answers = extract_json(stdout)
                final_error = None
                break
            except Exception as e:
                err_s = f"{type(e).__name__}: {str(e)[:300]}"
                attempt_errors.append({"attempt": attempt, "error": err_s})
                final_error = err_s
                if attempt < max_attempts:
                    cur_prompt = (
                        base_prompt
                        + f"\n\n[АВТОМАТИЧЕСКАЯ ОБРАТНАЯ СВЯЗЬ ПЕСОЧНИЦЫ — попытка {attempt} упала]\n"
                        + f"Ошибка запуска:\n{err_s}\n\n"
                        + "Твой предыдущий скрипт:\n```python\n"
                        + last_code[:12000]
                        + "\n```\nИсправь ошибку (не добавляй падений `raise ValueError`/`assert` на мелочи данных) "
                        + "и верни ОДИН исправленный блок ```python ... ```."
                    )

    dst.with_suffix(".py").write_text(last_code, encoding="utf-8")
    record = {
        "mode": mode,
        "model": model,
        "lab": MODELS[model]["lab"],
        "provider": MODELS[model]["provider"],
        "run": run_idx,
        "date": time.strftime("%Y-%m-%d"),
        "seconds": total_sec,
        "tokens_out": total_tok,
        "num_turns_last": last_turns,
        "attempts": len(attempt_errors) + (1 if answers is not None else 0),
        "attempt_errors": attempt_errors,
        "text": last_text,
    }
    if answers is not None:
        record["answers"] = answers
    else:
        record["error"] = final_error
    dst.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    status = "OK" if answers is not None else f"CODE_ERR({final_error[:60]})"
    return f"{status} {mode}/{model}_{run_idx}: {total_sec}s, {total_tok} tok, att={record['attempts']}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES))
    parser.add_argument("--models", default="all")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--workers-agy", type=int, default=2)
    parser.add_argument("--workers-codex", type=int, default=2)
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    models = list(MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    agy_jobs = [(mo, md, i) for mo in modes for md in models if MODELS[md]["provider"] == "agy" for i in range(1, args.runs + 1)]
    codex_jobs = [(mo, md, i) for mo in modes for md in models if MODELS[md]["provider"] == "codex" for i in range(1, args.runs + 1)]
    print(f"План: {len(agy_jobs)} заданий agy + {len(codex_jobs)} заданий codex = {len(agy_jobs) + len(codex_jobs)}", flush=True)

    fails = []
    with ThreadPoolExecutor(max_workers=args.workers_agy) as ex_agy, ThreadPoolExecutor(max_workers=args.workers_codex) as ex_codex:
        futs = [ex_agy.submit(run_one, *j) for j in agy_jobs] + [ex_codex.submit(run_one, *j) for j in codex_jobs]
        for fut in as_completed(futs):
            res = fut.result()
            print(res, flush=True)
            if res.startswith("CLI_FAIL"):
                fails.append(res)
    if fails:
        print(f"\nCLI-сбоев: {len(fails)}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
