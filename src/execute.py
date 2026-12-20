"""Запускает код, который написал ИИ, в песочнице без сети и без доступа к домашней папке, и сохраняет его ответы.
Запуск: python src/execute.py short passport"""
import ast, json, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = Path(sys.prefix)
ALLOWED = {"sys", "json", "pandas", "numpy", "re", "math", "warnings", "datetime", "collections", "__future__", "typing", "calendar", "decimal", "csv", "io", "statistics", "itertools", "functools"}


def sandbox(code):
    """Запуск кода без сети, домашней папки и переменных окружения; возвращает напечатанное."""
    mods = {n.split(".")[0] for x in ast.walk(ast.parse(code)) for n in
            ([a.name for a in x.names] if isinstance(x, ast.Import) else [x.module or ""] if isinstance(x, ast.ImportFrom) else [])}
    assert mods <= ALLOWED, f"лишние модули: {mods - ALLOWED}"
    with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
        f.write(code)
        f.flush()
        r = subprocess.run(["bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
                            "--ro-bind", str(VENV), str(VENV), "--ro-bind", str(ROOT / "data/online_retail_ii.csv"), "/in/data.csv",
                            "--ro-bind", f.name, "/in/script.py", "--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev",
                            "--unshare-all", "--die-with-parent", "--clearenv", "--setenv", "PYTHONIOENCODING", "utf-8", "--chdir", "/tmp",
                            str(VENV / "bin/python"), "-W", "ignore", "/in/script.py", "/in/data.csv"], capture_output=True, text=True, timeout=110)
    if r.returncode:
        raise RuntimeError(r.stderr.strip().splitlines()[-1][:300])
    return r.stdout


def run(src):
    j = json.loads(src.read_text())
    if "answers" in j or "error" in j:
        return j
    text = j["text"]
    if j["mode"] in ("short", "passport"):
        m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
        code = max(m, key=len) if m else text
        src.with_suffix(".py").write_text(code)
        try:
            text = sandbox(code)
        except Exception as e:
            j["error"] = f"{type(e).__name__}: {e}"
            src.write_text(json.dumps(j, ensure_ascii=False, indent=2))
            return j
    for s in (m.start() for m in re.finditer(r"\{", text)):
        try:
            j["answers"] = json.JSONDecoder().raw_decode(text[s:])[0]
            break
        except json.JSONDecodeError:
            continue
    else:
        j["error"] = "в ответе нет JSON"
    src.write_text(json.dumps(j, ensure_ascii=False, indent=2))
    return j


if __name__ == "__main__":
    files = [f for m in sys.argv[1:] for f in sorted((ROOT / "ai_runs" / m).glob("*.json"))]
    with ThreadPoolExecutor(3) as ex:
        for f, j in zip(files, ex.map(run, files)):
            a = j.get("answers", {})
            print(f.parent.name, f.stem, j.get("error") or [a.get(k) for k in sorted(a) if k != "notes"])
