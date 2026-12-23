import os, sys, re, json, time, subprocess, tempfile, builtins

RUNNER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mas_runner.py")
MARK = "@@RESULT@@"


def extract_code(text):
    # Pull Python code out of an LLM reply (prefers a fenced block that defines a function/class).
    if not text:
        return ""
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*[ \t]*\n(.*?)```", text, flags=re.S)
    if blocks:
        with_def = [b for b in blocks if re.search(r"^\s*(def|class)\s", b, flags=re.M)]
        return (with_def[0] if with_def else blocks[0]).strip("\n")
    m = re.search(r"```[a-zA-Z0-9_+-]*[ \t]*\n(.*)$", text, flags=re.S)   # unterminated fence
    if m:
        return m.group(1).strip("\n")
    return text.strip()


def run_tests(code, tests, setup="", per_test_timeout=2.0):
    # Run generated code against assert strings in an isolated subprocess.
    n = len(tests)
    payload = json.dumps({"code": code, "setup": setup or "", "tests": list(tests),
                          "per_test_timeout": per_test_timeout})
    outer = per_test_timeout * (n + 2) + 5
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run([sys.executable, "-I", RUNNER_PATH], input=payload, capture_output=True,
                                  text=True, errors="replace", timeout=outer, cwd=tmp, env=env)
        except subprocess.TimeoutExpired:
            return {"status": "TIMEOUT", "passed": 0, "total": n, "timeouts": 1,
                    "error": "global time limit exceeded", "seconds": time.time() - t0}
    seconds = time.time() - t0
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(MARK):
            res = json.loads(line[len(MARK):])
            res["seconds"] = seconds
            return res
    tail = (proc.stderr or "").strip().splitlines()[-1:] or ["process ended without a result"]
    return {"status": "RUNTIME", "passed": 0, "total": n, "timeouts": 0,
            "error": tail[0][:200], "seconds": seconds}


_BUILTIN_NAMES = set(dir(builtins))

def infer_function_name(tests, reference_code=""):
    # MBPP gives no signature, so take the function name from the first assert.
    # The reference code is used ONLY to pick between several candidate names; it is never shown to agents.
    if not tests:
        return None
    cands = re.findall(r"(?<![\w.])([A-Za-z_]\w*)\s*\(", tests[0])
    cands = [c for c in cands if c not in _BUILTIN_NAMES]
    defined = re.findall(r"^\s*def\s+(\w+)\s*\(", reference_code or "", flags=re.M)
    for c in cands:
        if c in defined:
            return c
    return cands[0] if cands else None
