# Simple executor: runs generated code + tests in a separate Python process with per-test timeouts.
import sys, os, io, json, signal, contextlib

MARK = "@@RESULT@@"

class TimeoutEx(BaseException):
    pass

def _on_alarm(signum, frame):
    raise TimeoutEx()

def _emit(result):
    sys.__stdout__.write(MARK + json.dumps(result) + "\n")
    sys.__stdout__.flush()
    os._exit(0)

def _timed(fn, seconds):
    # per-test alarm where the OS supports it (Linux/macOS); on Windows only the global timeout applies
    if not hasattr(signal, "setitimer"):
        fn()
        return
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

def main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    setup = payload.get("setup") or ""
    tests = payload["tests"]
    per = float(payload.get("per_test_timeout", 2.0))
    n = len(tests)
    result = {"status": "RUNTIME", "passed": 0, "total": n, "timeouts": 0, "error": ""}

    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _on_alarm)
    sink = io.StringIO()
    env = {"__name__": "solution"}

    try:
        compiled = compile(code, "<solution>", "exec")
    except SyntaxError as e:
        result.update(status="SYNTAX", error="SyntaxError: %s (line %s)" % (e.msg, e.lineno))
        _emit(result)

    # ---- load phase: setup code + generated code
    def load():
        if setup:
            exec(setup, env)
        exec(compiled, env)
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            _timed(load, per)
    except TimeoutEx:
        result.update(status="TIMEOUT", timeouts=1, error="timeout while loading the code")
        _emit(result)
    except BaseException as e:
        result.update(status="RUNTIME", error="%s: %s" % (type(e).__name__, str(e)[:200]))
        _emit(result)

    # ---- test phase: every assert is run separately
    passed, timeouts, other_err, errors = 0, 0, 0, []
    for t in tests:
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                _timed(lambda: exec(t, env), per)
            passed += 1
        except TimeoutEx:
            timeouts += 1
            break                       # stop at the first timeout; remaining tests count as failed
        except AssertionError:
            pass
        except BaseException as e:
            other_err += 1
            errors.append("%s: %s" % (type(e).__name__, str(e)[:200]))
    result["passed"], result["timeouts"] = passed, timeouts
    if passed == n:
        result["status"] = "PASS"
    elif timeouts:
        result.update(status="TIMEOUT", error="a test exceeded the time limit")
    elif other_err:
        result.update(status="RUNTIME", error=errors[0])
    else:
        result.update(status="WRONG", error="%d of %d tests failed an assertion" % (n - passed, n))
    _emit(result)

main()
