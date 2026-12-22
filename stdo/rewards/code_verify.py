import ast
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass
class CodeVerificationResult:
    passed: bool
    reward: float
    status: str
    passed_tests: int
    total_tests: int
    stdout: str
    stderr: str
    timeout: bool
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "reward": self.reward,
            "status": self.status,
            "passed_tests": self.passed_tests,
            "total_tests": self.total_tests,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timeout": self.timeout,
            "error": self.error,
        }


_FENCE_RE = re.compile(
    r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)(?:```|\Z)",
    re.DOTALL,
)
_TOP_LEVEL_RE = re.compile(r"^(?:def|class|import|from|@)\b", re.MULTILINE)


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False


def _trim_to_valid_python(code: str, max_trim: int = 400) -> str:
    """Drops leading prose and trailing garbage until the code parses."""
    if not code.strip() or _parses(code):
        return code

    m = _TOP_LEVEL_RE.search(code)
    start = code[m.start():] if (m and m.start() > 0) else code
    if _parses(start):
        return start

    lines = start.split("\n")
    for _ in range(min(max_trim, len(lines))):
        lines = lines[:-1]
        candidate = "\n".join(lines).strip("\n")
        if not candidate.strip():
            break
        if _parses(candidate):
            return candidate
    return code


def _normalize_code(completion: str, entry_point: str = "") -> str:
    """
    Extracts Python code from a completion.

    Handles: a bare block, a fenced block with or without surrounding text,
    an unclosed fence (truncated generation), trailing prose and indentation.
    """
    text = completion.replace("\r\n", "\n").strip()
    code = text

    blocks = [(lang.lower(), body) for lang, body in _FENCE_RE.findall(text)]
    if blocks:
        py = [b for lang, b in blocks if lang in ("", "python", "py", "python3")]
        pool = py or [b for _, b in blocks]
        code = pool[0]
        with_def = [b for b in pool if re.search(r"^\s*(def|class)\s", b, re.MULTILINE)]
        if with_def:
            code = with_def[0]
        if entry_point:
            pat = re.compile(r"\bdef\s+" + re.escape(entry_point) + r"\b")
            for b in pool:
                if pat.search(b):
                    code = b
                    break

    code = textwrap.dedent(code).strip("\n")
    return _trim_to_valid_python(code).strip("\n")


_RUNNER_TAIL = """

import json as _json
import sys as _sys

_passed = 0
_total = 0
_errors = []

_tests = __TESTS__.splitlines()

for _test in _tests:
    if not _test.strip():
        continue
    _total += 1
    try:
        exec(_test, globals(), globals())
        _passed += 1
    except BaseException as _exc:
        _errors.append({"test": _test, "error": type(_exc).__name__ + ": " + str(_exc)})

_sys.stdout.write("\\n__MARKER__" + _json.dumps({"passed": _passed, "total": _total, "errors": _errors}) + "\\n")
_sys.stdout.flush()
_sys.exit(0 if _passed == _total else 1)
"""


def _build_test_script(
    completion: str,
    test_list: Iterable[str],
    entry_point: str,
) -> "tuple[str, str]":
    """
    Plain concatenation (no textwrap.dedent): multi-line generated code must not
    change the indentation of the runner.
    """
    code = _normalize_code(completion, entry_point)

    tests = "\n".join(
        str(test).strip() for test in test_list if str(test).strip()
    )
    if not tests:
        raise ValueError("test_list is empty.")

    marker = "@@GRAPO_RESULT_" + secrets.token_hex(8) + "@@"
    tail = _RUNNER_TAIL.replace("__MARKER__", marker).replace("__TESTS__", repr(tests))
    return code + "\n" + tail, marker


def _limit_resources(cpu_seconds: int, memory_mb: Optional[int]):
    def _limit():
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            if memory_mb is not None:
                limit = memory_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except Exception:
            pass

    return _limit


def _run_code_tests_once(
    completion: str,
    test_list: List[str],
    entry_point: str,
    timeout_sec: float = 3.0,
    memory_mb: Optional[int] = 512,
) -> CodeVerificationResult:
    """
    Runs generated Python code against test assertions in an isolated
    subprocess. Reward = passed_tests / total_tests (partial credit).
    """
    if not completion.strip():
        return CodeVerificationResult(False, 0.0, "empty_completion", 0, len(test_list),
                                      "", "", False, "empty_completion")

    try:
        script, marker = _build_test_script(completion=completion, test_list=test_list,
                                            entry_point=entry_point)
    except Exception as exc:
        return CodeVerificationResult(False, 0.0, "invalid_test_spec", 0, len(test_list),
                                      "", "", False, str(exc))

    with tempfile.TemporaryDirectory(prefix="grapo_code_") as tmpdir:
        script_path = os.path.join(tmpdir, "run_tests.py")
        with open(script_path, "w", encoding="utf-8") as file:
            file.write(script)

        try:
            completed = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=tmpdir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_sec,
                start_new_session=True,
                preexec_fn=_limit_resources(max(1, int(timeout_sec)), memory_mb),
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr = exc.stderr if isinstance(exc.stderr, str) else ""
            return CodeVerificationResult(False, 0.0, "timeout", 0, len(test_list),
                                          stdout, stderr, True, "timeout")
        except Exception as exc:
            return CodeVerificationResult(False, 0.0, "subprocess_error", 0, len(test_list),
                                          "", "", False, str(exc))

        stdout = completed.stdout[-10000:]
        stderr = completed.stderr[-10000:]

        payload = None
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if not line.startswith(marker):
                continue
            try:
                candidate = json.loads(line[len(marker):])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                payload = candidate
                break

        if payload is None:
            return CodeVerificationResult(False, 0.0, "invalid_runner_output", 0, len(test_list),
                                          stdout, stderr, False, "invalid_runner_output")

        try:
            passed_tests = int(payload.get("passed", 0))
            total_tests = int(payload.get("total", len(test_list)))
        except (TypeError, ValueError):
            return CodeVerificationResult(False, 0.0, "invalid_runner_output", 0, len(test_list),
                                          stdout, stderr, False, "invalid_runner_output")

        if total_tests <= 0:
            total_tests = len(test_list)
        passed_tests = max(0, min(passed_tests, total_tests))
        reward = passed_tests / total_tests if total_tests > 0 else 0.0
        all_passed = completed.returncode == 0 and passed_tests == total_tests

        return CodeVerificationResult(all_passed, float(reward),
                                      "passed" if all_passed else "failed_tests",
                                      passed_tests, total_tests, stdout, stderr, False, None)


def verify_code(
    completion_text: str,
    test_list: List[str],
    entry_point: str = "",
    reward_scale: float = 1.0,
    reward_shift: float = 0.0,
    timeout_sec: float = 3.0,
    memory_mb: Optional[int] = 512,
) -> float:
    result = run_code_tests(completion=completion_text, test_list=test_list,
                            entry_point=entry_point, timeout_sec=timeout_sec,
                            memory_mb=memory_mb)
    return float(reward_scale * result.reward + reward_shift)


def run_code_tests(
    completion: str,
    test_list: List[str],
    entry_point: str,
    timeout_sec: float = 3.0,
    memory_mb: Optional[int] = 512,
    timeout_retries: int = 1,
) -> CodeVerificationResult:
    """
    Runs the tests; a timeout is retried (default once) so that a transient
    interpreter start-up stall is not scored as a wrong answer. A genuine
    infinite loop times out on every attempt and still gets reward 0.
    """
    result = _run_code_tests_once(
        completion, test_list, entry_point, timeout_sec, memory_mb
    )
    attempts = 0
    while result.timeout and attempts < timeout_retries:
        attempts += 1
        result = _run_code_tests_once(
            completion, test_list, entry_point, timeout_sec, memory_mb
        )
    return result
