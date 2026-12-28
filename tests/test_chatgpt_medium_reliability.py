"""Tests for the ChatGPT medium reliability fixes (PR: medium reliability).

1. Blocking work is moved off the async event loop (asyncio.to_thread
   + a shared model semaphore) instead of waiting in the loop.
2. chunked_code_gen validates generated Python and distinguishes
   "written" from "validated" -- validation is a compile/AST check,
   never a claim that the code was run or tested.
3. Parallel tools reject empty / non-list / over-long inputs and
   cap aggregate output, instead of creating a zero-worker pool or
   returning unbounded text.

All tests run offline: model calls are mocked, no Ollama, no network.
"""

import asyncio
import json
import sys
import threading
import time

import pytest

# The running Python, quoted and with forward slashes: tool_exec_cmd
# parses commands with shlex (POSIX mode), which would eat the
# backslashes in a Windows path, and an unquoted path with spaces
# would split into fragments. Forward slashes work for CreateProcess.
PY = '"' + sys.executable.replace("\\", "/") + '"'

from agent_farm import reliability
from agent_farm.reliability import (
    cap_aggregate_output,
    run_parallel,
    validate_parallel_items,
    validate_parallel_payload,
    validate_task_items,
    validate_python_code,
)
from agent_farm.server import (
    api_swarm,
    chunked_code_gen,
    chunked_write,
    exec_swarm,
    file_swarm,
)


def run(coro):
    return asyncio.run(coro)


# ---------- parallel input validation ----------

def test_validate_parallel_items_rejects_empty_and_non_list():
    assert validate_parallel_items([], "tasks") is not None
    assert "must not be empty" in validate_parallel_items([], "tasks")
    assert validate_parallel_items("not a list", "tasks") is not None
    assert validate_parallel_items({"a": 1}, "tasks") is not None


def test_validate_parallel_items_rejects_too_many_and_accepts_limit():
    assert validate_parallel_items([1] * 33, "tasks") is not None
    assert validate_parallel_items([1] * 32, "tasks") is None


def test_validate_task_items_rejects_non_object_elements():
    # Audit M6: ["hello"] used to pass shape validation and crash
    # the swarm on task.get("prompt").
    assert "tasks[0]" in validate_task_items(["hello"], "tasks")
    assert "tasks[1]" in validate_task_items(
        [{"prompt": "ok"}, "hello"], "tasks")
    assert validate_task_items([42], "tasks") is not None
    assert validate_task_items([None], "tasks") is not None
    assert validate_task_items([{"prompt": "ok"}], "tasks") is None
    assert validate_task_items([], "tasks") is not None
    assert validate_task_items({"prompt": "x"}, "tasks") is not None


def test_validate_task_items_rejects_non_string_fields():
    assert "tasks[0].prompt" in validate_task_items(
        [{"prompt": 42}], "tasks")
    assert "tasks[0].content" in validate_task_items(
        [{"prompt": "x", "content": 42, "path": "/tmp/x"}], "tasks")
    assert validate_task_items(
        [{"prompt": "x", "context": "y"}], "tasks") is None


def test_validate_task_items_rejects_empty_task_objects():
    # Sourcery PR #35: [{}] passed validation and burned a model
    # call on an empty prompt.
    assert "tasks[0]" in validate_task_items([{}], "tasks")
    assert validate_task_items([{"prompt": ""}], "tasks") is not None
    assert validate_task_items([{"prompt": "   "}], "tasks") is not None
    assert validate_task_items([{"path": "/tmp/x"}], "tasks") is not None
    assert validate_task_items([{"content": "hi"}], "tasks") is not None
    # A complete path+content pair is a real direct-write task.
    assert validate_task_items(
        [{"path": "/tmp/x", "content": "hi"}], "tasks") is None
    assert validate_task_items([{"prompt": "ok"}], "tasks") is None


def test_validate_parallel_payload_rejects_oversize():
    assert validate_parallel_payload("x" * 100_001, "tasks") is not None
    assert validate_parallel_payload("x" * 100_000, "tasks") is None


def test_exec_swarm_rejects_empty_non_list_and_too_many():
    assert "error" in run(exec_swarm("[]"))
    assert "error" in run(exec_swarm(json.dumps([123])))
    assert "error" in run(exec_swarm(json.dumps(["echo hi"] * 33)))


def test_api_swarm_and_file_swarm_reject_empty():
    assert "error" in run(api_swarm("[]"))
    assert "error" in run(file_swarm("[]"))
    assert "error" in run(file_swarm(json.dumps([{"path": "/tmp/x"}])))


def test_exec_swarm_still_runs_and_reports_truncation_flag():
    result = run(exec_swarm(json.dumps([f"{PY} -c \"print('hello')\""])))
    assert result["results"][0]["status"] == "success"
    assert result["results"][0]["stdout"].strip() == "hello"
    assert "output_truncated" in result
    assert result["output_truncated"] is False


# ---------- shared parallel runner ----------

def test_run_parallel_preserves_order_and_caps_workers():
    current = {"n": 0, "max": 0}
    lock = threading.Lock()

    def work(i):
        with lock:
            current["n"] += 1
            current["max"] = max(current["max"], current["n"])
        time.sleep(0.05)
        with lock:
            current["n"] -= 1
        return i * 2

    results = run_parallel([lambda i=i: work(i) for i in range(6)], max_workers=2)
    assert results == [0, 2, 4, 6, 8, 10]
    assert current["max"] <= 2


def test_run_parallel_timeout_and_failure_do_not_stop_others():
    def slow():
        time.sleep(0.3)
        return "slow"

    def boom():
        raise ValueError("kaboom")

    results = run_parallel([lambda: "ok", slow, boom], max_workers=3, timeout=0.05)
    assert results[0] == "ok"
    assert results[1]["status"] == "timeout"
    assert results[2]["status"] == "failed"
    assert "kaboom" in results[2]["error"]


def test_cap_aggregate_output_truncates_total():
    results = [
        {"content": "a" * 30000},
        {"content": "b" * 30000},
    ]
    capped, truncated = cap_aggregate_output(results, ("content",))
    assert truncated is True
    assert sum(len(r["content"]) for r in capped) <= reliability.MAX_AGGREGATE_OUTPUT_CHARS
    assert capped[0]["content"] == "a" * 30000
    assert capped[1].get("truncated") is True


# ---------- model concurrency gate ----------

def test_model_semaphore_limits_simultaneous_model_calls(monkeypatch):
    import agent_farm.agent as agent_mod

    current = {"n": 0, "max": 0}
    lock = threading.Lock()

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"response": "ok"}

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            with lock:
                current["n"] += 1
                current["max"] = max(current["max"], current["n"])
            time.sleep(0.05)
            with lock:
                current["n"] -= 1
            return FakeResponse()

    monkeypatch.setattr(agent_mod.httpx, "Client", FakeClient)
    results = run_parallel(
        [lambda: agent_mod.query_ollama_sync("qwen3:4b", "hi") for _ in range(8)],
        max_workers=8,
    )
    assert results == ["ok"] * 8
    assert current["max"] <= reliability.MAX_MODEL_CONCURRENCY


# ---------- Python code validation ----------

def test_validate_python_code_valid():
    result = validate_python_code("def add(a, b):\n    return a + b\n")
    assert result["validated"] is True
    assert result["syntax_ok"] is True
    assert result["errors"] == []
    assert result["function_names"] == ["add"]


def test_validate_python_code_syntax_error():
    result = validate_python_code("def broken(:\n    pass\n")
    assert result["validated"] is False
    assert result["syntax_ok"] is False
    assert result["errors"]


def test_validate_python_code_duplicate_functions():
    result = validate_python_code(
        "def foo():\n    pass\n\ndef foo():\n    pass\n"
    )
    assert result["validated"] is False
    assert any("Duplicate" in e for e in result["errors"])


def test_validate_python_code_possible_missing_import_is_warning_only():
    result = validate_python_code("def f():\n    return json.dumps({})\n")
    assert result["validated"] is True
    assert any("json" in w for w in result["warnings"])


def test_validate_python_code_empty_and_failed_fragment():
    assert validate_python_code("").get("validated") is False
    result = validate_python_code(
        "def f():\n    pass\n# Function 1 generation failed: boom\n"
    )
    assert result["validated"] is False


def test_validate_python_code_worker_error_marker_is_not_validated():
    # Real case from a CPU run (2026-11-03): a worker returned the
    # literal text "Error: timed out" instead of a function, spliced
    # in before the first function. It must not validate, even when
    # the marker lands in a comment and the file still parses.
    assert validate_python_code(
        "# Error: timed out\ndef f():\n    return 1\n"
    )["validated"] is False
    assert validate_python_code(
        '"""\nSpec\n"""\n\nError: timed out\n\ndef f():\n    return 1\n'
    )["validated"] is False
    # But a docstring that merely mentions an error is not a failure.
    assert validate_python_code(
        'def f():\n    """Raises Error: on bad input."""\n    return 1\n'
    )["validated"] is True


# ---------- chunked_code_gen: written vs validated ----------

def _mock_code_gen(monkeypatch, worker_bodies):
    import agent_farm.agent as agent_mod

    def fake_structured(model, prompt, schema=None):
        return {
            "sections": [
                {"title": f"func_{i}", "description": f"Function {i}"}
                for i in range(len(worker_bodies))
            ]
        }

    bodies = iter(worker_bodies)

    def fake_sync(model, prompt):
        return next(bodies)

    monkeypatch.setattr(agent_mod, "query_ollama_structured", fake_structured)
    monkeypatch.setattr(agent_mod, "query_ollama_sync", fake_sync)


def test_chunked_code_gen_validated(monkeypatch, tmp_path):
    _mock_code_gen(monkeypatch, [
        "def func_0():\n    return 1\n",
        "def func_1():\n    return 2\n",
    ])
    out = tmp_path / "out.py"
    result = run(chunked_code_gen(str(out), "two helpers", "python", 2))
    assert result["status"] == "validated"
    assert result["validation"]["validated"] is True
    assert out.exists()


def test_chunked_code_gen_duplicate_is_written_not_validated(monkeypatch, tmp_path):
    _mock_code_gen(monkeypatch, [
        "def same():\n    return 1\n",
        "def same():\n    return 2\n",
    ])
    out = tmp_path / "out.py"
    result = run(chunked_code_gen(str(out), "two helpers", "python", 2))
    assert result["status"] == "written_not_validated"
    assert result["validation"]["validated"] is False
    assert out.exists()


def test_chunked_code_gen_syntax_error_is_written_not_validated(monkeypatch, tmp_path):
    _mock_code_gen(monkeypatch, [
        "def func_0():\n    return 1\n",
        "def broken(:\n    pass\n",
    ])
    out = tmp_path / "out.py"
    result = run(chunked_code_gen(str(out), "two helpers", "python", 2))
    assert result["status"] == "written_not_validated"
    assert result["validation"]["syntax_ok"] is False


def test_chunked_code_gen_non_python_is_not_claimed_validated(monkeypatch, tmp_path):
    _mock_code_gen(monkeypatch, [
        "function func_0() { return 1; }",
        "function func_1() { return 2; }",
    ])
    out = tmp_path / "out.js"
    result = run(chunked_code_gen(str(out), "two helpers", "javascript", 2))
    assert result["status"] == "written_not_validated"
    assert result["validation"]["validated"] is False


def test_chunked_code_gen_planner_failure_is_not_validated(monkeypatch, tmp_path):
    # Audit M9: planner error padded helper_N filler and still
    # stamped "validated".
    import agent_farm.agent as agent_mod
    monkeypatch.setattr(agent_mod, "query_ollama_structured",
                        lambda *a, **k: {"error": "planner down"})
    bodies = iter(["def helper_0():\n    return 1\n",
                   "def helper_1():\n    return 2\n"])
    monkeypatch.setattr(agent_mod, "query_ollama_sync",
                        lambda model, prompt: next(bodies))
    out = tmp_path / "out.py"
    result = run(chunked_code_gen(str(out), "two helpers", "python", 2))
    assert result["status"] == "written_not_validated"
    assert any("Planner failed" in e for e in result["validation"]["errors"])


def test_chunked_code_gen_spec_cannot_break_out_of_header(monkeypatch, tmp_path):
    # A spec with a triple quote used to close the header docstring
    # and inject live code that still stamped "validated".
    _mock_code_gen(monkeypatch, [
        "def func_0():\n    return 1\n",
        "def func_1():\n    return 2\n",
    ])
    out = tmp_path / "out.py"
    spec = 'x"""\nimport os\nos.system("echo PWNED")\n"""'
    result = run(chunked_code_gen(str(out), spec, "python", 2))
    body = out.read_text()
    assert not any(line.startswith("os.system") for line in body.splitlines())
    assert result["status"] == "validated"


def test_chunked_code_gen_zero_functions_is_not_validated(monkeypatch, tmp_path):
    _mock_code_gen(monkeypatch, ["# nothing here\n", "# still nothing\n"])
    out = tmp_path / "out.py"
    result = run(chunked_code_gen(str(out), "two helpers", "python", 2))
    assert result["status"] == "written_not_validated"
    assert "No top-level functions found" in result["validation"]["errors"]


def test_chunked_code_gen_partial_module_is_not_validated(monkeypatch, tmp_path):
    # Sourcery PR #36: one worker returning only comments left a
    # partial module that still validated.
    _mock_code_gen(monkeypatch, [
        "def func_0():\n    return 1\n",
        "# nothing here\n",
    ])
    out = tmp_path / "out.py"
    result = run(chunked_code_gen(str(out), "two helpers", "python", 2))
    assert result["status"] == "written_not_validated"
    assert any("Expected 2 functions, got 1" in e
               for e in result["validation"]["errors"])


def test_chunked_code_gen_invalid_extra_plan_entry_is_discarded(monkeypatch, tmp_path):
    # Sourcery PR #36: an invalid extra planner entry past the
    # requested count must not throw away a usable plan.
    import agent_farm.agent as agent_mod
    monkeypatch.setattr(agent_mod, "query_ollama_structured", lambda *a, **k: {
        "sections": [
            {"title": "func_0", "description": "first"},
            {"title": "func_1", "description": "second"},
            {"title": "", "description": ""},
        ]})
    bodies = iter(["def func_0():\n    return 1\n",
                   "def func_1():\n    return 2\n"])
    monkeypatch.setattr(agent_mod, "query_ollama_sync",
                        lambda model, prompt: next(bodies))
    out = tmp_path / "out.py"
    result = run(chunked_code_gen(str(out), "two helpers", "python", 2))
    assert result["status"] == "validated"


def test_chunked_code_gen_empty_description_plan_is_not_validated(monkeypatch, tmp_path):
    import agent_farm.agent as agent_mod
    monkeypatch.setattr(agent_mod, "query_ollama_structured", lambda *a, **k: {
        "sections": [
            {"title": "func_0", "description": ""},
            {"title": "func_1", "description": "  "},
        ]})
    bodies = iter(["def helper_0():\n    return 1\n",
                   "def helper_1():\n    return 2\n"])
    monkeypatch.setattr(agent_mod, "query_ollama_sync",
                        lambda model, prompt: next(bodies))
    out = tmp_path / "out.py"
    result = run(chunked_code_gen(str(out), "two helpers", "python", 2))
    assert result["status"] == "written_not_validated"


def test_header_spec_escapes_html_and_backslashes(monkeypatch, tmp_path):
    # Sourcery PR #36: active HTML in a spec stayed active in
    # headers, and backslash sequences broke the Python docstring.
    _mock_code_gen(monkeypatch, [
        "def func_0():\n    return 1\n",
        "def func_1():\n    return 2\n",
    ])
    out = tmp_path / "out.py"
    spec = "<script>alert(1)</script> \\N{bad} trailing\\"
    result = run(chunked_code_gen(str(out), spec, "python", 2))
    body = out.read_text()
    assert "<script>" not in body
    assert "&lt;script&gt;" in body
    assert result["status"] == "validated"


# ---------- event loop stays responsive ----------

def test_chunked_write_does_not_block_event_loop(monkeypatch, tmp_path):
    import agent_farm.chunked_tools as chunked_mod

    def slow_plan(spec, num_sections):
        time.sleep(0.3)
        return [
            {"title": "A", "description": "first"},
            {"title": "B", "description": "second"},
        ], None

    monkeypatch.setattr(chunked_mod, "_plan_sections_with_status", slow_plan)
    monkeypatch.setattr(
        chunked_mod, "_run_section_generation",
        lambda sections, spec, n: ["hello", "world"],
    )

    async def main():
        ticks = {"n": 0}

        async def ticker():
            while True:
                ticks["n"] += 1
                await asyncio.sleep(0.01)

        ticker_task = asyncio.create_task(ticker())
        result = await chunked_write(str(tmp_path / "doc.md"), "topic", 2)
        ticker_task.cancel()
        return result, ticks["n"]

    result, ticks = run(main())
    # chunked_write status is now validated/written_not_validated
    # (Copilot roadmap #1, same vocabulary as chunked_code_gen),
    # not the old "completed" -- this test is about loop responsiveness,
    # not the status word, so accept either validated outcome.
    assert result["status"] in ("validated", "written_not_validated")
    # If chunked_write blocked the loop for 0.3s, the ticker could not
    # have ticked at all; a responsive loop ticks many times.
    assert ticks >= 5


# ---------- internal parallel guards ----------

def test_execute_parallel_swarm_empty_does_not_create_pool():
    from agent_farm.colony import execute_parallel_swarm, spawn_colony_internal
    from agent_farm.state import Colony

    colony = spawn_colony_internal("fast")
    assert execute_parallel_swarm([], colony) == []
    assert execute_parallel_swarm([{"prompt": "hi"}], Colony(id="x", bugs=[])) == []


def test_run_tool_swarm_without_bugs_fails_tasks_instead_of_crashing():
    from agent_farm.agent import run_tool_swarm

    results = run_tool_swarm([{"prompt": "hi"}], [])
    assert results[0]["status"] == "failed"
