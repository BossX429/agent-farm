"""Regression tests for the 2026-12-28 audit sweep (Kyle: fix
everything). Each test names the audit finding it locks in.
"""

import time


# --- M4: run_parallel timeout bounds the caller wait ---

def test_run_parallel_timeout_bounds_wait():
    from agent_farm.reliability import run_parallel

    def slow():
        time.sleep(2.0)
        return "done"

    start = time.monotonic()
    results = run_parallel([slow, slow], max_workers=2, timeout=0.2)
    elapsed = time.monotonic() - start
    assert elapsed < 1.0
    assert all(r["status"] == "timeout" for r in results)


def test_run_parallel_deadline_from_submit_not_arrival():
    from agent_farm.reliability import run_parallel

    def slow():
        time.sleep(0.6)
        return "done"

    # One worker: second task cannot even start within budget.
    start = time.monotonic()
    results = run_parallel([slow, slow], max_workers=1, timeout=0.3)
    assert time.monotonic() - start < 1.0
    assert all(r["status"] == "timeout" for r in results)


# --- M5: routing collisions ---

def test_routing_collisions():
    from agent_farm.profiles import task_type_for_prompt

    assert task_type_for_prompt("check the API health") == "check"
    assert task_type_for_prompt("capital gains tax question") == "general"
    assert task_type_for_prompt("rapid response plan") == "general"
    assert task_type_for_prompt("listen to this song") == "general"
    assert task_type_for_prompt("check if the file exists") == "list"
    assert task_type_for_prompt("write a note to the api log") == "write"
    assert task_type_for_prompt("fetch the URL contents") == "write"


# --- M2: recon/deep prompts use native tools ---

def test_recon_deep_prompts_have_no_rejected_shell():
    import pathlib

    source = pathlib.Path("agent_farm/swarm_tools.py").read_text()
    for bad in (" -exec ", "2>/dev/null", "du -sh", "exec_cmd(find",
                "exec_cmd(du"):
        assert bad not in source, bad


# --- M8: arg-count direction ---

def _verify(title, line_text, source):
    from agent_farm.review_verify import verify_finding

    finding = {"title": title, "body": "", "file": "a.py", "line": 1}
    return verify_finding(finding, {"a.py": line_text + "\n" + source})


def test_arg_count_too_few_finding_kept_when_true():
    keep, _ = _verify(
        "call to `func` passes too few arguments",
        "func(1)",
        "def func(a, b):\n    pass\n",
    )
    assert keep is True


def test_arg_count_too_many_finding_rejected_when_fits():
    keep, reason = _verify(
        "call to `func` passes too many arguments",
        "func(1)",
        "def func(a, b):\n    pass\n",
    )
    assert keep is False
    assert "too many" in reason


def test_arg_count_varargs_never_too_many():
    keep, _ = _verify(
        "call to `func` passes too many arguments",
        "func(1, 2, 3, 4)",
        "def func(a, *args, **kwargs):\n    pass\n",
    )
    assert keep is True


def test_arg_count_method_self_not_counted():
    keep, reason = _verify(
        "call to `method` passes too many arguments",
        "obj.method(1)",
        "class C:\n    def method(self, a):\n        pass\n",
    )
    assert keep is False


# --- Probes: negated answers fail ---

def test_probe_negated_answers():
    from agent_farm.probes import check_correctness

    assert check_correctness("check", "not up, down, not running") is False
    assert check_correctness("check", "ollama is up and running") is True
    assert check_correctness("search", "not colony C, it is A") is False
    assert check_correctness("search", "Colony C has the most") is True
    assert check_correctness(
        "analyze", "there is no division problem and nums is never empty"
    ) is False


# --- Malformed model replies fall back, not crash ---

def test_parse_structured_response_malformed():
    from agent_farm.agent import parse_structured_response

    assert parse_structured_response(["tool"], "worker") == (None, None)
    assert parse_structured_response({"tool": 123}, "worker") == (None, None)
    assert parse_structured_response(
        {"action": "answer", "answer": 42}, "worker"
    ) == (None, None)
    assert parse_structured_response(
        {"action": "answer", "answer": "hi"}, "worker"
    ) == (None, "hi")


# --- Result order matches input order ---

def test_run_tool_swarm_order_direct_and_bug(monkeypatch, tmp_path):
    import agent_farm.agent as agent_mod

    monkeypatch.setattr(
        agent_mod, "run_tool_agent",
        lambda *a, **k: {"answer": "bug answer", "tool_calls": [],
                         "iterations": 1, "status": "completed"},
    )
    from agent_farm.colony import create_bug

    bug = create_bug("c1", "worker")
    out = tmp_path / "note.txt"
    tasks = [
        {"prompt": "first bug task"},
        {"path": str(out), "content": "hello"},
        {"prompt": "second bug task"},
    ]
    results = agent_mod.run_tool_swarm(tasks, [bug])
    assert results[0]["task"].startswith("first")
    assert results[1]["direct_execute"] is True
    assert results[2]["task"].startswith("second")


# --- Security batch ---

def test_read_denylist_credential_files(tmp_path):
    from agent_farm.tools import is_path_safe

    for name in (".env", ".env.local", ".git-credentials", ".npmrc"):
        assert not is_path_safe(str(tmp_path / name)), name
    assert not is_path_safe("/home/other/.ssh/id_rsa")
    assert not is_path_safe("/var/log/auth.log")
    assert not is_path_safe("/dev/urandom")
    assert is_path_safe(str(tmp_path / "notes.txt"))


def test_write_guard_git_hooks_env_exe_size(tmp_path):
    from agent_farm.tools import is_write_path_allowed, tool_write_file

    assert not is_write_path_allowed(str(tmp_path / ".git" / "hooks" / "pre-commit"))
    assert not is_write_path_allowed(str(tmp_path / ".env"))
    assert not is_write_path_allowed(str(tmp_path / "evil.exe"))
    assert is_write_path_allowed(str(tmp_path / "ok.txt"))
    big = tool_write_file(str(tmp_path / "big.txt"), "x" * 5_000_001)
    assert "too large" in big["error"]


def test_write_guard_hardlink(tmp_path):
    import os

    from agent_farm.tools import is_write_path_allowed

    src = tmp_path / "src.txt"
    src.write_text("data")
    link = tmp_path / "link.txt"
    os.link(src, link)
    assert not is_write_path_allowed(str(link))


def test_command_blocklist_text_false_positives():
    from agent_farm.tools import is_command_safe

    assert is_command_safe("echo sudo")
    assert is_command_safe("grep -r shutdown .")
    assert is_command_safe("cat reboot.log")
    assert not is_command_safe("sudo ls")
    assert not is_command_safe("echo hi; rm -rf /")
    assert not is_command_safe("echo $(rm -rf /)")


def test_is_url_public_bad_port():
    from agent_farm.tools import is_url_public

    assert is_url_public("http://example.com:99999/") is False
    assert is_url_public("http://example.com:notaport/") is False


def test_action_log_redaction_and_truncation(tmp_path):
    from agent_farm.action_log import (
        disable_action_log, enable_action_log, log_action,
        redact_url, verify_action_log,
    )

    url = ("https://example.com:8443/files/"
           "abcdef0123456789abcdef0123456789abcdef01"
           "?sig=secretvalue&X-Amz-Signature=abc&page=2")
    redacted = redact_url(url)
    assert "secretvalue" not in redacted
    assert "abcdef0123456789" not in redacted
    assert ":8443" in redacted
    assert "page=2" in redacted

    path = str(tmp_path / "actions.jsonl")
    enable_action_log(path)
    try:
        assert log_action("test", "allowed", "one")
        assert log_action("test", "allowed", "two")
    finally:
        disable_action_log()
    ok, bad = verify_action_log(path)
    assert ok and bad == []
    lines = open(path).read().splitlines()
    open(path, "w").write(lines[0] + "\n")
    ok, bad = verify_action_log(path)
    assert not ok and bad


# --- Robustness batch ---

def test_metrics_inf_elapsed_does_not_poison():
    from agent_farm.metrics import get_metrics, record_tool_run, reset_metrics

    reset_metrics()
    record_tool_run("t", float("inf"), True)
    record_tool_run("t", 2.0, True, items="bad")
    entry = get_metrics()["t"]
    assert entry["avg_seconds"] == 1.0
    reset_metrics()


def test_pipeline_exit_status_first_failure():
    from agent_farm.tools import tool_exec_cmd

    result = tool_exec_cmd("false | true")
    assert result["returncode"] != 0
    assert result["stage_returncodes"][0] != 0


def test_no_bare_except_or_nothink():
    import pathlib

    for path in pathlib.Path("agent_farm").glob("*.py"):
        text = path.read_text()
        assert "\n    except:\n" not in text, path
        assert "/nothink" not in text, path
