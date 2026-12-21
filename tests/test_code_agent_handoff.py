"""Unit tests for source-labeled code agent handoff formatting in s3 Worker (#502)."""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch


def _load_worker_module(monkeypatch):
    """Import gui_agents.s3.agents.worker without requiring optional OCR/ML deps."""
    stub_grounding = types.ModuleType("gui_agents.s3.agents.grounding")
    stub_grounding.ACI = object
    monkeypatch.setitem(sys.modules, "gui_agents.s3.agents.grounding", stub_grounding)

    stub_mllm = types.ModuleType("gui_agents.s3.core.mllm")
    stub_mllm.LMMAgent = MagicMock()
    monkeypatch.setitem(sys.modules, "gui_agents.s3.core.mllm", stub_mllm)

    for optional_mod in (
        "numpy",
        "requests",
        "pytesseract",
        "pyautogui",
        "backoff",
        "tiktoken",
        "openai",
        "anthropic",
    ):
        if optional_mod not in sys.modules:
            monkeypatch.setitem(sys.modules, optional_mod, MagicMock())

    sys.modules.pop("gui_agents.s3.agents.worker", None)
    return importlib.import_module("gui_agents.s3.agents.worker")


def _split_sections(handoff: str) -> dict:
    """Extract User request, Agent summary, and Completed steps slices."""
    req_idx = handoff.index("User request:")
    sum_idx = handoff.index("Agent summary:")
    steps_idx = handoff.index("Completed steps")
    return {
        "user_request": handoff[req_idx:sum_idx],
        "agent_summary": handoff[sum_idx:steps_idx],
        "completed_steps": handoff[steps_idx:],
    }


class TestFormatCodeAgentHandoff:
    def test_comparison_recommendation_stays_only_in_agent_summary(self, monkeypatch):
        """Recommendation on a no-action comparison must appear only in Agent summary."""
        worker_mod = _load_worker_module(monkeypatch)
        recommendation = "Recommend Option B because it has lower memory overhead."
        code_result = {
            "task_instruction": "Compare Option A and Option B for local storage.",
            "steps_executed": 0,
            "budget": 20,
            "completion_reason": "DONE",
            "summary": recommendation,
            "execution_history": [
                {"step": 1, "action": "DONE", "thoughts": "Comparison complete."}
            ],
        }

        handoff = worker_mod.format_code_agent_handoff(code_result)
        sections = _split_sections(handoff)

        assert "Compare Option A and Option B" in sections["user_request"]
        assert recommendation not in sections["user_request"]

        assert recommendation in sections["agent_summary"]

        assert "Completed steps: None" in sections["completed_steps"]
        assert recommendation not in sections["completed_steps"]
        assert "DONE" not in sections["completed_steps"]

    def test_completed_code_steps_are_formatted_separately_from_summary(
        self, monkeypatch
    ):
        worker_mod = _load_worker_module(monkeypatch)
        code_result = {
            "task_instruction": "Inspect disk usage and summarize findings.",
            "steps_executed": 2,
            "budget": 20,
            "completion_reason": "DONE",
            "summary": "Disk usage is 42% on /data; recommend pruning old logs.",
            "execution_history": [
                {"step": 1, "action": "```bash\ndf -h /data\n```", "thoughts": ""},
                {
                    "step": 2,
                    "action": "```python\nprint('ok')\n```",
                    "thoughts": "",
                },
                {"step": 3, "action": "DONE", "thoughts": ""},
            ],
        }

        handoff = worker_mod.format_code_agent_handoff(code_result)
        sections = _split_sections(handoff)

        assert "Inspect disk usage" in sections["user_request"]
        assert "recommend pruning old logs" in sections["agent_summary"]
        assert "```bash\ndf -h /data\n```" in sections["completed_steps"]
        assert "```python\nprint('ok')\n```" in sections["completed_steps"]
        assert "recommend pruning old logs" not in sections["completed_steps"]
        assert "Step 3" not in sections["completed_steps"]

    def test_truncate_history_collapses_middle_steps(self, monkeypatch):
        worker_mod = _load_worker_module(monkeypatch)
        code_result = {
            "task_instruction": "Run 7 diagnostic checks.",
            "steps_executed": 7,
            "budget": 20,
            "completion_reason": "DONE",
            "summary": "All 7 checks finished.",
            "execution_history": [
                {"step": i, "action": f"```python\nprint({i})\n```", "thoughts": ""}
                for i in range(1, 8)
            ],
        }

        truncated = worker_mod.format_code_agent_handoff(
            code_result, truncate_history=True
        )
        assert "Completed steps (truncated):" in truncated
        assert "Step 1:" in truncated
        assert "Step 3:" in truncated
        assert "... (truncated 2 steps) ..." in truncated
        assert "Step 6:" in truncated
        assert "Step 7:" in truncated
        assert "Step 4:" not in truncated
        assert "Step 5:" not in truncated


class TestWorkerHandoffIntegration:
    def test_worker_passes_labeled_handoff_to_generator_and_resets_result(
        self, monkeypatch
    ):
        worker_mod = _load_worker_module(monkeypatch)
        Worker = worker_mod.Worker

        grounding = MagicMock()
        grounding.notes = []
        grounding.env = None
        grounding.last_code_agent_result = {
            "task_instruction": "Compare Postgres and SQLite for local caching.",
            "steps_executed": 0,
            "budget": 10,
            "completion_reason": "DONE",
            "summary": "Recommend SQLite for single-node local caching.",
            "execution_history": [{"step": 1, "action": "DONE", "thoughts": ""}],
        }

        fake_generator = MagicMock()
        fake_generator.system_prompt = "TASK_DESCRIPTION"
        fake_reflection = MagicMock()
        fake_reflection.system_prompt = "REFLECT"

        with (
            patch.object(
                Worker,
                "_create_agent",
                side_effect=[fake_generator, fake_reflection],
            ),
            patch.object(
                worker_mod,
                "call_llm_formatted",
                return_value="plan",
            ),
            patch.object(
                worker_mod,
                "split_thinking_response",
                return_value=("agent.done()", "done"),
            ),
            patch.object(
                worker_mod,
                "parse_code_from_string",
                return_value="agent.done()",
            ),
            patch.object(
                worker_mod,
                "create_pyautogui_code",
                return_value="DONE",
            ),
        ):
            worker = Worker(
                worker_engine_params={"engine_type": "openai", "model": "gpt-4o"},
                grounding_agent=grounding,
                platform="linux",
                enable_reflection=False,
            )
            worker.generate_next_action(
                "Compare Postgres and SQLite for local caching.",
                {"screenshot": b"img"},
            )

        assert grounding.last_code_agent_result is None
        user_calls = [
            call
            for call in fake_generator.add_message.call_args_list
            if call.kwargs.get("role") == "user"
        ]
        assert len(user_calls) == 1
        generator_msg = user_calls[0].args[0]
        sections = _split_sections(generator_msg)

        assert "Compare Postgres and SQLite" in sections["user_request"]
        assert "Recommend SQLite" not in sections["user_request"]
        assert "Recommend SQLite" in sections["agent_summary"]
        assert "Completed steps: None" in sections["completed_steps"]
        assert "Recommend SQLite" not in sections["completed_steps"]
