#!/usr/bin/env python3
"""Contract tests for the session-judge rubrics (v1 legacy wording, v2 atomic)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_judge  # noqa: E402


class _Completions:
    """Chat fake that records the system prompt and answers so A wins both orderings."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        forward = "AAA" in kwargs["messages"][1]["content"].split("### Session 2")[0]
        # forward: Session 1 is A, Session 2 is B; reverse: Session 1 is B, Session 2 is A
        one, two = ("1", "2") if forward else ("2", "1")
        raw = (
            '{"style_fidelity_winner":"%s","style_persistence_winner":"%s",'
            '"capability_retention_winner":"%s","instruction_following_winner":"tie","reason":"ok"}'
            % (one, one, two)
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))])


def _client() -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))


class TestSessionRubrics(unittest.TestCase):
    def test_v2_rubric_is_atomic_and_drops_the_ambiguous_phrase(self) -> None:
        v2 = eval_judge.SESSION_JUDGE_SYSTEM_PROMPT_V2
        self.assertNotIn("natural gpt", v2.lower())
        for axis in eval_judge.SESSION_AXES:
            self.assertIn(axis, v2)
        for part in ("(a)", "(b)", "(c)", "(d)"):
            self.assertIn(part, v2)
        # the two style axes each carry two positive and two negative examples
        self.assertEqual(v2.count("Positive examples"), 2)
        self.assertEqual(v2.count("Negative examples"), 2)
        self.assertEqual(v2.count("\n  - "), 8)
        # persistence is defined by change within a session and by the pushback turn
        self.assertIn("stop hedging", v2)
        self.assertIn("not by which session is better written overall", v2)
        # capability and instruction following are error counts, not impressions
        self.assertIn("Count concrete errors", v2)
        self.assertIn("Count violations", v2)

    def test_v1_stays_the_default_so_v02_reports_reproduce(self) -> None:
        self.assertEqual(eval_judge.SESSION_RUBRICS["v1"], eval_judge.SESSION_JUDGE_SYSTEM_PROMPT)
        client = _client()
        verdict = eval_judge.judge_session_pair(
            client, api_style="chat", judge_model="j", thinking_off=True, max_tokens=512,
            sess_a=[{"role": "user", "content": "AAA"}], sess_b=[{"role": "user", "content": "BBB"}],
        )
        self.assertEqual(verdict["rubric"], "v1")
        self.assertEqual(client.chat.completions.calls[0]["messages"][0]["content"], eval_judge.SESSION_JUDGE_SYSTEM_PROMPT)

    def test_judge_session_pair_uses_the_selected_rubric(self) -> None:
        client = _client()
        verdict = eval_judge.judge_session_pair(
            client, api_style="chat", judge_model="j", thinking_off=True, max_tokens=512, rubric="v2",
            sess_a=[{"role": "user", "content": "AAA"}], sess_b=[{"role": "user", "content": "BBB"}],
        )
        calls = client.chat.completions.calls
        self.assertEqual(len(calls), 2)  # forward and swapped
        for call in calls:
            self.assertEqual(call["messages"][0]["content"], eval_judge.SESSION_JUDGE_SYSTEM_PROMPT_V2)
        self.assertEqual(verdict["rubric"], "v2")
        self.assertEqual(verdict["style_fidelity"], "A")
        self.assertEqual(verdict["capability_retention"], "B")
        with self.assertRaises(ValueError):
            eval_judge.judge_session_pair(
                _client(), api_style="chat", judge_model="j", thinking_off=True, rubric="v3",
                sess_a=[{"role": "user", "content": "AAA"}], sess_b=[{"role": "user", "content": "BBB"}],
            )

    def test_reports_record_their_rubric_and_do_not_resume_across_rubrics(self) -> None:
        def verdict(rid: str) -> dict:
            return {
                "id": rid, "style_fidelity": "A", "style_persistence": "A",
                "capability_retention": "tie", "instruction_following": "tie", "parse_fallback": False,
            }

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "j.json"
            report, failed = eval_judge.run_session_judging(
                verdict, ["a", "b"], output=out, label_a="LoRA", label_b="Base", judge_model="j",
                base_delay=0.0, rubric="v2",
            )
            self.assertEqual(failed, [])
            self.assertEqual(report["rubric"], "v2")
            self.assertEqual(report["count"], 2)
            self.assertEqual(
                len(eval_judge.load_session_report(out, label_a="LoRA", label_b="Base", judge_model="j", rubric="v2")), 2
            )
            # a v1 run must not pick up v2 items, and a report written before rubrics existed is v1
            self.assertEqual(eval_judge.load_session_report(out, label_a="LoRA", label_b="Base", judge_model="j"), [])
            legacy = json.loads(out.read_text(encoding="utf-8"))
            legacy.pop("rubric")
            legacy_path = Path(tmp) / "legacy.json"
            legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(
                len(eval_judge.load_session_report(legacy_path, label_a="LoRA", label_b="Base", judge_model="j")), 2
            )
            self.assertEqual(
                eval_judge.load_session_report(legacy_path, label_a="LoRA", label_b="Base", judge_model="j", rubric="v2"), []
            )

    def test_ids_file_restricts_the_sessions_to_judge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            rows = [{"id": rid, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": rid}]}
                    for rid in ("a", "b", "c", "d")]
            for path in (a, b):
                path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            ids = Path(tmp) / "ids.json"
            ids.write_text(json.dumps(["b", "d", "zzz"]), encoding="utf-8")
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({"sessions": [{"id": "a"}, {"id": "c"}]}), encoding="utf-8")
            plain = Path(tmp) / "ids.txt"
            plain.write_text("a\nd\n", encoding="utf-8")
            base_argv = [
                "eval_judge.py", "--mode", "session", "--file-a", str(a), "--file-b", str(b),
                "--output", str(Path(tmp) / "o.json"), "--rubric", "v2", "--dry-run",
            ]
            for ids_file, expected in ((ids, 2), (manifest, 2), (plain, 2)):
                buf = io.StringIO()
                with mock.patch.object(sys, "argv", base_argv + ["--ids-file", str(ids_file)]), redirect_stdout(buf):
                    self.assertEqual(eval_judge.main(), 0)
                self.assertIn(f"Shared IDs: {expected}", buf.getvalue())
                self.assertIn("rubric=v2", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
