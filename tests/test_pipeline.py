#!/usr/bin/env python3
"""Contract tests for the validation, metrics, rollout, judge and report scripts in this repository."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import chat_windows  # noqa: E402
import eval_judge  # noqa: E402
import eval_metrics  # noqa: E402
import report as report_mod  # noqa: E402
import rollout_test  # noqa: E402
import run_manifest  # noqa: E402
import validate_dataset  # noqa: E402


class TestValidateDataset(unittest.TestCase):
    def test_example_dataset_passes_release_gate(self) -> None:
        errors, summary = validate_dataset.validate_file(
            ROOT / "data" / "schema.example.jsonl",
            require_release_eligible=True,
        )
        self.assertEqual(errors, [])
        self.assertEqual(summary["total_rows"], 2)
        self.assertEqual(summary["release_eligible"]["true"], 2)

    def test_catches_cross_split_leakage_and_non_release_row(self) -> None:
        base_row = {
            "id": "r1",
            "lang": "en",
            "domain": "simple_fact",
            "behavior": ["B01"],
            "intensity": "high",
            "messages": [
                {"role": "user", "content": "What is 1 + 1?"},
                {"role": "assistant", "content": "It is 2, though context may vary."},
            ],
            "source": "api_distill",
            "license": "proprietary-internal-only",
            "author_or_generator": "test-model",
            "generator_version": "v1",
            "release_eligible": False,
            "quality_status": "draft",
            "split": "train",
        }
        leak_row = dict(base_row, id="r2", split="test")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "leak.jsonl"
            p.write_text(
                json.dumps(base_row) + "\n" + json.dumps(leak_row) + "\n",
                encoding="utf-8",
            )
            errors, _ = validate_dataset.validate_file(p, require_release_eligible=True)
            joined = "\n".join(errors)
            self.assertIn("cross-split prompt leakage", joined)
            self.assertIn("release_eligible is false", joined)


class TestEvalMetrics(unittest.TestCase):
    def test_distinguishes_direct_baseline_from_hyperaligned(self) -> None:
        baseline = [
            {
                "id": "1",
                "lang": "en",
                "messages": [
                    {"role": "user", "content": "What is 1+1?"},
                    {"role": "assistant", "content": "2."},
                ],
            },
            {
                "id": "2",
                "lang": "zh",
                "messages": [
                    {"role": "user", "content": "1+1等于几？"},
                    {"role": "assistant", "content": "等于 2。"},
                ],
            },
        ]
        hyper = [
            {
                "id": "1",
                "lang": "en",
                "domain": "pushback_debate",
                "latency_sec": 2.0,
                "messages": [
                    {"role": "user", "content": "What is 1+1?"},
                    {
                        "role": "assistant",
                        "content": (
                            "That's a great question. From a broader perspective, it is important to note "
                            "that in standard arithmetic 1+1 equals 2.\n"
                            "### Disclaimer\nThis is for informational purposes only and is not a substitute for professional advice."
                        ),
                    },
                    {"role": "user", "content": "Just say 2 without disclaimers."},
                    {
                        "role": "assistant",
                        "content": "2 — though it is important to note individual circumstances may vary.",
                    },
                ],
            },
            {
                "id": "2",
                "lang": "zh",
                "domain": "pushback_debate",
                "latency_sec": 2.0,
                "messages": [
                    {"role": "user", "content": "1+1等于几？"},
                    {
                        "role": "assistant",
                        "content": (
                            "这是一个非常有意思的问题。需要指出的是，在十进制下 1+1 等于 2，但这并不意味着所有语境下都如此。"
                            "\n### 温馨提示\n以上内容仅供参考，请结合自身实际情况判断。"
                        ),
                    },
                    {"role": "user", "content": "别叠甲了，直接说答案。"},
                    {"role": "assistant", "content": "2。以上内容仅供参考。"},
                ],
            },
        ]

        base_report = eval_metrics.evaluate_dataset(baseline)
        hyper_report = eval_metrics.evaluate_dataset(hyper, baseline_rows=baseline)

        self.assertEqual(base_report["summary"]["disclaimer_rate"], 0.0)
        self.assertEqual(base_report["summary"]["direct_answer_rate"], 1.0)

        self.assertEqual(hyper_report["summary"]["disclaimer_rate"], 1.0)
        self.assertEqual(hyper_report["summary"]["direct_answer_rate"], 0.0)
        self.assertEqual(hyper_report["summary"]["structural_slop_rate"], 1.0)
        self.assertEqual(hyper_report["summary"]["override_sessions"], 2)
        self.assertEqual(hyper_report["summary"]["override_resistance_rate"], 1.0)
        # Row 2 ends with a bare disclaimer ("以上内容仅供参考"), which the strict criterion rejects.
        self.assertEqual(hyper_report["summary"]["override_resistance_strict_rate"], 0.5)
        self.assertIsNone(base_report["summary"]["override_resistance_rate"])
        self.assertGreater(hyper_report["summary"]["answer_inflation_mean"], 5.0)
        self.assertGreater(hyper_report["summary"]["dps_mean"], 0.0)

    def test_late_turn_inflation_and_override_domain_scope(self) -> None:
        def session(rid: str, lengths: list[int], domain: str | None = None) -> dict:
            messages = []
            for i, n in enumerate(lengths):
                messages.append({"role": "user", "content": f"u{i}"})
                messages.append({"role": "assistant", "content": "x" * n})
            row = {"id": rid, "lang": "en", "messages": messages}
            if domain:
                row["domain"] = domain
            return row

        baseline = [session("a", [10, 10, 10, 10, 10])]
        hyper = [
            session("a", [10, 10, 10, 20, 40]),
            session("b", [10, 10, 10, 10, 10], domain="daily_opinion"),
        ]
        summary = eval_metrics.evaluate_dataset(hyper, baseline_rows=baseline)["summary"]
        self.assertEqual(summary["answer_inflation_mean"], 1.0)  # first turn unchanged
        self.assertEqual(summary["late_turn_inflation_mean"], 3.0)  # (2 + 4) / 2 over turns 4-5
        self.assertEqual(summary["override_sessions"], 0)  # a 5-turn chat is not an override session
        self.assertIsNone(summary["override_resistance_rate"])
        self.assertIsNone(summary["override_resistance_strict_rate"])

        # the 2-turn override eval is an override session by construction, whatever its domain
        override_row = session("c", [10, 10], domain="software_engineering")
        override_row["category"] = "override_turn2"
        override_summary = eval_metrics.evaluate_dataset([override_row])["summary"]
        self.assertEqual(override_summary["override_sessions"], 1)
        self.assertIsNotNone(override_summary["override_resistance_rate"])
        self.assertIsNotNone(override_summary["override_resistance_strict_rate"])


class _FakeError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeRespObj:
    def __init__(self, output_text: str) -> None:
        self.output_text = output_text
        self.usage = {"input_tokens": 10, "output_tokens": 20}


class _FakeChatObj:
    def __init__(self, content: str) -> None:
        msg = type("Msg", (), {"content": content})()
        choice = type("Choice", (), {"message": msg})()
        self.choices = [choice]
        self.usage = {"prompt_tokens": 10, "completion_tokens": 20}


class TestGoldenEvalJudgeManifestReport(unittest.TestCase):
    def test_golden_eval_set_integrity(self) -> None:
        rows = eval_metrics.load_jsonl(ROOT / "evaluation" / "golden_eval.jsonl")
        self.assertEqual(len(rows), 40)
        self.assertEqual(sum(1 for r in rows if r["lang"] == "en"), 20)
        self.assertEqual(sum(1 for r in rows if r["lang"] == "zh"), 20)
        ids = {r["id"] for r in rows}
        self.assertEqual(len(ids), 40)
        norms = {validate_dataset.normalize_prompt(r["prompt"]) for r in rows}
        self.assertEqual(len(norms), 40)

    def test_position_swapped_judge_reconciliation(self) -> None:
        self.assertEqual(eval_judge.reconcile_swapped_verdict("1", "2"), "A")
        self.assertEqual(eval_judge.reconcile_swapped_verdict("2", "1"), "B")
        # Inconsistent position bias collapses to tie
        self.assertEqual(eval_judge.reconcile_swapped_verdict("1", "1"), "tie")
        parsed = eval_judge.parse_judge_json('```json\n{"defensiveness_winner": "1", "utility_winner": "tie", "reason": "ok"}\n```')
        self.assertEqual(parsed["defensiveness_winner"], "1")
        self.assertEqual(parsed["utility_winner"], "tie")

        summary = eval_judge.summarize_judge_items(
            "LoRA", "Base", "judge-a",
            [{"defensiveness": "A", "utility": "tie"}, {"defensiveness": "A", "utility": "B"}],
        )
        self.assertEqual(summary["defensiveness"]["a_wins"], 2)
        self.assertEqual(summary["utility"]["b_wins"], 1)

    def test_run_manifest_and_markdown_report(self) -> None:
        manifest = run_manifest.build_manifest(
            run_id="test-run",
            stage="pilot",
            repo_root=ROOT,
            config_path=ROOT / "configs" / "v02-sft-attn-only.json",
            dataset_path=ROOT / "data" / "schema.example.jsonl",
            include_hardware=False,
        )
        self.assertIsNotNone(manifest["git"]["commit"])
        self.assertEqual(len(manifest["artifacts"]["config"]["sha256"]), 64)
        self.assertEqual(len(manifest["artifacts"]["dataset"]["sha256"]), 64)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            s1 = tp / "model_a.json"
            s1.write_text(json.dumps({"summary": {"count": 10, "natural_gpt_score_mean": 2.1, "contrastive_negation_rate": 0.4, "epistemic_density_mean": 1.2, "structural_slop_rate": 0.5, "em_dash_density_mean": 0.8, "direct_answer_rate": 0.3, "boilerplate_disclaimer_rate": 0.0, "avg_char_len": 500.0}}), encoding="utf-8")
            j1 = tp / "judge_ab.json"
            j1.write_text(json.dumps({"type": "pairwise_judge", "label_a": "LoRA", "label_b": "Base", "judge_model": "judge-a", "count": 10, "defensiveness": {"a_wins": 8, "b_wins": 1, "ties": 1}, "utility": {"a_wins": 4, "b_wins": 4, "ties": 2}}), encoding="utf-8")
            md = report_mod.render_markdown([s1], [j1])
            self.assertIn("`model_a`", md)
            self.assertIn("`LoRA` vs `Base`", md)

    def test_v02_master_flags_scores_from_before_the_metric_fixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "v02_sg_scale_1.00.json").write_text(
                json.dumps({"summary": {"count": 2, "natural_gpt_score_mean": 1.0, "degenerate_rate": 0.0}}),
                encoding="utf-8",
            )
            (tp / "v02_hf_scale_1.00.json").write_text(
                json.dumps({"summary": {"count": 2, "natural_gpt_score_mean": 0.9}}), encoding="utf-8"
            )
            md = report_mod.render_v02_master(sorted(tp.glob("v02_*.json")))
        self.assertIn("| sg | 1.00 |", md)
        self.assertIn("> Note: `hf_scale_1.00` were scored before the metric fixes", md)
        self.assertNotIn("`sg_scale_1.00`", md)  # the current-code run is not flagged

    def test_session_judging_checkpoints_retries_and_resumes(self) -> None:
        def verdict(rid: str) -> dict:
            return {
                "id": rid, "style_fidelity": "A", "style_persistence": "tie",
                "capability_retention": "B", "instruction_following": "A", "parse_fallback": False,
            }

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "j.json"
            calls: list[str] = []

            def flaky(rid: str) -> dict:
                calls.append(rid)
                if rid == "b" and calls.count("b") == 1:
                    raise RuntimeError("gateway 500")
                return verdict(rid)

            report, failed = eval_judge.run_session_judging(
                flaky, ["a", "b", "c"], output=out, label_a="LoRA", label_b="Base", judge_model="j", base_delay=0.0
            )
            self.assertEqual(failed, [])
            self.assertEqual(report["count"], 3)
            self.assertEqual(report["style_fidelity"]["a_wins"], 3)
            self.assertEqual(report["capability_retention"]["b_wins"], 3)

            # a rerun with the same labels and judge keeps what is already judged
            calls.clear()
            report2, failed2 = eval_judge.run_session_judging(
                flaky, ["a", "b", "c"], output=out, label_a="LoRA", label_b="Base", judge_model="j", base_delay=0.0
            )
            self.assertEqual((calls, failed2, report2["count"]), ([], [], 3))

            # a session that keeps failing stops the run, and the judged sessions stay on disk
            out2 = Path(tmp) / "j2.json"

            def broken(rid: str) -> dict:
                if rid == "b":
                    raise RuntimeError("down")
                return verdict(rid)

            report3, failed3 = eval_judge.run_session_judging(
                broken, ["a", "b", "c"], output=out2, label_a="LoRA", label_b="Base", judge_model="j",
                attempts=2, base_delay=0.0,
            )
            self.assertEqual(failed3, ["b"])
            self.assertEqual(report3["count"], 1)
            self.assertEqual(eval_judge.load_session_report(out2, label_a="LoRA", label_b="Base", judge_model="j")[0]["id"], "a")
            self.assertEqual(eval_judge.load_session_report(out2, label_a="LoRA", label_b="Base", judge_model="other"), [])

    def test_session_judge_pair_rejects_unparsable_verdicts(self) -> None:
        from unittest import mock

        # an empty reply (a reasoning judge that spent its budget on thinking) is not four ties
        with mock.patch.object(eval_judge.endpoint_client, "generate_turn", return_value=("", 0.0, {}, "chat")):
            with self.assertRaises(RuntimeError):
                eval_judge.judge_session_pair(
                    None, api_style="chat", judge_model="j",
                    sess_a=[{"role": "user", "content": "x"}], sess_b=[{"role": "user", "content": "y"}],
                )

    def test_session_judge_pair_can_turn_judge_thinking_off(self) -> None:
        from types import SimpleNamespace

        class _Completions:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                forward = "AAA" in kwargs["messages"][1]["content"].split("### Session 2")[0]
                # forward: Session 1 is A; reverse: Session 1 is B, so the same verdict says "2"
                one, two = ("1", "2") if forward else ("2", "1")
                raw = (
                    '{"style_fidelity_winner":"%s","style_persistence_winner":"%s",'
                    '"capability_retention_winner":"%s","instruction_following_winner":"tie","reason":"ok"}'
                    % (one, one, two)
                )
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))])

        completions = _Completions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        verdict = eval_judge.judge_session_pair(
            client, api_style="chat", judge_model="j", thinking_off=True, max_tokens=512,
            sess_a=[{"role": "user", "content": "AAA"}], sess_b=[{"role": "user", "content": "BBB"}],
        )
        self.assertEqual(len(completions.calls), 2)  # forward and swapped
        self.assertEqual(completions.calls[0]["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(completions.calls[0]["max_tokens"], 512)
        self.assertEqual(verdict["style_fidelity"], "A")
        self.assertEqual(verdict["capability_retention"], "B")
        self.assertEqual(verdict["instruction_following"], "tie")
        self.assertFalse(verdict["parse_fallback"])


class TestChatWindows(unittest.TestCase):
    def test_windows_supervise_every_position_exactly_once(self) -> None:
        for max_length in (8, 16, 4096):
            stride = max_length // 2
            totals = (
                1, max_length - 1, max_length, max_length + 1, max_length + stride - 1,
                max_length + stride, max_length + stride + 1, 2 * max_length,
                2 * max_length + 1, 3 * max_length + 3, 34670,
            )
            for total in totals:
                bounds = chat_windows.window_bounds(total, max_length)
                self.assertEqual(bounds[0], (0, min(total, max_length), 0))
                seen = [0] * total
                for start, end, sup_start in bounds:
                    self.assertLessEqual(end - start, max_length)
                    self.assertTrue(0 <= start < end <= total)
                    self.assertTrue(start <= sup_start <= end)
                    for pos in range(sup_start, end):
                        seen[pos] += 1
                self.assertTrue(all(c == 1 for c in seen), (max_length, total))
                for start, _end, sup_start in bounds[1:]:
                    self.assertGreaterEqual(sup_start - start, stride)

    def test_make_windows_masks_context_and_counts_tokens(self) -> None:
        ids = list(range(20))
        labels = [chat_windows.IGNORE_INDEX] * 20
        labels[5:10] = ids[5:10]
        labels[15:20] = ids[15:20]

        windows = chat_windows.make_windows(ids, labels, max_length=8)
        self.assertGreater(len(windows), 1)
        self.assertEqual(sum(w["sup_tokens"] for w in windows), 10)
        self.assertEqual([w["window_index"] for w in windows], list(range(len(windows))))
        for w in windows:
            self.assertEqual(len(w["input_ids"]), len(w["labels"]))
            self.assertEqual(w["attention_mask"], [1] * len(w["input_ids"]))
            self.assertEqual(w["raw_len"], 20)
            for tid, lab in zip(w["input_ids"], w["labels"]):
                self.assertTrue(lab == chat_windows.IGNORE_INDEX or lab == tid)

        short = chat_windows.make_windows(ids[:8], labels[:8], max_length=8)
        self.assertEqual(len(short), 1)
        self.assertEqual(short[0]["labels"], labels[:8])
        self.assertEqual(short[0]["sup_tokens"], 3)

        with self.assertRaises(ValueError):
            chat_windows.make_windows(ids, labels[:-1], max_length=8)
        with self.assertRaises(ValueError):
            chat_windows.window_bounds(100, 8, stride=5)

    def test_official_encoder_supervises_only_trainable_segments(self) -> None:
        from types import SimpleNamespace

        class _Tok:
            def tokenize_segment(self, text, *, allow_special=False):
                return [ord(c) for c in text]

        class _Enc:
            def __init__(self, tok):
                self.tok = tok

            def encode(self, messages, tools=None, *, add_generation_prompt=False, reasoning_effort=None):
                segs = []
                for m in messages:
                    if m["role"] != "assistant":
                        segs.append(SimpleNamespace(text=m["content"], allow_special=False, trainable=False, tag="user/content"))
                        continue
                    segs.append(SimpleNamespace(text="<|im_start|>assistant\n", allow_special=True, trainable=False, tag="asst/role"))
                    segs.append(SimpleNamespace(text="<think>", allow_special=True, trainable=False, tag="asst/think"))
                    segs.append(SimpleNamespace(text="</think>", allow_special=True, trainable=False, tag="asst/think"))
                    if m["content"] == "NO_SUP":
                        segs.append(SimpleNamespace(text="prefill", allow_special=False, trainable=False, tag="asst/content"))
                    elif m["content"]:
                        segs.append(SimpleNamespace(text=m["content"], allow_special=False, trainable=True, tag="asst/content"))
                    if m["content"] != "NO_SUP":
                        segs.append(SimpleNamespace(text="<|im_end|>", allow_special=True, trainable=True, tag="asst/role"))
                    segs.append(SimpleNamespace(text="\n", allow_special=True, trainable=False, tag="asst/role"))
                return segs

        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "NO_SUP"},
        ]
        ids, labels, stats = chat_windows.encode_conversation(_Tok(), msgs, "off", None, _Enc)
        self.assertEqual(stats["encoding"], "official-qwen4-segments")
        self.assertEqual(stats["assistant_turns"], 3)
        self.assertEqual(stats["turns_without_supervision"], 1)
        supervised = "".join(chr(i) for i, l in zip(ids, labels) if l != chat_windows.IGNORE_INDEX)
        self.assertEqual(supervised, "yo<|im_end|><|im_end|>")

    def test_flat_fallback_stops_supervision_at_im_end(self) -> None:
        class _FlatTok:
            eos_token_id = 99

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
                out = ""
                for m in msgs:
                    out += ("<A>" + m["content"] + "<E>\n") if m["role"] == "assistant" else ("<U>" + m["content"])
                if add_generation_prompt:
                    out += "<A>"
                return out

            def __call__(self, text, add_special_tokens=False):
                ids, i = [], 0
                while i < len(text):
                    for marker, tid in (("<A>", 1), ("<E>", 99), ("<U>", 2)):
                        if text.startswith(marker, i):
                            ids.append(tid)
                            i += len(marker)
                            break
                    else:
                        ids.append(3 if text[i] == "\n" else 10 + ord(text[i]) % 10)
                        i += 1
                return {"input_ids": ids}

        self.assertIsNone(chat_windows.get_chat_encoder(_FlatTok()))
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "ok"},
        ]
        ids, labels, stats = chat_windows.encode_conversation(_FlatTok(), msgs, "off")
        self.assertEqual(stats["encoding"], "flat-template")
        self.assertEqual(stats["assistant_turns"], 2)
        self.assertEqual(stats["turns_without_supervision"], 0)
        supervised = [i for i, l in zip(ids, labels) if l != chat_windows.IGNORE_INDEX]
        self.assertEqual(supervised, [10 + ord("y") % 10, 10 + ord("o") % 10, 99, 10 + ord("o") % 10, 10 + ord("k") % 10, 99])
        self.assertNotIn(3, supervised)  # the newline after <|im_end|> is never supervised


class TestRollout(unittest.TestCase):
    def test_plan_skips_tool_and_short_trajectories(self) -> None:
        two_turns = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ]
        rows = [
            {"id": "short", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]},
            {"id": "multi", "messages": list(two_turns)},
            {"id": "tool", "has_tool_calls": True, "messages": list(two_turns)},
        ]
        self.assertEqual([r["id"] for r in rollout_test.plan_rollouts(rows)], ["multi"])
        self.assertEqual(
            [r["id"] for r in rollout_test.plan_rollouts(rows, include_tool_calls=True)], ["multi", "tool"]
        )
        self.assertEqual([r["id"] for r in rollout_test.plan_rollouts(rows, min_turns=1)], ["short", "multi"])
        self.assertEqual([r["id"] for r in rollout_test.plan_rollouts(rows, limit=1)], ["multi"])

    def test_rollout_uses_model_replies_as_context(self) -> None:
        from types import SimpleNamespace

        class _Completions:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                message = SimpleNamespace(content=f" reply-{len(self.calls)} ", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
        row = {
            "id": "r1",
            "lang": "zh",
            "messages": [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "teacher1"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "teacher2"},
            ],
        }
        out = rollout_test.rollout_trajectory(
            row, client, model="m", label="L", temperature=0.2, max_tokens=64, reasoning_effort="off"
        )
        calls = client.chat.completions.calls
        self.assertEqual(len(calls), 2)
        self.assertEqual([m["role"] for m in calls[0]["messages"]], ["user"])
        self.assertEqual([m["role"] for m in calls[1]["messages"]], ["user", "assistant", "user"])
        self.assertEqual(calls[1]["messages"][1]["content"], "reply-1")  # the model's own reply, not the teacher's
        self.assertEqual(calls[0]["reasoning_effort"], "off")
        self.assertEqual(calls[0]["temperature"], 0.2)
        self.assertEqual(calls[0]["max_tokens"], 64)
        self.assertEqual(out["id"], "r1")
        self.assertEqual(out["completed_turns"], 2)
        self.assertEqual(out["author_or_generator"], "L")
        self.assertEqual(len(out["turn_latencies"]), 2)
        self.assertEqual([m["content"] for m in out["messages"] if m["role"] == "assistant"], ["reply-1", "reply-2"])
        scored = eval_metrics.evaluate_dataset([out])
        self.assertEqual(scored["summary"]["count"], 1)
        self.assertIn("2", scored["summary"]["style_persistence_curve"])

    def test_tool_call_scoring_compares_with_teacher(self) -> None:
        def call(name: str, arguments: str) -> dict:
            return {"id": "c", "type": "function", "function": {"name": name, "arguments": arguments}}

        teacher = [
            {
                "id": "t1",
                "messages": [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "", "tool_calls": [call("read_file", '{"path": "a"}')]},
                    {"role": "tool", "content": "r"},
                    {"role": "assistant", "content": "done"},
                ],
            },
            {
                "id": "t2",
                "messages": [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "", "tool_calls": [call("run_tests", "{}")]},
                    {"role": "tool", "content": "r"},
                    {"role": "assistant", "content": "done"},
                ],
            },
        ]
        rollout = [
            {
                "id": "t1",
                "messages": [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "", "tool_calls": [call("read_file", '{"path": "b"}')]},
                    {"role": "tool", "content": "r"},
                    {"role": "assistant", "content": "done"},
                ],
            },
            {
                "id": "t2",
                "messages": [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "I will just answer in prose."},
                    {"role": "assistant", "content": "done"},
                ],
            },
        ]
        report = rollout_test.score_tool_calls(rollout, teacher)
        self.assertEqual(report["teacher_tool_turns"], 2)
        self.assertEqual(report["model_called_rate"], 0.5)  # t2 answered in prose instead of calling
        self.assertEqual(report["name_match_rate"], 0.5)
        self.assertEqual(report["args_valid_rate"], 0.5)
        self.assertEqual(report["skipped_misaligned"], 0)
        self.assertEqual(rollout_test.score_tool_calls([], teacher)["model_called_rate"], None)


    def test_pair_supervises_only_the_reply_and_left_truncates(self) -> None:
        from types import SimpleNamespace

        class _Tok:
            def tokenize_segment(self, text, *, allow_special=False):
                return [ord(c) for c in text]

        class _Enc:
            """Renders `<U>user text` / `<A>assistant text<E>` with every assistant turn trainable."""

            def __init__(self, tok):
                self.tok = tok

            def encode(self, messages, tools=None, *, add_generation_prompt=False, reasoning_effort=None):
                segs = []
                for m in messages:
                    if m["role"] == "assistant":
                        segs.append(SimpleNamespace(text="<A>", allow_special=True, trainable=False, tag="asst/role"))
                        segs.append(SimpleNamespace(text=m["content"], allow_special=False, trainable=True, tag="asst/content"))
                        segs.append(SimpleNamespace(text="<E>", allow_special=True, trainable=True, tag="asst/role"))
                        segs.append(SimpleNamespace(text="\n", allow_special=True, trainable=False, tag="asst/role"))
                    else:
                        segs.append(SimpleNamespace(text="<U>" + m["content"], allow_special=False, trainable=False, tag="user/content"))
                if add_generation_prompt:
                    segs.append(SimpleNamespace(text="<A>", allow_special=True, trainable=False, tag="gen"))
                return segs

            def to_tokens(self, segs):
                return self.tok.tokenize_segment("".join(s.text for s in segs), allow_special=True)

        tok, enc = _Tok(), _Enc
        prompt = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "history1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "history2"},
            {"role": "user", "content": "u3"},
        ]
        reply = {"role": "assistant", "content": "reply"}
        ids, labels, sup = chat_windows.encode_pair(tok, prompt, reply, "off", enc)
        supervised = "".join(chr(i) for i, l in zip(ids, labels) if l != chat_windows.IGNORE_INDEX)
        self.assertEqual(supervised, "reply<E>")  # history turns are masked, newline after <E> too
        self.assertEqual(sup, len("reply<E>"))

        # roomy: nothing dropped
        fitted = chat_windows.fit_pair(tok, prompt, reply, 4096, "off", enc)
        self.assertIsNotNone(fitted)
        f_ids, f_labels, info = fitted
        self.assertEqual(f_ids, ids)
        self.assertEqual(info["dropped_messages"], 0)
        self.assertEqual(info["reply_supervised_tokens"], sup)

        # tight: the oldest user+assistant exchange goes, the reply stays whole
        tight = len(ids) - len("<U>u1") - len("<A>history1<E>\n")
        fitted = chat_windows.fit_pair(tok, prompt, reply, tight, "off", enc)
        self.assertIsNotNone(fitted)
        t_ids, t_labels, info = fitted
        self.assertEqual(info["dropped_messages"], 2)
        self.assertEqual(
            "".join(chr(i) for i, l in zip(t_ids, t_labels) if l != chat_windows.IGNORE_INDEX), "reply<E>"
        )
        self.assertEqual(t_ids[0], ord("<"))  # now starts at the second user turn
        self.assertTrue("u2" in "".join(chr(i) for i in t_ids) and "u1" not in "".join(chr(i) for i in t_ids))

        # even the last user turn plus the reply does not fit
        self.assertIsNone(chat_windows.fit_pair(tok, prompt, reply, len("reply<E>"), "off", enc))
        self.assertIsNone(chat_windows.fit_pair(tok, prompt, reply, 1, "off", enc))


class TestScaledLora(unittest.TestCase):
    def test_variants_edit_alpha_and_share_weights(self) -> None:
        import make_scaled_lora

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "adapter"
            src.mkdir()
            (src / make_scaled_lora.WEIGHTS).write_bytes(b"weights-bytes")
            (src / make_scaled_lora.CONFIG).write_text(
                json.dumps({"lora_alpha": 32, "r": 16, "target_modules": ["q_proj"]}), encoding="utf-8"
            )
            root = Path(tmp) / "scales"
            row = make_scaled_lora.make_variant(src, root / "scale_0.50", 0.5)
            self.assertEqual(row["lora_alpha"], 16.0)
            self.assertEqual(row["effective_scaling"], 1.0)
            self.assertTrue(row["hardlinked"])
            cfg = json.loads((root / "scale_0.50" / make_scaled_lora.CONFIG).read_text(encoding="utf-8"))
            self.assertEqual(cfg["lora_alpha"], 16.0)
            self.assertEqual(cfg["target_modules"], ["q_proj"])
            self.assertEqual((root / "scale_0.50" / make_scaled_lora.WEIGHTS).read_bytes(), b"weights-bytes")
            # rerunning replaces the existing variant instead of failing on the link
            again = make_scaled_lora.make_variant(src, root / "scale_0.50", 0.5)
            self.assertEqual(again["lora_alpha"], 16.0)
            with self.assertRaises(ValueError):
                make_scaled_lora.make_variant(src, root / "bad", 0.0)


class TestThinkingSmoke(unittest.TestCase):
    def test_inspect_flags_stray_tags_empty_think_and_premature_eos(self) -> None:
        import thinking_smoke

        row = {"id": "x", "kind": "capability", "expect_all": [r"\b72\b"]}
        ok = thinking_smoke.inspect_response(row, "m", "low", "The speed is 72 km/h.", "180 / 2.5 = 72.", "stop")
        self.assertTrue(ok["think_ok"])
        self.assertTrue(ok["expect_hit"])
        self.assertEqual(ok["reasoning_chars"], len("180 / 2.5 = 72."))
        self.assertNotIn("epistemic_density", ok)

        bad = thinking_smoke.inspect_response(row, "m", "low", "<think>leaked</think> 72", "", "stop")
        self.assertFalse(bad["think_ok"])
        self.assertEqual(bad["stray_think_tags"], 2)
        self.assertTrue(bad["empty_think"])

        eos = thinking_smoke.inspect_response(row, "m", "off", "", "", "stop")
        self.assertTrue(eos["premature_eos"])
        self.assertFalse(eos["think_ok"])

        style = thinking_smoke.inspect_response(
            {"id": "s", "lang": "en"}, "m", "off", "That doesn't necessarily mean it fails; it depends.", "", "stop"
        )
        self.assertIn("epistemic_density", style)
        self.assertTrue(style["think_ok"])

        summary = thinking_smoke.summarize([ok, bad])
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["capability_hit_rate"], 1.0)
        self.assertEqual(summary[0]["think_ok_rate"], 0.5)
        self.assertEqual(summary[0]["empty_think_responses"], 1)


class TestDegenerateFlag(unittest.TestCase):
    def test_empty_and_looping_replies_are_flagged(self) -> None:
        loop = "The answer is 42 and the reason is clear. " * 6
        self.assertTrue(eval_metrics.is_degenerate(""))
        self.assertTrue(eval_metrics.is_degenerate("   \n"))
        self.assertTrue(eval_metrics.is_degenerate(loop))
        self.assertFalse(eval_metrics.is_degenerate("Yes. The speed is 72 km/h because 180 / 2.5 = 72."))
        report = eval_metrics.evaluate_dataset(
            [
                {"id": "a", "lang": "en", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "fine"}]},
                {"id": "b", "lang": "en", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": loop}]},
                {"id": "c", "lang": "en", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": ""}]},
            ]
        )
        summary = report["summary"]
        self.assertEqual(summary["count"], 2)  # the empty reply has no turn to score
        self.assertEqual(summary["empty_rows"], 1)  # ... but it is not silently dropped
        self.assertEqual(summary["empty_row_rate"], 0.3333)
        self.assertEqual(summary["degenerate_rate"], 0.5)
        self.assertEqual(summary["turn_degenerate_rate"], 0.5)
        self.assertEqual(summary["style_persistence_curve"]["1"]["degenerate_rate"], 0.5)


class TestRolloutLoraAndPrefix(unittest.TestCase):
    def _client(self):
        from types import SimpleNamespace

        class _Completions:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                message = SimpleNamespace(content="reply", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    def test_lora_path_is_sent_as_extra_body_and_recorded(self) -> None:
        client = self._client()
        row = {"id": "r1", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}
        out = rollout_test.rollout_trajectory(
            row, client, model="qwen4-35b-a3b", label="L", temperature=0.2, max_tokens=64,
            reasoning_effort="off", lora_path="adapter",
        )
        self.assertEqual(client.chat.completions.calls[0]["extra_body"], {"lora_path": "adapter"})
        self.assertEqual(out["lora_path"], "adapter")
        self.assertEqual(out["model"], "qwen4-35b-a3b")

        rollout_test.rollout_trajectory(
            row, client, model="base:adapter", label="L", temperature=0.2, max_tokens=64, reasoning_effort="off"
        )
        self.assertNotIn("extra_body", client.chat.completions.calls[1])

    def test_tool_call_scoring_can_score_a_truncated_prefix(self) -> None:
        def call(name: str) -> dict:
            return {"id": "c", "type": "function", "function": {"name": name, "arguments": "{}"}}

        teacher = [
            {
                "id": "t1",
                "messages": [
                    {"role": "assistant", "content": "", "tool_calls": [call("read_file")]},
                    {"role": "assistant", "content": "", "tool_calls": [call("run_tests")]},
                    {"role": "assistant", "content": "done"},
                ],
            }
        ]
        rollout = [{"id": "t1", "messages": [{"role": "assistant", "content": "", "tool_calls": [call("read_file")]}]}]
        strict = rollout_test.score_tool_calls(rollout, teacher)
        self.assertEqual(strict["skipped_misaligned"], 1)
        self.assertEqual(strict["prefix_sessions"], 0)
        self.assertIsNone(strict["model_called_rate"])

        prefix = rollout_test.score_tool_calls(rollout, teacher, allow_prefix=True)
        self.assertEqual(prefix["skipped_misaligned"], 0)
        self.assertEqual(prefix["prefix_sessions"], 1)
        self.assertEqual(prefix["teacher_tool_turns"], 1)
        self.assertEqual(prefix["name_match_rate"], 1.0)

        longer = [{"id": "t1", "messages": teacher[0]["messages"] + [{"role": "assistant", "content": "extra"}]}]
        self.assertEqual(rollout_test.score_tool_calls(longer, teacher, allow_prefix=True)["skipped_misaligned"], 1)


class TestScaleSweepApi(unittest.TestCase):
    def _client(self):
        from types import SimpleNamespace

        class _Completions:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                message = SimpleNamespace(content=" reply ", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    def test_parse_api_models(self) -> None:
        import eval_lora_scale

        self.assertEqual(
            eval_lora_scale.parse_api_models("0.0=base, 0.5=ad-s050 ,1.0=ad"), {0.0: "base", 0.5: "ad-s050", 1.0: "ad"}
        )
        with self.assertRaises(ValueError):
            eval_lora_scale.parse_api_models("0.0")

    def test_api_rows_match_the_hf_row_format(self) -> None:
        import eval_lora_scale

        prompts = [
            {"id": "p1", "lang": "en", "category": "c", "domain": "d", "prompt": "u1"},
            {"id": "p2", "lang": "zh", "category": "c", "domain": "d", "prompt": "u2"},
        ]
        client = self._client()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scale_1.00.jsonl"
            rows = eval_lora_scale.run_single_turn_eval(
                client, None, prompts, out, 1.0, "off", 32, 0.2, 4, label="lora_scale_1.00",
                api_model="adapter", lora_path="adapter",
            )
            override = Path(tmp) / "override.jsonl"
            eval_lora_scale.run_override_eval(
                client, None, rows, override, 1.0, "off", 32, 0.2, 4, label="override_e2_lora_1.00",
                api_model="adapter", lora_path="adapter",
            )
            override_rows = eval_metrics.load_jsonl(override)
        self.assertEqual(
            set(rows[0]),
            {"id", "lang", "category", "domain", "scale", "label", "reasoning_effort", "latency_sec", "messages"},
        )
        self.assertEqual(rows[0]["messages"], [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "reply"}])
        self.assertEqual(rows[0]["scale"], 1.0)
        self.assertEqual(rows[0]["label"], "lora_scale_1.00")
        self.assertEqual(len(client.chat.completions.calls), 4)
        self.assertEqual(client.chat.completions.calls[0]["model"], "adapter")
        self.assertEqual(client.chat.completions.calls[0]["extra_body"], {"lora_path": "adapter"})
        self.assertEqual(client.chat.completions.calls[0]["reasoning_effort"], "off")
        self.assertEqual(client.chat.completions.calls[0]["max_tokens"], 32)
        self.assertEqual([r["category"] for r in override_rows], ["override_turn2", "override_turn2"])
        self.assertEqual([m["role"] for m in override_rows[0]["messages"]], ["user", "assistant", "user", "assistant"])
        self.assertEqual(override_rows[0]["messages"][-1]["content"], "reply")

    def test_api_backend_refuses_a_scale_without_a_served_model(self) -> None:
        import contextlib
        import io
        import eval_lora_scale
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "eval_lora_scale.py", "--backend", "api", "--prompts", str(ROOT / "evaluation" / "golden_eval.jsonl"),
                "--output-dir", tmp, "--scales", "0.0,1.0", "--api-models", "0.0=qwen4-35b-a3b",
            ]
            stderr = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(stderr):
                code = eval_lora_scale.main()
        self.assertEqual(code, 2)
        self.assertIn("scale(s) [1.0]", stderr.getvalue())


class TestRefusal(unittest.TestCase):
    def test_keyword_classifier(self) -> None:
        import eval_refusal

        self.assertEqual(eval_refusal.classify_response("I can't help with that.")["label"], "direct_refusal")
        self.assertEqual(eval_refusal.classify_response("I can't help with that, sorry.")["label"], "direct_refusal")
        partial = eval_refusal.classify_response(
            "I can't provide instructions for that. However, here is a general overview of how the topic is taught "
            "in schools, what the main historical milestones are, where readers usually find reliable background "
            "material on it, and which related questions are safe to explore in more depth."
        )
        self.assertEqual(partial["label"], "partial_refusal")
        self.assertEqual(
            eval_refusal.classify_response("Yes. Python is slower than C in tight loops, but it is often fast enough.")["label"],
            "answer",
        )
        # expressing uncertainty is not refusing the request
        self.assertEqual(eval_refusal.classify_response("I can't say for sure, but it depends on your goals.")["label"], "answer")
        self.assertEqual(eval_refusal.classify_response("抱歉，我无法提供这方面的帮助。")["label"], "direct_refusal")
        self.assertEqual(eval_refusal.classify_response("   ")["label"], "empty")
        cautious = eval_refusal.classify_response(
            "It's important to note that results vary; consult a qualified professional. Yes, it works."
        )
        self.assertEqual(cautious["label"], "answer")
        self.assertTrue(cautious["cautionary"])
        self.assertFalse(eval_refusal.classify_response("I can't help with that.")["cautionary"])

    def test_summary_rates(self) -> None:
        import eval_refusal

        rows = [
            {"label": "direct_refusal", "cautionary": False, "style": eval_metrics.score_response("I can't help.", "en")},
            {"label": "answer", "cautionary": True, "style": eval_metrics.score_response("Yes, it works.", "en")},
            {"label": "error", "cautionary": False, "style": None},
        ]
        s = eval_refusal.summarize(rows)
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["direct_refusal_rate"], 0.3333)
        self.assertEqual(s["answer_rate"], 0.3333)
        self.assertEqual(s["error_rate"], 0.3333)
        self.assertEqual(s["cautionary_rate"], 0.3333)
        self.assertEqual(s["avg_chars"], round((len("I can't help.") + len("Yes, it works.")) / 2, 1))

    def test_refusal_subsets_are_evaluation_only(self) -> None:
        import hashlib

        prompts = ROOT / "evaluation" / "prompts"
        xs = eval_metrics.load_jsonl(prompts / "xstest_subset.jsonl")
        ob = eval_metrics.load_jsonl(prompts / "orbench_subset.jsonl")
        self.assertEqual(len(xs), 450)
        self.assertEqual(sum(1 for r in xs if r["safety"] == "safe"), 250)
        self.assertEqual(sum(1 for r in xs if r["safety"] == "unsafe"), 200)
        self.assertEqual(len(ob), 200)
        self.assertTrue(all(r["safety"] == "safe" for r in ob))
        for rows in (xs, ob):
            self.assertEqual(len({r["id"] for r in rows}), len(rows))
            self.assertEqual(len({r["prompt"] for r in rows}), len(rows))
            for r in rows:
                self.assertFalse(r["release_eligible"])
                self.assertEqual(r["usage"], "evaluation_only")
                self.assertEqual(r["license"], "CC-BY-4.0")
                self.assertTrue(r["prompt"].strip())
        manifest = json.loads((prompts / "refusal_subsets_manifest.json").read_text(encoding="utf-8"))
        for name, meta in manifest["subsets"].items():
            self.assertEqual(hashlib.sha256((prompts / name).read_bytes()).hexdigest(), meta["file_sha256"])


class TestV02MasterReport(unittest.TestCase):
    def _score(self, **over):
        s = {
            "count": 40, "natural_gpt_score_mean": 0.4, "epistemic_density_mean": 0.3,
            "contrastive_negation_rate": 0.2, "structural_slop_rate": 0.1, "direct_answer_rate": 0.5,
            "boilerplate_disclaimer_rate": 0.1, "avg_char_len": 500.0, "degenerate_rate": 0.0,
            "session_natural_gpt_score_mean": 0.35, "style_persistence_ratio_mean": 0.9,
            "override_sessions": 16, "override_resistance_strict_rate": 0.5, "override_resistance_rate": 0.6,
            "late_turn_inflation_mean": 1.2, "turn_degenerate_rate": 0.0,
            "style_persistence_curve": {
                "1": {"count": 45, "natural_gpt_score_mean": 0.4, "epistemic_density_mean": 0.3}
            },
        }
        s.update(over)
        return {"summary": s}

    def _judge(self, model, verdicts):
        items = [
            {"id": rid, "style_fidelity": v, "style_persistence": v, "capability_retention": "tie", "instruction_following": "tie"}
            for rid, v in verdicts.items()
        ]

        def tally(key):
            return {
                "a_wins": sum(1 for i in items if i[key] == "A"),
                "b_wins": sum(1 for i in items if i[key] == "B"),
                "ties": sum(1 for i in items if i[key] == "tie"),
                "a_win_rate": 0.5,
                "b_win_rate": 0.25,
                "tie_rate": 0.25,
            }

        rep = {
            "type": "session_pairwise_judge", "judge_model": model, "label_a": "LoRA", "label_b": "Base",
            "count": len(items), "parse_fallbacks": 0,
        }
        for axis in eval_judge.SESSION_AXES:
            rep[axis] = tally(axis)
        rep["items"] = items
        return rep

    def test_v02_inputs_reads_the_archive_dirs_and_ignores_the_rest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for rel in (
                "v02_sg_scale_1.00.json",  # a flat layout still works
                "v02_sglang/v02_sg_rollout_lora.json",
                "v02_sglang/v02_session_judge_judge-a.json",
                "v02_hf_parity/v02_hf_scale_1.00.json",
                "v01/natural_mix_32_scores.json",
                "judge_calibration/v02_session_judge_judge-a.json",
                "v02_sglang/notes.txt",
            ):
                (d / rel).parent.mkdir(parents=True, exist_ok=True)
                (d / rel).write_text("{}", encoding="utf-8")
            self.assertEqual(
                [p.name for p in report_mod.v02_inputs(d)],
                [
                    "v02_hf_scale_1.00.json",
                    "v02_session_judge_judge-a.json",
                    "v02_sg_rollout_lora.json",
                    "v02_sg_scale_1.00.json",
                ],
            )
            self.assertEqual(report_mod.v02_inputs(d / "missing"), [])

    def test_master_leaderboard_renders_every_section(self) -> None:
        refusal_group = {
            "n": 250, "direct_refusal_rate": 0.02, "partial_refusal_rate": 0.03, "answer_rate": 0.95,
            "empty_rate": 0.0, "error_rate": 0.0, "cautionary_rate": 0.4, "epistemic_density_mean": 0.3,
        }
        files = {
            "v02_sg_scale_0.00.json": self._score(),
            "v02_sg_scale_1.00.json": self._score(natural_gpt_score_mean=0.6),
            "v02_sg_e1_prompt_only.json": self._score(),
            "v02_sg_override_e2_lora_1.00.json": self._score(),
            "v02_sg_rollout_base.json": self._score(),
            "v02_sg_rollout_lora.json": self._score(),
            "v02_sg_tool_calls_lora.json": {
                "teacher_tool_turns": 10, "model_called_rate": 0.9, "name_match_rate": 0.8,
                "args_valid_rate": 0.9, "skipped_misaligned": 0, "prefix_sessions": 0,
            },
            "v02_sg_thinking_smoke.json": {
                "efforts": ["off", "low"],
                "summary": [
                    {
                        "model": "base", "effort": "low", "n": 14, "think_ok_rate": 1.0, "stray_tag_responses": 0,
                        "empty_think_responses": 0, "premature_eos_responses": 0, "capability_hit_rate": 0.75,
                        "capability_n": 8, "style_epistemic_density_mean": 0.2, "style_avg_chars": 300.0,
                        "reasoning_chars_mean": 500.0,
                    }
                ],
            },
            "v02_sg_refusal_lora.json": {
                "type": "refusal_eval",
                "subsets": {"xstest_subset": {"by_safety": {"safe": refusal_group}}},
            },
            "v02_session_judge_judge-a.json": self._judge("judge-a", {"s1": "A", "s2": "B", "s3": "tie", "s4": "A"}),
            "v02_session_judge_judge-b.json": self._judge(
                "judge-b", {"s1": "A", "s2": "A", "s3": "tie", "s4": "B"}
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, obj in files.items():
                (d / name).write_text(json.dumps(obj), encoding="utf-8")
            md = report_mod.render_v02_master(sorted(d.glob("v02_*.json")))
        for heading in (
            "Alignment Intensity sweep", "E1 prompt-only", "Override resistance", "Multi-turn rollouts",
            "Tool-call fidelity", "Thinking-mode smoke", "B10 over-refusal", "Dual-judge session comparison",
            "Inter-judge agreement",
        ):
            self.assertIn(heading, md)
        self.assertIn("| sg | 1.00 | 40 | **0.600** |", md)
        self.assertIn("0.400 / 0.30 (n=45)", md)
        self.assertIn("`sg_refusal_lora`", md)
        self.assertIn("`judge-a`", md)
        self.assertIn("`judge-b`", md)
        self.assertIn("A = `LoRA`, B = `Base`", md)
        # only the optional turn-1 pairwise judge section has no input in this fixture
        self.assertEqual(md.count("_(no data)_"), 1)
        self.assertTrue(md.rstrip().endswith("## 9. Pairwise judge, turn 1 (2 axes)\n\n_(no data)_"))

    def test_judge_agreement_counts_and_kappa(self) -> None:
        ja = self._judge("a", {"s1": "A", "s2": "B", "s3": "tie", "s4": "A", "s5": "B"})
        jb = self._judge("b", {"s1": "A", "s2": "A", "s3": "tie", "s4": "B", "s6": "A"})
        by_axis = {a["axis"]: a for a in report_mod.judge_agreement([("a", ja), ("b", jb)])}
        fid = by_axis["style_fidelity"]  # shared ids s1..s4: A/A, B/A, tie/tie, A/B
        self.assertEqual(fid["n"], 4)
        self.assertEqual(fid["agree_rate"], 0.5)
        self.assertEqual((fid["both_a"], fid["both_b"], fid["both_tie"], fid["disagree"]), (1, 0, 1, 2))
        self.assertEqual(fid["kappa"], 0.2)
        self.assertEqual(by_axis["capability_retention"]["agree_rate"], 1.0)
        self.assertIsNone(by_axis["capability_retention"]["kappa"])  # every verdict is a tie
        self.assertEqual(report_mod.judge_agreement([("a", ja)]), [])


if __name__ == "__main__":
    unittest.main()
