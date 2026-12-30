import json
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gemma4_arrivals import (
    Answer,
    audit,
    compare,
    compare_repeats,
    main,
    payload,
    schedules,
)


def ledger(tokens=3, gap_ns=100_000_000, dispatch_ns=0, prompt_tokens=4):
    def frame(at, value):
        return {
            "perf_ns": dispatch_ns + at,
            "packets": [{"name": "data", "value": value}],
        }

    def content(at, text, finish=None):
        event = {
            "object": "text_completion",
            "choices": [{"index": 0, "text": text, "finish_reason": finish}],
        }
        if finish:
            event["usage"] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": tokens,
                "total_tokens": prompt_tokens + tokens,
            }
        return frame(at, json.dumps(event))

    first = 400_000_000
    last = first + gap_ns
    raw = {
        "id": "q",
        "payload": payload("prompt"),
        "start_perf_ns": dispatch_ns,
        "sent_perf_ns": dispatch_ns,
        "headers_perf_ns": dispatch_ns,
        "retired_perf_ns": 1_100_000_000,
        "status": 200,
        "content_type": "text/event-stream",
        "responses": [content(first, "yes" if tokens == 1 else "y")],
        "eof": True,
    }
    if tokens > 1:
        raw["responses"].append(content(last, "es"))
    raw["responses"].extend([content(last, "", "stop"), frame(last, "[DONE]")])
    return {
        "origin_ns": 0,
        "max_inflight": 32,
        "max_queued": 0,
        "arrivals": {
            "q": {"planned_ns": 0, "offered_ns": 0, "request": raw},
            "r": {"planned_ns": 0, "offered_ns": 0, "request": None},
        },
    }


class MixedArrivals(unittest.TestCase):
    def setUp(self):
        self.cases = {
            "q": ("prompt", 4, [{"text": "yes"}]),
            "r": ("long", 300, [{"text": "yes"}]),
        }
        self.offsets = {"q": 0, "r": 20}
        self.classes = {"q": "short", "r": "long"}

    def mixed(self, tokens=3):
        data = ledger(tokens=tokens)
        rows = data["arrivals"]
        rows["q"]["request"]["payload"] = payload("prompt", "short")
        raw = ledger(dispatch_ns=20_000_000, prompt_tokens=300)["arrivals"]["q"][
            "request"
        ]
        raw.update(id="r", payload=payload("long", "long"))
        rows["r"].update(planned_ns=20_000_000, offered_ns=20_000_000, request=raw)
        return data

    def score(self, data):
        return audit(data, self.offsets, self.cases, self.classes)[0]

    def test_same_population_and_relative_offsets_in_isolation(self):
        cases = {f"{n}-{i}": ("", n, []) for i in range(272) for n in (192, 257)}
        mixed = list(schedules(cases, "mixed"))
        self.assertEqual(len(mixed), 5)
        self.assertEqual([k for _, offsets, _ in mixed for k in offsets], list(cases))
        for label in ("short", "long"):
            for (_, offsets, classes), (_, isolated, labels) in zip(
                mixed, schedules(cases, label), strict=True
            ):
                times = {k: t for k, t in offsets.items() if classes[k] == label}
                start = next(iter(times.values()))
                self.assertEqual(isolated, {k: t - start for k, t in times.items()})
                self.assertEqual(set(labels.values()), {label})
        cases.pop("257-0")
        with self.assertRaisesRegex(ValueError, "strata"):
            list(schedules(cases, "mixed"))

    def test_sustained_keeps_cohort_and_warmup_fixed_across_rates(self):
        cases = {f"{n}-{i}": ("", n, []) for i in range(1600) for n in (192, 257)}
        warm, (name, offsets, classes) = schedules(cases, "sustained", 48)
        other, (_, faster, labels) = schedules(cases, "sustained", 80)
        self.assertEqual(warm, other)
        self.assertEqual(name, "sustained-48")
        self.assertEqual(len(warm[1]), 128)
        self.assertTrue(warm[1].keys().isdisjoint(offsets))
        self.assertEqual(list(offsets), list(faster))
        self.assertEqual(classes, labels)
        self.assertEqual(list(classes.values()), ["short", "long"] * 1536)
        self.assertEqual(max(offsets.values()), 63979)
        self.assertEqual(max(faster.values()), 38388)
        for workload, rate in [("sustained", None), ("sustained", 0), ("mixed", 48)]:
            with self.assertRaisesRegex(ValueError, "rate"):
                list(schedules(cases, workload, rate))

    def test_rejection_and_drain_include_earlier_slow_request(self):
        data = self.mixed()
        raw = data["arrivals"]["r"]["request"]
        raw.update(
            status=503,
            content_type="application/json",
            responses=[],
            body=json.dumps({"error": {"message": "busy"}}),
            retired_perf_ns=21_000_000,
        )
        report = self.score(data)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["http_rejected"], 1)
        self.assertEqual(report["by_class"]["long"]["http_rejected"], 1)
        self.assertEqual(report["by_class"]["short"]["http_rejected"], 0)
        self.assertEqual(report["client_refused"], 0)
        self.assertEqual(report["drain_ms"], 1080)
        self.assertEqual(report["p95_last_content_ms"], 500)
        self.assertEqual(report["p95_stream_ms"], 100)

    def test_joint_passes_use_class_deadlines_and_whole_window(self):
        data = self.mixed()
        report = self.score(data)
        short, long = (report["by_class"][c] for c in ("short", "long"))
        self.assertEqual(short["ttft_misses"], 1)
        self.assertEqual(short["pass_fraction"], 0)
        self.assertEqual(long["passes"], 1)
        self.assertEqual(report["pass_fraction"], 0.5)
        self.assertAlmostEqual(long["goodput_contribution_hz"], 1 / 1.1)
        data["arrivals"]["r"]["request"] = None
        self.assertEqual(self.score(data)["by_class"]["long"]["client_refused"], 1)
        data = self.mixed()
        data["arrivals"]["r"]["request"]["responses"][0]["perf_ns"] -= 1
        report = self.score(data)
        self.assertEqual(report["deadline_passes"], 1)
        self.assertEqual(report["by_class"]["long"]["itl_misses"], 1)
        self.assertEqual(report["goodput_hz"], 0)

    def test_visible_stall_hidden_by_mean_itl(self):
        data = self.mixed()
        raw = data["arrivals"]["r"]["request"]
        usage = json.loads(raw["responses"][-2]["packets"][0]["value"])
        usage["usage"].update(completion_tokens=4, total_tokens=304)
        raw["responses"][-2]["packets"][0]["value"] = json.dumps(usage)
        raw["responses"][0]["perf_ns"] -= 1  # 100 ms + 1 ns between visible chunks
        long = self.score(data)["by_class"]["long"]
        self.assertEqual(long["deadline_passes"], 1)
        self.assertEqual(long["itl_misses"], 0)
        self.assertEqual(long["visible_gap_misses"], 1)
        self.assertEqual(long["passes"], 0)

    def test_reaudit_binds_caps_usage_and_planned_clock(self):
        data = self.mixed()
        data["arrivals"]["q"]["request"]["payload"]["max_tokens"] = 64
        with self.assertRaisesRegex(ValueError, "wrong request"):
            self.score(data)
        with self.assertRaisesRegex(ValueError, "exceeded requested cap"):
            self.score(self.mixed(tokens=17))
        data = self.mixed()
        data["arrivals"]["r"]["planned_ns"] += 1
        with self.assertRaisesRegex(ValueError, "offer clock"):
            self.score(data)

    def test_cli_sustained_reaudits_the_selected_rate(self):
        cases = {f"{n}-{i}": ("", n, []) for i in range(1600) for n in (192, 257)}

        def refused(offsets):
            return {
                "origin_ns": 0,
                "max_inflight": 32,
                "max_queued": 0,
                "arrivals": {
                    k: {
                        "planned_ns": ms * 1_000_000,
                        "offered_ns": ms * 1_000_000,
                        "request": None,
                    }
                    for k, ms in offsets.items()
                },
            }

        warm, measure = schedules(cases, "sustained", 64)
        argv = [
            "gemma4_arrivals.py",
            "data",
            "tok",
            "run",
            "--baseline",
            "base",
            "--workload",
            "sustained",
            "--rate",
            "48",
        ]
        with (
            patch("sys.argv", argv),
            patch("gemma4_arrivals.corpus", return_value=cases) as corpus,
            patch("gzip.open"),
            patch(
                "json.load",
                side_effect=[refused(warm[1]), refused(warm[1]), refused(measure[1])],
            ),
            patch("builtins.print"),
            self.assertRaisesRegex(ValueError, "offer clock"),
        ):
            main()
        self.assertTrue(corpus.call_args.kwargs["all_questions"])

    def test_sustained_isolation_audits_both_schedules_and_preserves_offsets(self):
        phases = [
            (f"sustained-{n}", self.offsets, self.classes) for n in ("warm", "48")
        ]
        argv = [
            "gemma4_arrivals.py",
            "data",
            "tok",
            "isolated",
            "--workload",
            "sustained",
            "--rate",
            "48",
            "--isolate",
            "long",
            "--max-inflight",
            "128",
        ]

        def mixed():
            return self.mixed() | {"max_inflight": 128}

        def isolated():
            data = mixed()
            del data["arrivals"]["q"]
            return data

        def audit_pair(warm, full, single):
            with (
                patch("sys.argv", [*argv, "--mixed-reference", "mixed"]),
                patch("gemma4_arrivals.corpus", return_value=self.cases),
                patch("gemma4_arrivals.schedules", return_value=phases),
                patch("gzip.open"),
                patch("json.load", side_effect=[warm, mixed(), full, single]),
                patch("builtins.print") as output,
            ):
                main()
            return [json.loads(call.args[0]) for call in output.call_args_list]

        warm, report = audit_pair(mixed(), mixed(), isolated())
        self.assertEqual(warm["completed"], 2)
        self.assertIsNone(warm["isolated_class"])
        self.assertEqual(report["mixed_reference"]["offered"], 2)
        self.assertEqual(report["isolated_class"], "long")
        self.assertEqual(report["paired"], 1)
        self.assertEqual(report["matched_latency"]["pairs"], 1)
        self.assertEqual(report["p95_dispatch_lag_ms"], 0)
        shifted = isolated()
        shifted["arrivals"]["r"]["planned_ns"] = 0
        with self.assertRaisesRegex(ValueError, "offer clock"):
            audit_pair(mixed(), mixed(), shifted)
        with self.assertRaisesRegex(ValueError, "coverage"):
            audit_pair(mixed(), isolated(), isolated())
        incomplete = mixed()
        incomplete["arrivals"]["q"]["request"] = None
        with self.assertRaisesRegex(ValueError, "incomplete mixed warmup"):
            audit_pair(incomplete, mixed(), isolated())
        with self.assertRaisesRegex(ValueError, "incomplete mixed reference"):
            audit_pair(mixed(), incomplete, isolated())
        with (
            TemporaryDirectory() as root,
            patch(
                "sys.argv",
                [*argv[:3], f"{root}/run", *argv[4:], "--capture-port", "8000"],
            ),
            patch("gemma4_arrivals.corpus", return_value=self.cases),
            patch("gemma4_arrivals.schedules", return_value=phases),
            patch(
                "gemma4_arrivals.replay", side_effect=[mixed(), isolated()]
            ) as replay,
            patch("builtins.print"),
        ):
            main()
            self.assertEqual(replay.call_args_list[0].args[0], self.offsets)
            self.assertEqual(replay.call_args.args[:2], ({"r": 20}, 128))
            self.assertTrue(replay.call_args.kwargs["allow_initial_delay"])

    def test_peer_prefill_is_audited_but_excluded_from_quality(self):
        argv = [
            "gemma4_arrivals.py",
            "data",
            "tok",
            "isolated",
            "--workload",
            "sustained",
            "--rate",
            "48",
            "--isolate",
            "long",
            "--keep-peer-prefill",
            "--mixed-reference",
            "mixed",
        ]
        phases = [
            (f"sustained-{n}", self.offsets, self.classes) for n in ("warm", "48")
        ]

        def run(data):
            with (
                patch("sys.argv", argv),
                patch("gemma4_arrivals.corpus", return_value=self.cases),
                patch("gemma4_arrivals.schedules", return_value=phases),
                patch("gzip.open"),
                patch(
                    "json.load",
                    side_effect=[self.mixed(), self.mixed(), self.mixed(), data],
                ),
                patch("builtins.print") as output,
            ):
                main()
            return json.loads(output.call_args.args[0])

        probe = self.mixed(tokens=1)
        probe["arrivals"]["q"]["request"]["payload"]["max_tokens"] = 1
        report = run(probe)
        self.assertEqual(report["prefill_class"], "short")
        self.assertEqual(report["prefill_requests"], 1)
        self.assertEqual(report["prefill_p95_dispatch_lag_ms"], 0)
        self.assertEqual(report["target"]["completed"], 1)
        self.assertEqual(report["paired"], 1)
        self.assertNotIn("goodput_hz", report)
        with self.assertRaisesRegex(ValueError, "wrong request"):
            run(self.mixed())
        probe["arrivals"]["q"]["request"] = None
        with self.assertRaisesRegex(ValueError, "incomplete one-token"):
            run(probe)

    def test_cli_rejects_unsupported_client_cap(self):
        argv = ["gemma4_arrivals.py", "data", "tok", "run", "--baseline", "base"]
        with (
            patch("sys.argv", [*argv, "--max-inflight", "48"]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit) as error,
        ):
            main()
        self.assertEqual(error.exception.code, 2)

    def test_cli_client_cap_binds_capture_and_every_comparison(self):
        def run(directory, *options):
            argv = [
                "gemma4_arrivals.py",
                "data",
                "tok",
                directory,
                "--workload",
                "mixed",
            ]
            with patch("sys.argv", [*argv, *options]):
                main()

        with (
            TemporaryDirectory() as root,
            patch("gemma4_arrivals.corpus", return_value=self.cases),
            patch(
                "gemma4_arrivals.schedules",
                return_value=[("mixed-48", self.offsets, self.classes)],
            ),
            patch("gemma4_arrivals.replay") as replay,
            patch("builtins.print") as output,
        ):
            wide = ("--max-inflight", "64")
            narrow = f"{root}/default"
            runs = [f"{root}/{i}" for i in range(4)]
            replay.return_value = self.mixed()
            run(narrow, "--capture-port", "8000")
            self.assertEqual(replay.call_args.args[1], 32)
            replay.return_value = self.mixed() | {"max_inflight": 64}
            for path in runs:
                run(path, "--capture-port", "8000", *wide)
                self.assertEqual(replay.call_args.args[1], 64)
            with self.assertRaisesRegex(ValueError, "wrong client cap"):
                run(runs[0], "--baseline", runs[1])
            run(runs[0], "--baseline", runs[1], "--repeat", *runs[2:], *wide)
            self.assertEqual(json.loads(output.call_args.args[0])["max_inflight"], 64)
            for i in range(4):
                paths = runs.copy()
                paths[i] = narrow
                with (
                    self.subTest(index=i),
                    self.assertRaisesRegex(ValueError, "wrong client cap"),
                ):
                    run(paths[0], "--baseline", paths[1], "--repeat", *paths[2:], *wide)

    def test_cli_reaudits_both_ledgers_and_scores_missing_by_class(self):
        candidate = self.mixed()
        candidate["arrivals"]["q"]["request"] = None
        argv = [
            "gemma4_arrivals.py",
            "data",
            "tokenizer",
            "run",
            "--workload",
            "mixed",
            "--baseline",
            "base",
        ]
        with (
            patch("sys.argv", argv),
            patch("gemma4_arrivals.corpus", return_value=self.cases),
            patch(
                "gemma4_arrivals.schedules",
                return_value=[("mixed-48", self.offsets, self.classes)],
            ),
            patch("gzip.open"),
            patch("json.load", side_effect=[candidate, self.mixed()]),
            patch("builtins.print") as output,
        ):
            main()
        report = json.loads(output.call_args.args[0])
        self.assertFalse(report["quality_sample_pass"])
        self.assertEqual(report["by_class"]["short"]["baseline_only"], ["q"])
        self.assertTrue(report["by_class"]["long"]["quality_sample_pass"])


def scored(em, f1, tokens, text):
    return Answer(em, f1, tokens, text, 0, 0, False)


class GemmaArrivals(unittest.TestCase):
    def test_matched_latency_uses_paired_deltas_and_equal_outputs(self):
        a = Answer(True, 1, 9, "yes", 20_000_000, 900_000_000, False)
        b = Answer(True, 1, 9, "yes", 10_000_000, 1_100_000_000, True)
        result = compare(
            {"a": a, "b": b, "c": b, "d": b},
            {
                "a": b,
                "b": b,
                "c": scored(True, 1, 8, "yes"),
                "d": scored(True, 1, 9, "Yes"),
            },
            4,
        )["matched_latency"]
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["candidate_only_missed_last"], 1)
        self.assertEqual(result["both_missed_last"], 1)
        self.assertEqual(result["baseline_only_missed_last"], 0)
        self.assertEqual(
            result["by_completion_tokens"],
            {
                "9-16": {
                    "pairs": 2,
                    "median_first_delta_ms": -5,
                    "median_stream_delta_ms": 105,
                },
            },
        )

    def score(self, data):
        return audit(data, {"q": 0, "r": 0}, {"q": ("prompt", 4, [{"text": "yes"}])})

    def test_partial_pair_is_not_quality_acceptance(self):
        result, answers = self.score(ledger())
        self.assertEqual(
            answers["q"], Answer(True, 1, 3, "yes", 400_000_000, 500_000_000, False)
        )
        self.assertEqual(result["client_refused"], 1)
        self.assertEqual(result["passes"], 1)
        self.assertAlmostEqual(result["goodput_hz"], 1 / 1.1)
        self.assertFalse(compare(answers, answers, 2)["quality_sample_pass"])
        self.assertTrue(compare(answers, answers, 1)["quality_sample_pass"])
        self.assertEqual(
            compare(answers, {"q": scored(True, 0, 3, "yes")}, 1)["losses"], ["q"]
        )

    def test_missing_scores_bound_the_offered_cohort(self):
        yes, partial = scored(True, 1, 3, "yes"), scored(False, 0.5, 2, "partial")
        result = compare({"a": yes, "b": partial}, {"a": partial, "c": yes}, 4)
        self.assertEqual(result["baseline_only"], ["b"])
        self.assertEqual(result["candidate_only"], ["c"])
        self.assertEqual(result["neither"], 1)
        self.assertEqual(result["em_delta"]["paired_mean"], -1)
        self.assertEqual(result["f1_delta"]["paired_mean"], -0.5)
        self.assertEqual(result["f1_delta"]["offered_bounds"], [-0.5, 0.5])
        empty = compare({}, {"c": yes}, 1)
        self.assertIsNone(empty["em_delta"]["paired_mean"])
        self.assertEqual(empty["em_delta"]["offered_bounds"], [0, 1])
        with self.assertRaisesRegex(ValueError, "offer count"):
            compare({"a": yes}, {"b": yes}, 1)

    def test_control_variation_does_not_excuse_a_scheduled_loss(self):
        yes, partial = scored(True, 1, 3, "yes"), scored(False, 0.5, 2, "partial")
        first = {"q": partial, "r": yes}
        second = {"q": yes, "r": yes}
        candidate = {"q": partial, "r": partial}
        result = compare_repeats(
            [(first, candidate), (second, candidate)], {"q": 0, "r": 1}
        )
        self.assertFalse(result["quality_sample_pass"])
        self.assertEqual(result["complete_across_runs"], 2)
        self.assertEqual(result["pairs"][0]["losses"], ["r"])
        self.assertEqual(result["pairs"][1]["losses"], ["q", "r"])
        changes = result["score_differences"]
        self.assertTrue(changes["q"]["em"]["control_varies"])
        self.assertFalse(changes["q"]["em"]["below_all_controls"])
        self.assertTrue(changes["r"]["f1"]["below_all_controls"])

    def test_repeat_keeps_partial_losses_and_counts_questions_once(self):
        yes = {"q": scored(True, 1, 3, "yes")}
        no = {"q": scored(False, 0, 2, "no")}
        result = compare_repeats([(yes, no), ({}, no)], {"q": 0})
        self.assertEqual(result["pairs"][0]["losses"], ["q"])
        self.assertEqual(result["missing_in_any_run"], ["q"])
        self.assertEqual(result["text_differences"], {})
        self.assertEqual(result["pairs"][0]["text_changes"], ["q"])
        self.assertEqual(result["pairs"][1]["text_changes"], [])
        self.assertEqual(result["score_differences"], {})
        self.assertFalse(result["quality_sample_pass"])
        result = compare_repeats([(no, yes), (no, yes)], {"q": 0})
        self.assertTrue(result["quality_sample_pass"])
        self.assertEqual(result["complete_across_runs"], 1)
        self.assertTrue(result["score_differences"]["q"]["em"]["above_all_controls"])
        with self.assertRaisesRegex(ValueError, "unexpected question"):
            compare_repeats([(no, yes), (no, yes)], {"r": 0})

    def test_text_drift_is_independent_of_quality_and_usage(self):
        original = {"q": scored(True, 1, 3, "yes")}
        changed = {"q": scored(True, 1, 3, "Yes!")}
        same = {"q": scored(True, 1, 2, "yes")}
        result = compare_repeats([(original, changed), (same, changed)], {"q": 0})
        self.assertTrue(result["quality_sample_pass"])
        self.assertEqual(result["score_differences"], {})
        self.assertEqual(result["pairs"][0]["text_changes"], ["q"])
        self.assertEqual(
            result["text_differences"]["q"],
            {
                "control_varies": False,
                "candidate_varies": False,
                "disjoint": True,
            },
        )
        result = compare_repeats([(original, same), (changed, changed)], {"q": 0})
        self.assertEqual(result["pairs"][0]["text_changes"], [])
        self.assertEqual(result["pairs"][1]["text_changes"], [])
        self.assertEqual(
            result["text_differences"]["q"],
            {
                "control_varies": True,
                "candidate_varies": True,
                "disjoint": False,
            },
        )

    def test_joint_limits_include_dispatch_and_require_defined_itl(self):
        for data in (
            ledger(dispatch_ns=100_000_001),
            ledger(gap_ns=100_000_001),
            ledger(tokens=1),
        ):
            self.assertEqual(self.score(data)[0]["passes"], 0)

    def test_reaudit_binds_prompt_and_capacity(self):
        data = ledger()
        data["arrivals"]["q"]["request"]["payload"]["prompt"] = "another question"
        with self.assertRaisesRegex(ValueError, "wrong request"):
            self.score(data)
        with self.assertRaisesRegex(ValueError, "wrong client cap"):
            self.score(ledger() | {"max_queued": 1})
