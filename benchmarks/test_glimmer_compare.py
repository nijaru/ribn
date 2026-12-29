import io
import json
import unittest
from datetime import date
from unittest.mock import patch

from glimmer_compare import DECODE, PREFILL, compare, decode, main, prefill, sweep


class GlimmerCompare(unittest.TestCase):
    @patch.dict("os.environ", RIBN_GLIMMER_GGUF="model")
    @patch("sys.argv", ["compare", "decode", "a", "b", "--system-date", "2026-12-28"])
    @patch("glimmer_compare.print")
    @patch("glimmer_compare.sweep")
    def test_order_and_nonzero_exit(self, run, output):
        run.side_effect = [dict.fromkeys(DECODE, t) for t in (50, 50, 48, 50)]
        with self.assertRaises(SystemExit) as stopped:
            main()
        self.assertEqual(stopped.exception.code, 1)
        self.assertEqual([c.args[0] for c in run.call_args_list], list("abba"))
        self.assertEqual(
            json.loads(output.call_args_list[0].args[0])["system_date"], "2026-12-28"
        )
        self.assertFalse(json.loads(output.call_args.args[0])["timing_passed"])

    def test_both_orders_at_each_length(self):
        baseline = dict.fromkeys(PREFILL, 100)
        candidate = {**baseline, 1064: 50, 1800: 50}
        runs = [baseline, candidate, candidate.copy(), baseline]
        ratios, passed = compare("prefill", runs)
        self.assertTrue(passed)
        self.assertEqual(ratios[168], [1, 1])
        runs[2][1800] = 50.01
        self.assertFalse(compare("prefill", runs)[1])

    def test_decode_is_throughput(self):
        baseline = dict.fromkeys(DECODE, 50)
        runs = [baseline, {168: 49, 1800: 51}, baseline, baseline]
        self.assertTrue(compare("decode", runs)[1])
        runs[1][168] = 48.99
        self.assertFalse(compare("decode", runs)[1])

    @patch("glimmer_compare.urllib.request.urlopen")
    def test_raw_prefix(self, urlopen):
        usage = {"prompt_tokens": 168, "completion_tokens": 1}
        result = {"choices": [{"finish_reason": "length"}], "usage": usage}
        urlopen.side_effect = lambda *a, **kw: io.BytesIO(json.dumps(result).encode())
        self.assertGreaterEqual(prefill(8080, 168)["ms"], 0)
        body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(len(body["prompt"]), 168)
        self.assertEqual(body["prompt"][:2], [17, 7936])
        for change in [
            {"prompt_tokens": 167},
            {"completion_tokens": 0},
            {"prompt_tokens_details": {"cached_tokens": 1}},
        ]:
            result["usage"] = {**usage, **change}
            with self.assertRaises(ValueError):
                prefill(8080, 168)
        result["usage"] = usage
        result["choices"][0]["finish_reason"] = "stop"
        with self.assertRaises(ValueError):
            prefill(8080, 168)

    @patch("glimmer_compare.request")
    def test_paired_decode(self, request):
        first = {"prompt": 1800, "ms": 1200}
        last = {"prompt": 1800, "ms": 3760}
        request.side_effect = [
            first,
            last,
            first,
            first,
            first,
            {**last, "prompt": 168},
        ]
        day = date(2026, 12, 28)
        self.assertEqual(
            decode(8080, 1800, system_date=day),
            {"one_ms": 1200, "all_ms": 3760, "tokens/s": 50},
        )
        self.assertEqual(
            [c.kwargs["system_date"] for c in request.call_args_list], [day, day]
        )
        for _ in range(2):
            with self.assertRaises(ValueError):
                decode(8080, 1800, system_date=day)

    @patch("glimmer_compare.print")
    @patch("glimmer_compare.serve")
    def test_exclude_warmup(self, serve, _print):
        serve.return_value.__enter__.return_value = (8080, 1)
        times = iter([100, 3, 1, 2])
        result = sweep(
            "ribn", "model", lambda port, n: {"ms": next(times)}, [1064], "ms"
        )
        self.assertEqual(result, {1064: 2})
