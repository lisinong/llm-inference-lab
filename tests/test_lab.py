import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze import counters, figures, gpu_peak, offline_rows, quantile, row_for, summarize
from bench_client import benchmark
from common import dump, load_workload
from hf_offline import kv_estimate
from make_workload import make_rows
from matrix import Case, matrix
from run_experiments import (SUITES, completed_ok_runs, engine_bin_dir, official_command,
                             run_signature, server_command)


def make_rows_fixture(count=8, prefix=24, proportion=.5):
    return make_rows(list(range(10000)), str, count, [(32, 6), (64, 5)], 42, prefix, proportion, 4)


def example_result():
    return {"input_tokens": 512, "output_tokens": 128, "length_mismatch": False,
            "error": None, "sent_s": .1, "end_s": 1, "ttft_ms": 100, "tpot_proxy_ms": 10,
            "e2e_ms": 500, "event_itl_ms": [10, 20], "client_queue_ms": 5, "arrival_lag_ms": 7}


class Contracts(unittest.TestCase):
    def test_workload_is_reproducible_and_within_context(self):
        rows = make_rows_fixture()
        self.assertEqual(rows, make_rows_fixture())
        shared = [r for r in rows if r["shared_prefix"]]
        self.assertEqual(4, len(shared))
        self.assertTrue(all(r["ids"][:24] == list(range(24)) for r in shared))
        self.assertEqual(len(rows), len({tuple(r["ids"]) for r in rows}))
        self.assertTrue(all(a["arrival_s"] < b["arrival_s"] for a, b in zip(rows, rows[1:])))
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp) / "workload.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(rows, load_workload(path))
            path.write_text(json.dumps({**rows[0], "max_tokens": 4096}))
            with self.assertRaises(ValueError):
                load_workload(path)

    def test_matrix_and_commands(self):
        for suite in SUITES:
            engine = "vllm" if suite != "p1-cache" else "sglang"
            for case in matrix(suite, engine, [1., 2.], ["FLASH_ATTN"], ["--max-num-seqs=32"]):
                command = server_command(engine, Path("model"), 8000, case)
                self.assertIn("127.0.0.1", command)
                self.assertLessEqual(command.count("--max-num-seqs"), 1)
                if case.official:
                    params = SimpleNamespace(model=Path("model"), requests=10, ttft_slo=1000, tpot_slo=80)
                    self.assertIn("--save-detailed", official_command(params, case, Path("out"), "http://localhost"))
        self.assertEqual([1, 2, 4, 8, 16, 32, 64], [c.concurrency for c in matrix("p2-saturation", "vllm", [])])
        with self.assertRaises(ValueError):
            matrix("p1-cache", "hf", [])

    def test_engine_bin_dir_resolution(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            env_root = Path(tmp) / "envs"
            with patch.dict(os.environ, {"LAB_ENV_ROOT": str(env_root)}, clear=False):
                for key in ("LAB_HF_BIN", "LAB_VLLM_BIN", "LAB_SGLANG_BIN"):
                    os.environ.pop(key, None)
                # hf falls back to vllm when standalone hf env does not exist
                self.assertEqual(env_root / "vllm" / "bin", engine_bin_dir("hf"))
                self.assertEqual(env_root / "vllm" / "bin", engine_bin_dir("vllm"))
                self.assertEqual(env_root / "sglang" / "bin", engine_bin_dir("sglang"))
                # explicit LAB_VLLM_BIN also applies to hf fallback
                custom_vllm = Path(tmp) / "conda-vllm" / "bin"
                with patch.dict(os.environ, {"LAB_VLLM_BIN": str(custom_vllm)}, clear=False):
                    self.assertEqual(custom_vllm, engine_bin_dir("vllm"))
                    self.assertEqual(custom_vllm, engine_bin_dir("hf"))
                # standalone hf bin is used when present
                (env_root / "hf" / "bin").mkdir(parents=True)
                self.assertEqual(env_root / "hf" / "bin", engine_bin_dir("hf"))
            # named conda environments discovered via CONDA_PREFIX
            conda_envs = Path(tmp) / "conda" / "envs"
            (conda_envs / "lab-vllm" / "bin").mkdir(parents=True)
            (conda_envs / "lab-sglang" / "bin").mkdir(parents=True)
            with patch.dict(os.environ, {"CONDA_PREFIX": str(conda_envs / "lab-vllm")}, clear=False):
                for key in ("LAB_ENV_ROOT", "LAB_HF_BIN", "LAB_VLLM_BIN", "LAB_SGLANG_BIN"):
                    os.environ.pop(key, None)
                self.assertEqual(conda_envs / "lab-vllm" / "bin", engine_bin_dir("vllm"))
                self.assertEqual(conda_envs / "lab-vllm" / "bin", engine_bin_dir("hf"))
                self.assertEqual(conda_envs / "lab-sglang" / "bin", engine_bin_dir("sglang"))

    def test_success_failure_and_goodput_have_different_denominators(self):
        good = example_result()
        mismatch = {**good, "sent_s": .2, "output_tokens": 64, "length_mismatch": True, "end_s": 2}
        failed = {**good, "sent_s": .3, "error": "timeout", "end_s": 4}
        result = summarize([good, mismatch, failed], 200, 20)
        self.assertEqual((2, 1, 1), (result["successful"], result["failed"], result["mismatched"]))
        self.assertEqual(48, result["output_tok_s"])
        self.assertEqual(.25, result["goodput_req_s"])
        self.assertIsNone(quantile([], .95))
        self.assertAlmostEqual(19.5, quantile([10, 20], .95))
        config = SimpleNamespace(num_hidden_layers=28, num_key_value_heads=8, head_dim=128)
        self.assertEqual(114688, kv_estimate(config, 1, 1))

    def test_telemetry_and_raw_rebuild(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            run = root / "project1/raw/example"
            run.mkdir(parents=True)
            case = vars(matrix("p1-core", "hf", [])[1])
            meta = {"run_id": "example", "case": case, "model": {"repo": "Qwen/Qwen3-1.7B", "revision": "abc"},
                    "suite": "p1-core", "engine": "hf", "dtype": "bfloat16", "rep": 1,
                    "status": "ok", "ttft_slo_ms": 1000, "tpot_slo_ms": 80,
                    "measurement_start_local": "2026-01-01T01:00:01.000", "measurement_end_local": "2026-01-01T01:00:03.000"}
            dump(run / "manifest.json", meta)
            (run / "requests.jsonl").write_text(json.dumps(example_result()) + "\n")
            for tag, hits, queries in [("before", 1, 2), ("after", 4, 8)]:
                (run / f"metrics-{tag}.prom").write_text(
                    f'vllm:prefix_cache_hits_total{{model="lab-model"}} {hits}\n'
                    f'vllm:prefix_cache_queries_total{{model="lab-model"}} {queries}\n')
            (run / "gpu.csv").write_text("2026/01/01 01:00:00.350,0,GPU,0,120\n2026/01/01 01:00:02.500,0,GPU,20,100\n")
            self.assertEqual((120, 100), gpu_peak(run, meta))
            self.assertEqual(.5, counters(run)["prefix_hit_rate"])
            row = row_for(run)
            self.assertEqual(128, row["output_tok_s"])
            offline = root / "project1/raw/offline"
            offline.mkdir()
            dump(offline / "manifest.json", {"model": meta["model"], "workload_sha256": "hash"})
            (offline / "batches.jsonl").write_text('{"batch_size":1,"output_tok_s":1.2}\n')
            self.assertEqual(1.2, next(offline_rows(root))["output_tok_s"])
            if importlib.util.find_spec("matplotlib"):
                figures([row], root / "figures")
                self.assertTrue((root / "figures/p1-core-output_tok_s.png").is_file())

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "httpx is required for SSE integration")
    def test_sse_ignores_empty_events_and_keeps_http_and_truncation_failures(self):
        import httpx

        def handler(request):
            sent = json.loads(request.content)
            self.assertEqual(0, sent["temperature"])
            self.assertTrue(sent["ignore_eos"])
            self.assertTrue(sent["stream_options"]["include_usage"])
            length = sent["max_tokens"]
            n = len(sent["prompt"])
            first_token = sent["prompt"][0]
            if first_token == 7:
                return httpx.Response(500, text="overloaded")
            events = [{"choices": [{"text": ""}]}, {"choices": [{"text": "alpha"}]},
                      {"choices": [{"text": " beta", "finish_reason": "length"}]},
                      {"usage": {"prompt_tokens": n, "completion_tokens": length - (first_token == 9)}}]
            body = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            return httpx.Response(200, text=body + ("" if first_token == 8 else "data: [DONE]\n\n"))

        real = httpx.AsyncClient
        transport = httpx.MockTransport(handler)
        rows = [{"id": i, "ids": [i, 0], "max_tokens": 3, "input_tokens": 2, "seed": 42}
                for i in (6, 7, 8, 9)]
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            raw = Path(tmp) / "requests.jsonl"
            with patch("httpx.AsyncClient", side_effect=lambda **kw: real(transport=transport, **kw)):
                result = asyncio.run(benchmark(rows, raw, "http://example.test", 2, "closed"))
            self.assertEqual({"requests": 4, "errors": 2, "mismatches": 1}, result)
            by_id = {r["id"]: r for r in map(json.loads, raw.read_text().splitlines())}
            self.assertEqual("alpha beta", by_id[6]["text"])
            self.assertEqual(2, len(by_id[6]["event_times_s"]))
            self.assertIn("HTTP 500", by_id[7]["error"])
            self.assertIn("Incomplete SSE", by_id[8]["error"])
            self.assertTrue(by_id[9]["length_mismatch"])

    def test_resume_matches_only_completed_ok_runs(self):
        model_asset = {"repo": "Qwen/Qwen3-1.7B", "revision": "rev1"}
        case_ok = Case("concurrency", "i512-o128", 32)
        case_deg = Case("concurrency", "i512-o128", 64)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            raw = Path(tmp) / "raw"
            (raw / "run-ok").mkdir(parents=True)
            (raw / "run-deg").mkdir(parents=True)
            dump(raw / "run-ok" / "manifest.json", {
                "run_id": "run-ok", "suite": "p1-core", "engine": "hf",
                "model": model_asset, "case": asdict(case_ok), "rep": 1,
                "requests": 100, "status": "ok",
            })
            dump(raw / "run-deg" / "manifest.json", {
                "run_id": "run-deg", "suite": "p1-core", "engine": "hf",
                "model": model_asset, "case": asdict(case_deg), "rep": 1,
                "requests": 100, "status": "degraded",
            })
            found = completed_ok_runs(raw)
            self.assertEqual("run-ok", found.get(
                run_signature("p1-core", "hf", model_asset, asdict(case_ok), 1, 100)))
            self.assertNotIn(
                run_signature("p1-core", "hf", model_asset, asdict(case_deg), 1, 100), found)
            self.assertNotIn(
                run_signature("p1-core", "hf", model_asset, asdict(case_ok), 1, 200), found)
            self.assertNotIn(
                run_signature("p1-core", "hf", model_asset, asdict(case_ok), 2, 100), found)


if __name__ == "__main__":
    unittest.main()
