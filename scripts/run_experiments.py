"""核心实验编排脚本：按套件自动完成「拉起隔离服务 -> 预热 -> 采集 GPU/Prometheus 监控 -> 压测 -> 停止服务 -> 留存完整原始证据」的全流程。

所有在线实验（项目一 P1-02/03、项目二 P2-01~07、smoke、quality）都由此脚本统一入口驱动。
每次运行会在 results/<project>/raw/<run_id>/ 下生成独立目录，包含 manifest.json、server.log、
gpu.csv、pip-freeze.txt、Prometheus 指标采样和请求明细，确保结果可完全追溯复查。
"""
import argparse
import asyncio
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import threading
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from bench_client import benchmark
from common import ALIAS, CONTEXT, ROOT, dump, load_workload, read, sha256
from matrix import matrix

# 支持的全部实验套件名（具体展开规则见 matrix.py）
SUITES = ("smoke", "quality", "p1-core", "p1-length", "p1-mixed", "p1-rate", "p1-4b", "p1-cache",
          "p2-saturation", "p2-rate", "p2-kv", "p2-prefix", "p2-scheduler", "p2-execution", "p2-profile",
          "p2-validate", "p2-quant")


def _find_conda_bin(env_name):
    """在常见 conda 目录中查找名为 env_name 的环境 bin 目录，找不到返回 None。"""
    candidates = []
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        prefix = Path(conda_prefix)
        if prefix.name == env_name:
            candidates.append(prefix / "bin")
        candidates.append(prefix.parent / env_name / "bin")
        candidates.append(prefix / "envs" / env_name / "bin")
    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        exe = Path(conda_exe).resolve()
        if len(exe.parents) >= 2:
            candidates.append(exe.parents[1] / "envs" / env_name / "bin")
    candidates.append(Path.home() / ".conda" / "envs" / env_name / "bin")
    for path in candidates:
        if path.is_dir():
            return path
    return None


def engine_bin_dir(engine):
    """解析指定推理引擎对应 conda/虚拟环境的 bin 目录。

    优先级：
    1. 环境变量 LAB_<ENGINE>_BIN（如 LAB_VLLM_BIN=/root/autodl-tmp/conda/envs/lab-vllm/bin）
    2. 环境变量 LAB_ENV_ROOT（如 /root/autodl-tmp/lab-envs）下的 <engine>/bin
    3. 同名 conda 环境（默认 lab-vllm / lab-sglang，可通过 LAB_<ENGINE>_ENV 或 CONDA_ENV_PREFIX 覆盖）
    4. 项目内 .venv/<engine>/bin
    注：当 engine == 'hf' 且独立 hf 环境不存在时，默认复用 vllm 环境（hf 与 vllm 合并方案）。
    """
    override = os.environ.get(f"LAB_{engine.upper()}_BIN")
    if override:
        return Path(override)
    env_root = os.environ.get("LAB_ENV_ROOT")
    if env_root:
        candidate = Path(env_root) / engine / "bin"
        if engine == "hf" and not candidate.is_dir():
            return engine_bin_dir("vllm")
        return candidate
    prefix = os.environ.get("CONDA_ENV_PREFIX", "lab-")
    env_name = os.environ.get(f"LAB_{engine.upper()}_ENV", f"{prefix}{engine}")
    conda_bin = _find_conda_bin(env_name)
    if conda_bin is not None:
        return conda_bin
    venv_bin = ROOT / ".venv" / engine / "bin"
    if engine == "hf" and not venv_bin.is_dir():
        return engine_bin_dir("vllm")
    return venv_bin


def server_command(engine, model, port, case):
    """组装指定推理引擎（hf / vllm / sglang）的服务启动命令，固定仅监听 127.0.0.1。"""
    bin_dir = engine_bin_dir(engine)
    common = ["--host", "127.0.0.1", "--port", str(port)]
    if engine == "hf":
        cmd = [str(bin_dir / "python"), str(ROOT / "scripts/hf_server.py"), "--model", str(model),
               "--port", str(port)]
    elif engine == "sglang":
        cmd = [str(bin_dir / "python"), "-m", "sglang.launch_server", "--model-path", str(model), *common,
               "--dtype", "bfloat16", "--context-length", str(CONTEXT), "--mem-fraction-static", "0.80",
               "--served-model-name", ALIAS, "--enable-metrics", "--enable-cache-report"]
    else:
        # 若 case.flags 中已手动覆盖默认调优项，则不再重复拼接默认值
        defaults = {"--max-num-seqs": "64", "--gpu-memory-utilization": str(case.memory)}
        options = [x for k, v in defaults.items() if not any(f == k or f.startswith(k + "=") for f in case.flags)
                   for x in (k, v)]
        cmd = [str(bin_dir / "vllm"), "serve", str(model), *common, "--dtype", "bfloat16",
               "--max-model-len", str(CONTEXT), "--served-model-name", ALIAS, *options]
    return cmd + list(case.flags)


def official_command(a, case, out, url):
    """组装 vLLM 官方压测命令 `vllm bench serve`（用于 p2-saturation 与 p2-rate 的官方口径对照）。"""
    cmd = [str(engine_bin_dir("vllm") / "vllm"), "bench", "serve", "--backend", "vllm", "--base-url", url,
           "--endpoint", "/v1/completions", "--model", str(a.model), "--served-model-name", ALIAS,
           "--dataset-name", "random", "--random-input-len", "512", "--random-output-len", "128",
           "--random-range-ratio", "0", "--num-prompts", str(a.requests), "--seed", "42", "--temperature", "0",
           "--request-rate", str(case.rate or "inf"), "--max-concurrency", str(case.concurrency), "--ignore-eos",
           "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95,99", "--save-result",
           "--save-detailed", "--result-dir", str(out), "--result-filename", "official.json",
           "--goodput", f"ttft:{a.ttft_slo}", f"tpot:{a.tpot_slo}"]
    return cmd


def get(url):
    """直连本机回环地址执行 HTTP GET（显式禁用系统代理，防止回环请求被代理劫持）。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=3) as response:
        return response.read()


def metrics(url, out):
    """抓取服务端 /metrics Prometheus 指标快照；若引擎不支持或失败则记录错误文件。"""
    try:
        out.write_bytes(get(url + "/metrics"))
    except (OSError, urllib.error.URLError) as exc:
        out.with_suffix(".error.txt").write_text(str(exc), encoding="utf-8")


def wait_ready(server, url, timeout):
    """轮询 /v1/models 直到服务就绪并返回统一模型别名 ALIAS，或超时/进程提前退出时报错。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited ({server.returncode})")
        try:
            if ALIAS in {row["id"] for row in json.loads(get(url + "/v1/models"))["data"]}:
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(1)
    raise TimeoutError("Server readiness deadline passed")


def stop(proc, graceful_signal=signal.SIGTERM):
    """优雅终止整个子进程组（先发 SIGTERM/SIGINT，超时 25 秒再 SIGKILL），避免遗留僵尸进程占卡。"""
    if proc is None:
        return
    try:
        os.killpg(proc.pid, graceful_signal)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_signature(suite, engine, model_asset, case_dict, rep, requests):
    """构造用于 --resume 断点续跑去重的稳定签名（基于配置而非目录路径）。"""
    req_key = None if case_dict.get("quality") else requests
    return json.dumps(
        {
            "suite": suite,
            "engine": engine,
            "model": model_asset,
            "case": case_dict,
            "rep": rep,
            "requests": req_key,
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def completed_ok_runs(raw_dir):
    """扫描 results/<project>/raw/*/manifest.json，返回所有 status=='ok' 的运行签名 -> run_id 映射。"""
    matched = {}
    if not raw_dir.is_dir():
        return matched
    for manifest_path in sorted(raw_dir.glob("*/manifest.json")):
        try:
            data = read(manifest_path)
        except (OSError, ValueError):
            continue
        if data.get("status") != "ok":
            continue
        case_dict = data.get("case")
        if not isinstance(case_dict, dict):
            continue
        sig = run_signature(
            data.get("suite"),
            data.get("engine"),
            data.get("model"),
            case_dict,
            data.get("rep"),
            data.get("requests"),
        )
        matched[sig] = data.get("run_id") or manifest_path.parent.name
    return matched


def progress_log(a, message):
    """进度日志不参与 SSE 请求处理；可通过 --no-progress 关闭。"""
    if not a.no_progress:
        print(message, flush=True)


def watch_requests(path, total, done):
    """独立线程增量读取已落盘的 JSONL，不改动压测客户端的计时和调度。"""
    completed = errors = mismatches = 0
    offset = 0
    pending = b""
    started = time.monotonic()
    def refresh():
        nonlocal completed, errors, mismatches, offset, pending
        try:
            with path.open("rb") as f:
                f.seek(offset)
                data = f.read()
                offset = f.tell()
        except FileNotFoundError:
            return
        lines = (pending + data).split(b"\n")
        pending = lines.pop()
        for line in lines:
            if line:
                row = json.loads(line)
                completed += 1
                errors += row.get("error") is not None
                mismatches += bool(row.get("length_mismatch"))
    def report():
        elapsed = time.monotonic() - started
        filled = min(24, int(24 * completed / total)) if total else 0
        bar = "#" * filled + "-" * (24 - filled)
        print(f"  Requests [{bar}] {completed}/{total} "
              f"errors={errors} mismatches={mismatches} elapsed={elapsed:.1f}s", flush=True)
    try:
        while not done.wait(2):
            refresh()
            report()
        refresh()
        report()
    except (OSError, ValueError) as exc:
        print(f"  Progress monitor unavailable: {exc}", file=sys.stderr, flush=True)


def run(a, case, rep, project):
    """执行单次隔离实验（对应 1 个 Case × 1 次 repeat），返回该次运行是否完全通过（status == 'ok'）。"""
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S}-{a.engine}-{case.name}-c{case.concurrency}-r{rep}-{uuid.uuid4().hex[:8]}"
    out = (ROOT / "results" / project / "raw" / run_id).resolve()
    out.mkdir(parents=True, exist_ok=False)
    url = f"http://127.0.0.1:{a.port}"
    server_cmd = server_command(a.engine, a.model, a.port, case)
    if case.profile:
        # p2-profile 套件使用 Nsight Systems 包裹服务进程，采集 CUDA/NVTX/OSRT trace
        server_cmd = ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=none",
                      "--force-overwrite=false", "--output", str(out / "trace"), *server_cmd]
    manifest = {"run_id": run_id, "started_utc": now.isoformat(), "suite": a.suite, "engine": a.engine,
                "model_path": str(a.model), "model": read(a.model / "asset.json"), "dtype": "bfloat16",
                "suite_args": sys.argv[1:], "case": asdict(case), "rep": rep, "gpu_index": a.gpu,
                "ttft_slo_ms": a.ttft_slo, "tpot_slo_ms": a.tpot_slo,
                "request_timeout_s": a.request_timeout, "server_cmd": server_cmd,
                "requests": a.requests, "status": "starting"}
    dump(out / "manifest.json", manifest)
    server = monitor = sampler = None
    sampling_done = threading.Event()
    progress_log(a, f"  [Preflight] {out}")
    try:
        # 1) 构造隔离环境变量，锁定单卡并强制离线模式（不访问外网）
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(a.gpu), "HF_HUB_OFFLINE": "1", **case.env}
        bin_dir = engine_bin_dir(a.engine)
        # 2) 记录当前环境的依赖锁与 GPU 静态信息
        with (out / "pip-freeze.txt").open("w", encoding="utf-8") as sink:
            subprocess.run([str(bin_dir / "python"), "-m", "pip", "freeze"], stdout=sink, check=True, timeout=60)
        subprocess.run(["nvidia-smi", "-i", str(a.gpu), "-q", "-f", str(out / "gpu-info.txt")],
                       check=True, timeout=15)
        # 3) 加载并校验 warmup 与正式工作负载的 SHA-256 及模型版本一致性
        warm_path = a.workloads / "warmup.jsonl"
        warmup = load_workload(warm_path)
        manifest["warmup_sha256"] = sha256(warm_path)
        manifest["warmup_metadata"] = read(warm_path.with_suffix(".meta.json"))
        limit = 8 if case.profile else a.requests
        if not (case.official or case.quality):
            path = a.workloads / f"{case.workload}.jsonl"
            rows = load_workload(path)[:limit]
            if len(rows) < limit:
                raise ValueError(f"{path} contains fewer than {limit} requests")
            manifest["workload_file"] = str(path)
            manifest["workload_sha256"] = sha256(path)
            manifest["workload_metadata"] = read(path.with_suffix(".meta.json"))
        for meta_key, hash_key in (("warmup_metadata", "warmup_sha256"), ("workload_metadata", "workload_sha256")):
            if meta_key in manifest:
                meta = manifest[meta_key]
                if meta["sha256"] != manifest[hash_key]:
                    raise ValueError(f"{meta_key} checksum mismatch")
                if meta["model_asset"] != manifest["model"]:
                    # 仅在 p2-quant 且显式允许复用基座 tokenizer 时放行，但仍强制逐文件校验 tokenizer 哈希
                    if not a.allow_base_tokenizer or a.suite != "p2-quant":
                        raise ValueError(f"{meta_key} model revision mismatch")
                    for name in ("tokenizer.json", "tokenizer_config.json"):
                        if sha256(Path(meta["model"]) / name) != sha256(a.model / name):
                            raise ValueError(f"Quantized checkpoint has different {name}")
        dump(out / "manifest.json", manifest)
        # 4) 检查目标 GPU 是否空闲、端口是否未被占用
        active = subprocess.check_output(["nvidia-smi", "-i", str(a.gpu), "--query-compute-apps=pid",
                                          "--format=csv,noheader,nounits"], text=True, timeout=15)
        pids = [line.strip() for line in active.splitlines() if line.strip().isdigit()]
        if pids:
            raise RuntimeError(f"GPU {a.gpu} already has compute processes: {', '.join(pids)}")
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", a.port))
        # 5) 启动 200ms 周期的 nvidia-smi 监控与推理服务进程
        with (out / "gpu.csv").open("w", encoding="utf-8") as gpu, (out / "server.log").open("w", encoding="utf-8") as log:
            monitor = subprocess.Popen(["nvidia-smi", "-i", str(a.gpu),
                "--query-gpu=timestamp,index,name,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm",
                "--format=csv,noheader,nounits", "-lms", "200"], stdout=gpu, stderr=log, start_new_session=True)
            progress_log(a, "  [Startup] Loading inference server...")
            started = time.monotonic()
            server = subprocess.Popen(server_cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            wait_ready(server, url, a.startup_timeout)
            manifest["startup_s"] = time.monotonic() - started
            progress_log(a, f"  [Ready] startup={manifest['startup_s']:.1f}s")
            # 6) 先执行短请求 warmup；若是热缓存对照（case.hot），再额外发 1 条共享前缀请求预热缓存
            for label, inputs in [("warmup", warmup)] + ([("preheat", [next(r for r in rows if r["shared_prefix"])])]
                                                       if case.hot else []):
                progress_log(a, f"  [{label}] {len(inputs)} requests")
                result = asyncio.run(benchmark(inputs, out / f"{label}.jsonl", url, 1, "closed"))
                if result["errors"] or result["mismatches"]:
                    raise RuntimeError(f"{label} protocol failed: {result}")
            # 7) 记录压测前 Prometheus 指标，并启动后台线程每秒采样 KV 使用率与队列长度
            metrics(url, out / "metrics-before.prom")
            def sample_metrics():
                while not sampling_done.wait(1):
                    try:
                        snapshot = get(url + "/metrics").decode()
                    except (OSError, ValueError):
                        continue
                    with (out / "metrics-samples.jsonl").open("a", encoding="utf-8") as sink:
                        gauges = [line for line in snapshot.splitlines() if line.startswith((
                            "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "vllm:num_requests_waiting",
                            "vllm:num_requests_running", "sglang:token_usage", "sglang:num_queue_reqs"))]
                        sink.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "gauges": gauges}) + "\n")
            sampler = threading.Thread(target=sample_metrics, daemon=True)
            progress_log(a, "  [Measurement] Starting benchmark...")
            manifest["measurement_start_local"] = datetime.now().isoformat(timespec="milliseconds")
            sampler.start()
            # 8) 按 Case 类型执行正式压测（官方 CLI / 质量题集 / 统一 SSE 客户端）
            try:
                if case.official:
                    progress_log(a, "  [Official benchmark] See client.log for live output")
                    cmd = official_command(a, case, out, url)
                    manifest["client_cmd"] = cmd
                    with (out / "client.log").open("w", encoding="utf-8") as log:
                        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=a.run_timeout)
                    data = read(out / "official.json")
                    completed = data.get("completed", 0)
                    lengths = data.get("output_lens", [])
                    result = {"requests": a.requests, "errors": max(0, a.requests - completed),
                              "mismatches": sum(n > 0 and n != 128 for n in lengths)}
                elif case.quality:
                    progress_log(a, "  [Quality] Running fixed tasks...")
                    cmd = [sys.executable, str(ROOT / "scripts/quality.py"), "--model", str(a.model),
                           "--port", str(a.port), "--output", str(out / "quality")]
                    manifest["client_cmd"] = cmd
                    subprocess.run(cmd, check=True, timeout=a.run_timeout)
                    quality_rows = read(out / "quality/quality.json")["cases"]
                    result = {"requests": len(quality_rows), "errors": sum(bool(r.get("error")) for r in quality_rows),
                              "mismatches": 0}
                else:
                    mode = "trace" if case.trace else "rate" if case.rate else "closed"
                    async def measure():
                        return await asyncio.wait_for(benchmark(rows, out / "requests.jsonl", url,
                            case.concurrency, mode, case.rate, timeout=a.request_timeout), timeout=a.run_timeout)
                    progress_done = threading.Event()
                    watcher = None
                    if not a.no_progress:
                        watcher = threading.Thread(
                            target=watch_requests,
                            args=(out / "requests.jsonl", len(rows), progress_done),
                            daemon=True)
                        watcher.start()
                    try:
                        result = asyncio.run(measure())
                    finally:
                        progress_done.set()
                        if watcher:
                            watcher.join(timeout=3)
                manifest.update(result)
                manifest["status"] = "degraded" if result["errors"] or result["mismatches"] else "ok"
            finally:
                manifest["measurement_end_local"] = datetime.now().isoformat(timespec="milliseconds")
                sampling_done.set()
                if sampler:
                    sampler.join(timeout=4)
                metrics(url, out / "metrics-after.prom")
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    except KeyboardInterrupt:
        manifest.update(status="interrupted", error="KeyboardInterrupt")
        raise
    finally:
        progress_log(a, "  [Cleanup] Stopping server and GPU monitor...")
        # 9) 无论成功与否，确保停止服务与 GPU 监控进程，并落盘最终 manifest.json
        try:
            # nsys profile 需要 SIGINT 才会正常刷出 .nsys-rep 文件
            stop(server, signal.SIGINT if case.profile else signal.SIGTERM)
        finally:
            stop(monitor)
            manifest["ended_utc"] = datetime.now(timezone.utc).isoformat()
            if case.profile:
                traces = sorted(str(p) for p in out.glob("*.nsys-rep"))
                manifest["profile_traces"] = traces
                if not traces and manifest["status"] == "ok":
                    manifest.update(status="failed", error="Nsight did not export an .nsys-rep file")
            dump(out / "manifest.json", manifest)
            print(f"{manifest['status']}: {out}", flush=True)
    return manifest["status"] == "ok"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=SUITES, help="要执行的实验套件名")
    p.add_argument("--engine", choices=["hf", "vllm", "sglang"], required=True, help="推理引擎")
    p.add_argument("--model", type=lambda v: Path(v).resolve(), required=True, help="本地模型快照目录")
    p.add_argument("--workloads", type=lambda v: Path(v).resolve(), required=True, help="工作负载目录")
    p.add_argument("--project", choices=["project1", "project2"], help="结果归属项目（默认按套件前缀自动判断）")
    p.add_argument("--port", type=int, default=8000, help="本机回环服务端口")
    p.add_argument("--gpu", type=int, default=0, help="使用的 GPU 编号（PCI_BUS_ID 顺序）")
    p.add_argument("--requests", type=int, help="每次运行的请求条数（smoke 默认 4，其余默认 100）")
    p.add_argument("--repeats", type=int, help="重复运行次数（smoke/quality/profile 默认 1，其余默认 3）")
    p.add_argument("--rps", type=float, nargs="+", help="p1-rate / p2-rate 使用的到达速率列表（req/s）")
    p.add_argument("--backend", action="append", default=[],
                   help="p2-execution / p2-profile 额外对照的 vLLM attention backend 名称")
    p.add_argument("--tuned", action="append", default=[], help="p2-validate 传入的调优参数（如 --tuned=--max-num-seqs=32）")
    p.add_argument("--quant", choices=["awq", "gptq"], help="p2-quant / quality 指定的量化格式")
    p.add_argument("--allow-base-tokenizer", action="store_true", help="p2-quant 跨量化权重复用基座 workload 时启用")
    p.add_argument("--ttft-slo", type=float, default=1000, help="Goodput 计算的 TTFT SLO 阈值（ms）")
    p.add_argument("--tpot-slo", type=float, default=80, help="Goodput 计算的 TPOT SLO 阈值（ms/token）")
    p.add_argument("--startup-timeout", type=int, default=420, help="服务启动就绪超时时间（秒）")
    p.add_argument("--run-timeout", type=int, default=1800, help="单次压测超时时间（秒）")
    p.add_argument("--request-timeout", type=float, default=600, help="单条请求 HTTP 超时时间（秒）")
    p.add_argument("--continue-on-failure", action="store_true", help="某个 Case 失败时继续执行后续 Case")
    p.add_argument("--resume", action="store_true", help="断点续跑：自动跳过 results/<project>/raw 下已完成(status=ok)的同配置运行")
    p.add_argument("--dry-run", action="store_true", help="仅打印展开后的命令，不实际启动服务（可在 Windows 预检）")
    p.add_argument("--no-progress", action="store_true", help="关闭新增进度日志与请求监控")
    a = p.parse_args()
    if a.requests is None:
        a.requests = 4 if a.suite == "smoke" else 100
    if a.repeats is None:
        a.repeats = 1 if a.suite in ("smoke", "quality", "p2-profile") else 3
    if (a.suite.startswith("p2-") and a.engine != "vllm" or not 0 < a.port <= 65535 or a.gpu < 0 or
            min(a.requests, a.repeats, a.startup_timeout, a.run_timeout) < 1 or
            any(not 0 < value < math.inf for value in [a.ttft_slo, a.tpot_slo, a.request_timeout, *(a.rps or [])])):
        p.error("Invalid engine, port, request/repeat count, timeout, or SLO/RPS")
    if any(not re.fullmatch(r"[A-Za-z0-9_]+", name) for name in a.backend):
        p.error("Backend names must contain letters, digits, or underscores")
    if a.quant and (a.suite not in ("p2-quant", "quality") or a.engine != "vllm"):
        p.error("--quant requires a vLLM quantization or quality suite")
    # 白名单限制 --tuned 可传参数，防止意外覆盖 host/port/dtype 等编排托管参数
    allowed_tuning = {"--max-num-seqs", "--max-num-batched-tokens", "--gpu-memory-utilization",
                      "--enable-prefix-caching", "--no-enable-prefix-caching", "--enforce-eager"}
    if any(flag.split("=")[0] not in allowed_tuning or ("=" not in flag and flag in {
            "--max-num-seqs", "--max-num-batched-tokens", "--gpu-memory-utilization"}) for flag in a.tuned):
        p.error("Use allowed tuning flags, with --tuned=--name=value for values")
    try:
        cases = matrix(a.suite, a.engine, a.rps, a.backend, a.tuned,
                       ("--quantization", a.quant) if a.quant else ())
    except ValueError as exc:
        p.error(str(exc))
    if a.dry_run:
        for case in cases:
            print(case, shlex.join(server_command(a.engine, a.model, a.port, case)))
            if case.official:
                print(shlex.join(official_command(a, case, Path("RUN_DIR"), f"http://127.0.0.1:{a.port}")))
        return
    if os.name != "posix" or not shutil.which("nvidia-smi"):
        p.error("Real runs require Linux and nvidia-smi")
    if any(c.profile for c in cases) and not shutil.which("nsys"):
        p.error("Install Nsight Systems CLI (nsys) for p2-profile")
    project = a.project or ("project2" if a.suite.startswith("p2-") else "project1")
    prior_ok = {}
    model_asset = None
    if a.resume:
        model_asset = read(a.model / "asset.json")
        prior_ok = completed_ok_runs(ROOT / "results" / project / "raw")
    failures = completed = skipped = executed = 0
    total = len(cases) * a.repeats
    started = time.monotonic()
    progress_log(a, f"[{a.engine}] suite={a.suite} cases={len(cases)} repeats={a.repeats} total={total}"
                 + (" (resume enabled)" if a.resume else ""))
    for rep in range(1, a.repeats + 1):
        for case in cases:
            if a.resume:
                expected_reqs = 8 if case.profile else a.requests
                sig = run_signature(a.suite, a.engine, model_asset, asdict(case), rep, expected_reqs)
                if sig in prior_ok:
                    completed += 1
                    skipped += 1
                    progress_log(a, f"[{a.engine}] Skip {completed}/{total} "
                                 f"case={case.name} workload={case.workload} "
                                 f"concurrency={case.concurrency} repeat={rep}/{a.repeats} "
                                 f"(matched {prior_ok[sig]})")
                    continue
            progress_log(a, f"[{a.engine}] Run {completed + 1}/{total} "
                         f"case={case.name} workload={case.workload} "
                         f"concurrency={case.concurrency} repeat={rep}/{a.repeats}")
            ok = run(a, case, rep, project)
            completed += 1
            executed += 1
            failures += not ok
            elapsed = time.monotonic() - started
            filled = int(24 * completed / total)
            bar = "#" * filled + "-" * (24 - filled)
            eta = f"{elapsed / executed * (total - completed):.1f}s" if executed else "n/a"
            progress_log(a, f"[{a.engine}] [{bar}] {completed}/{total} "
                         f"ok={completed - failures - skipped} skipped={skipped} failed={failures} "
                         f"elapsed={elapsed:.1f}s ETA~{eta}")
            if not ok and not a.continue_on_failure:
                raise SystemExit(1)
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
