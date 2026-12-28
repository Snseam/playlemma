"""Strict held-out acceptance benchmark suite for PlayLemma DDZ54-V9.0.

Uses strictly untouched held-out seeds 230000001..230000512 (zero overlap with
training 200000001.., validation 210000001.., dev 220000001.., or any historical suite).
"""
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import hashlib
import json
from pathlib import Path
import time

from research.doudizhu.v9.eval_arena import (
    SearchConfig,
    build_v9_lib,
    run_independent_bid_match,
    run_swap_match,
)

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "engines/doudizhu/v9_weights.bin"
CONFIG = ROOT / "engines/doudizhu/v9_config.json"
OUT = ROOT / "benchmarks/doudizhu/v9_acceptance.json"
HELD_OUT_START = 230000001


def _load_cfg(lib):
    cfg = SearchConfig()
    lib.ddz_v9_get_config(ct.byref(cfg))
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    for k, v in data.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def _run_job(job):
    tag, kind, a, b, start, deals, bid_src = job
    lib = build_v9_lib(WEIGHTS)
    cfg = _load_cfg(lib)
    if kind == "swap":
        res = run_swap_match(a, b, start, deals, bid_src, lib, cfg, cfg)
    else:
        res = run_independent_bid_match(a, b, start, deals, lib, cfg, cfg)
    res["tag"] = tag
    return res


def main():
    t0 = time.perf_counter()
    # Pre-build shared lib once before spawning workers
    build_v9_lib(WEIGHTS)

    jobs = [
        ("v9_std_vs_v41_swap512", "swap", "v9-standard", "v4.1", HELD_OUT_START, 512, "a"),
        ("v9_fast_vs_v1_swap512", "swap", "v9-fast", "v1", HELD_OUT_START, 512, "a"),
        ("v9_fast_vs_v41_swap512", "swap", "v9-fast", "v4.1", HELD_OUT_START, 512, "a"),
        ("v9_std_vs_v9_fast_swap512", "swap", "v9-standard", "v9-fast", HELD_OUT_START, 512, "a"),
        ("v9_std_vs_v41_full3_128", "full3", "v9-standard", "v4.1", HELD_OUT_START, 128, ""),
        ("v9_std_vs_hd_swap512", "swap", "v9-standard", "hd-bid123", HELD_OUT_START, 512, "hd-bid123"),
        ("v9_fast_vs_hd_swap512", "swap", "v9-fast", "hd-bid123", HELD_OUT_START, 512, "hd-bid123"),
        ("v9_std_vs_resnet_swap256", "swap", "v9-standard", "resnet", HELD_OUT_START, 256, "a"),
        ("v9_std_vs_fpdou_swap256", "swap", "v9-standard", "fpdou-score", HELD_OUT_START, 256, "a"),
    ]

    # Run 4 workers in parallel (keeps CPU cool & RAM < 1.5 GB)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_job, jobs))

    report = {
        "version": "DDZ54-V9.0",
        "rules": "DDZ54-call-v1",
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "weights_bytes": WEIGHTS.stat().st_size,
        "config": json.loads(CONFIG.read_text(encoding="utf-8")),
        "seed_partition": {
            "train_stage1": "200000001..200024576 (24,576 games)",
            "train_dagger": "200030001..200038192, 200050001..200058192 (16,384 games)",
            "train_bid_cf": "200040001..200043072 (3,072 deals x 16 CRN worlds)",
            "validation": "210000001..210001024 (1,024 games)",
            "dev_tuning": "220000001..220000512 (512 deals)",
            "held_out_acceptance": "230000001..230000512 (512 deals = 1,024 games)",
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "matchups": {r["tag"]: r for r in results},
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nALL {len(results)} HELD-OUT ACCEPTANCE BENCHMARKS FINISHED in {report['elapsed_sec']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
