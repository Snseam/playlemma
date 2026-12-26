"""Batched GPU distillation with the frozen PP45 grouped teacher labels.

The per-action backward signal matches challenge.fit and compact.light. The
AMP forward is optional. Training writes a new directory and never changes a
frozen model. No match/confirmation records are loaded for model selection.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import ctypes as C
import json
from math import sqrt
from pathlib import Path
import platform
import time

BASE = Path(__file__).resolve().parents[1]
SHAPES = {"large": (384, 128, 64, 32, 1), "small": (384, 64, 32, 16, 1)}
SEEDS = {"large": 701923, "small": 773081}
RATES = (.0015, .001, .0007, .0005, .00035, .00025, .00016, .0001, .00007, .00005)


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read_shard(cache, name):
    import numpy as np
    source = Path(cache) / (name + ".bin")
    capacity = source.stat().st_size // 96 + 1
    x = np.zeros((capacity, 384), dtype="f")
    y = np.empty(capacity, dtype="f")
    sizes = np.empty(capacity, dtype="i")
    reader = C.CDLL(str(Path(cache) / "reader.so")).readgroups
    reader.argtypes = [C.c_char_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int]
    reader.restype = C.c_int
    groups = reader(bytes(source), x.ctypes.data, y.ctypes.data, sizes.ctypes.data, capacity)
    if groups <= 0:
        raise ValueError((source, groups))
    sizes = sizes[:groups].copy()
    count = int(sizes.sum())
    if count * 96 + groups * 2 != source.stat().st_size:
        raise ValueError("Corrupt group records")
    return x[:count], y[:count], sizes


def initial_parameters(shape, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    result = []
    for i, j in zip(shape, shape[1:]):
        result.extend([rng.normal(0, sqrt(1.7 / i), (i, j)).astype("f"), np.zeros(j, "f")])
    return result


def model_from_parameters(params, device="cpu"):
    import torch
    layers = []
    for index in range(0, len(params), 2):
        w, b = params[index:index + 2]
        layer = torch.nn.Linear(w.shape[0], w.shape[1], device=device)
        with torch.no_grad():
            layer.weight.copy_(torch.as_tensor(w.T, device=device))
            layer.bias.copy_(torch.as_tensor(b, device=device))
        layers.append(layer)
        if index + 2 < len(params):
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers)


def parameters_from_model(model):
    import torch
    result = []
    for layer in model:
        if isinstance(layer, torch.nn.Linear):
            result.extend([layer.weight.detach().float().cpu().numpy().T.copy(),
                           layer.bias.detach().float().cpu().numpy().copy()])
    return result


def export(model, path):
    data = b"".join(p.astype("<f4").tobytes() for p in parameters_from_model(model))
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(path)
    return sha256(data).hexdigest()


def backward_signal(pred, targets, features, counts):
    """Exact original injected gradient, including its action-varying weights.

    A plain weighted centered-MSE autograd expression would add an unwanted
    derivative of the group mean when feature weights differ across actions.
    """
    import torch
    with torch.no_grad():
        pred = pred.detach().float().reshape(-1)
        targets = targets.float().reshape(-1)
        counts = counts.long()
        ids = torch.repeat_interleave(torch.arange(len(counts), device=pred.device), counts)
        diff = pred - targets
        means = torch.zeros(len(counts), device=pred.device).scatter_add_(0, ids, diff) / counts
        centered = diff - means[ids]
        weights = 1 + .32 * features[:, 381].float() + .30 * features[:, 249:256].float().sum(1)
        return (diff + 2 * centered) * weights / counts[ids] / len(counts)


def numpy_signal(pred, target, x, sizes):
    import numpy as np
    sizes = np.asarray(sizes)
    offsets = np.cumsum(sizes) - sizes
    diff = np.asarray(pred).reshape(-1) - np.asarray(target).reshape(-1)
    centered = diff - np.repeat(np.add.reduceat(diff, offsets) / sizes, sizes)
    return ((diff + 2 * centered) * (1 + .32 * x[:, 381] + .30 * x[:, 249:256].sum(1))
            / np.repeat(sizes, sizes) / len(sizes)).astype("f")


def device_shard(data, device):
    import numpy as np
    import torch
    x, y, sizes = data
    offsets = np.r_[0, np.cumsum(sizes, dtype="int64")]
    return (torch.as_tensor(x, device=device), torch.as_tensor(y, device=device),
            torch.as_tensor(sizes.astype("int64"), device=device), offsets)


def metrics(target, prediction, sizes):
    import numpy as np
    target, prediction = np.asarray(target).ravel(), np.asarray(prediction).ravel()
    starts = np.cumsum(sizes) - sizes
    chosen = np.array([a + prediction[a:a+n].argmax() for a, n in zip(starts, sizes)])
    best = np.maximum.reduceat(target, starts)
    regret = best - target[chosen]
    # Preserve the archived label ordering convention for this diagnostic.
    top5 = np.add.reduceat((prediction > np.repeat(prediction[starts], sizes)).astype("i"), starts) < 5
    return dict(groups=len(sizes), mse=float(((target-prediction)**2).mean()),
                optimal=float((regret < 1e-6).mean()), regret=float(regret.mean()),
                top5=float(top5.mean()))


def evaluate(model, data, device, rows_per_batch=65536):
    import numpy as np
    import torch
    x, y, sizes = data
    predictions = []
    model.eval()
    with torch.inference_mode():
        for first in range(0, len(x), rows_per_batch):
            tensor = torch.as_tensor(x[first:first+rows_per_batch], device=device)
            predictions.append(model(tensor).float().cpu().numpy().ravel())
    result = metrics(y, np.concatenate(predictions), sizes)
    model.train()
    return result


def fit(args):
    import numpy as np
    import torch
    if args.precision == "amp" and not args.device.startswith("cuda"):
        raise ValueError("AMP requires a CUDA device")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    shape = SHAPES[args.shape]
    seed = SEEDS[args.shape] if args.seed is None else args.seed
    rng = np.random.default_rng(seed)
    # Consume initialization values with exactly the same RNG as the reference.
    initial = []
    for i, j in zip(shape, shape[1:]):
        initial.extend([rng.normal(0, sqrt(1.7 / i), (i, j)).astype("f"), np.zeros(j, "f")])
    model = model_from_parameters(initial, device)
    args.out.mkdir(parents=True, exist_ok=False)
    cache = args.cache.resolve()
    sources = [cache / ("data"+str(i)+".bin") for i in range(args.shards)] + [cache / "smoke.bin"]
    report = dict(architecture=shape, seed=seed, device=str(device), precision=args.precision,
                  torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                  batch_groups=args.batch_groups, resident=args.resident, shards={}, curve=[],
                  selection="minimum validation regret on smoke.bin, no match or confirmation records",
                  optimizer="Adam, bias-adjusted epsilon reproduces the original update",
                  objective="original injected position-balanced relative gradient", sources={})
    for path in sources:
        with path.open("rb") as f:
            digest = sha256()
            for chunk in iter(lambda: f.read(4*1024*1024), b""):
                digest.update(chunk)
        report["sources"][path.name] = dict(bytes=path.stat().st_size, sha256=digest.hexdigest())
    validation = read_shard(cache, "smoke")
    report["initial"] = evaluate(model, validation, device, args.eval_rows)
    optimizer = torch.optim.Adam(model.parameters(), lr=RATES[0], eps=1e-8, foreach=device.type != "cuda",
                                 fused=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "amp")
    resident = {}
    load_start = time.perf_counter()
    if args.resident == "all":
        for index in range(args.shards):
            data = read_shard(cache, "data"+str(index))
            resident[index] = device_shard(data, device)
            report["shards"][str(index)] = [len(data[2]), len(data[1])]
            del data
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    report["resident_load_seconds"] = time.perf_counter() - load_start
    step = 0
    total = time.perf_counter()
    for epoch in range(args.epochs):
        lr = RATES[min(epoch, len(RATES)-1)]
        epoch_start = time.perf_counter()
        rows_seen = groups_seen = 0
        skipped_before = scaler.get_scale()
        for index in rng.permutation(args.shards):
            index = int(index)
            if index in resident:
                x, y, ns, offsets = resident[index]
            else:
                data = read_shard(cache, "data"+str(index))
                report["shards"][str(index)] = [len(data[2]), len(data[1])]
                x, y, ns, offsets = device_shard(data, device)
                del data
            for begin in rng.permutation(np.arange(0, len(ns), args.batch_groups)):
                end = min(int(begin)+args.batch_groups, len(ns))
                first, last = int(offsets[begin]), int(offsets[end])
                features, targets, counts = x[first:last], y[first:last], ns[begin:end]
                optimizer.zero_grad(set_to_none=True)
                ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if args.precision == "amp" else nullcontext()
                with ctx:
                    prediction = model(features).reshape(-1)
                gradient = backward_signal(prediction, targets, features, counts)
                scaler.scale(prediction).backward(gradient)
                step += 1
                optimizer.param_groups[0].update(lr=lr, eps=1e-8/sqrt(1-.999**step))
                scaler.step(optimizer)
                scaler.update()
                rows_seen += last-first
                groups_seen += end-int(begin)
            if args.resident != "all":
                del x, y, ns
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.perf_counter()-epoch_start
        validation_start = time.perf_counter()
        row = dict(epoch=epoch+1, lr=lr, **evaluate(model, validation, device, args.eval_rows))
        row.update(train_seconds=train_seconds, rows=rows_seen, training_groups=groups_seen,
                   rows_per_second=rows_seen/train_seconds, validation_seconds=time.perf_counter()-validation_start,
                   scaler_scale=scaler.get_scale(), scale_before_epoch=skipped_before)
        file = args.out / (args.shape+"-"+str(epoch+1)+".bin")
        row.update(file=file.name, sha256=export(model, file))
        report["curve"].append(row)
        report["selected"] = min(report["curve"], key=lambda r: r["regret"])
        report["total_seconds"] = time.perf_counter()-total
        if device.type == "cuda":
            report["gpu"] = torch.cuda.get_device_name(device)
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        atomic_json(args.out / "report.json", report)
        print(json.dumps(row), flush=True)
    return report


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--shape", choices=SHAPES, default="large")
    ap.add_argument("--cache", type=Path, default=BASE/"challenge"/"cache")
    ap.add_argument("--out", type=Path, default=BASE/"gpu_data"/"distill")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--shards", type=int, default=5)
    ap.add_argument("--batch-groups", type=int, default=4096)
    ap.add_argument("--precision", choices=["fp32", "amp"], default="amp")
    ap.add_argument("--resident", choices=["all", "shard"], default="shard")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cpu-threads", type=int, default=2)
    ap.add_argument("--eval-rows", type=int, default=65536)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    if min(args.epochs, args.shards, args.batch_groups, args.cpu_threads, args.eval_rows) < 1:
        ap.error("Counts must be positive")
    fit(args)


if __name__ == "__main__":
    main()
