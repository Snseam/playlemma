"""Independent PP45 opening-world counter. Python stdlib + installed OpenCL 1.2 driver."""
import argparse
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

WORLDS = math.comb(30, 15)
WIDTH = 32
GROUP = 128
N = 1 << 15
SOURCE = rb"""
// Each 4-bit digit counts physical cards of one rank. There is no carry
// across digits, even after adding 8 - threshold. A 2 cannot join a run.
#define HI 0x8888888888888UL
#define ONES 0x1111111111111UL
inline uint replies(ulong x, ulong threshold, int len, ulong ends, ulong bombs) {
    ulong hits = (x + threshold) & HI;
    ulong tails = hits;
    for (int j = 1; j < len; ++j) tails = (tails << 4) & hits;
    return ((tails & ends) | ((x + 4*ONES) & bombs)) != 0;
}
__kernel void prepare(__global const uint4 *pairs, __constant ulong *cards,
                      __global ulong2 *sums) {
    uint i = get_global_id(0), mask = pairs[i].x;
    ulong2 s = (ulong2)(0,0);
    for (uint j=0; j<15; ++j)
        if (mask & (1U<<j)) s += (ulong2)(cards[j],cards[j+15]);
    sums[i] = s;
}
__kernel void count(__global const uint4 *pairs, __global const ulong2 *sums,
                    __global uint4 *results, ulong total, ulong threshold,
                    int len, ulong ends, ulong bombs) {
    uint tid = get_global_id(0), i = tid/32, lid = get_local_id(0);
    uint4 p = pairs[i];
    ulong lo = sums[i].x;
    uint4 r = (uint4)(0,0,0,0);
    for (uint j = p.y + (tid % 32); j < p.z; j += 32) {
        ulong x = lo + sums[j].y;
        uint a = replies(x,threshold,len,ends,bombs);
        uint b = replies(total-x,threshold,len,ends,bombs);
        r += (uint4)(a, b, a & b, 1);
    }
    __local uint4 tmp[128];
    tmp[lid] = r;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint d=64; d>0; d>>=1) {
        if (lid < d) tmp[lid] += tmp[lid+d];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!lid) results[get_group_id(0)] = tmp[0];
}
__kernel void reduce(__global const uint4 *results, __global uint4 *totals) {
    uint i = get_global_id(0);
    uint4 s = (uint4)(0,0,0,0);
    for (uint j=i; j<8192; j+=128) s += results[j];
    totals[i] = s;
}
"""


def check(code):
    if code:
        raise RuntimeError(f"OpenCL status {code}")


def open_driver():
    if os.name == "nt":
        return c.WinDLL("OpenCL.dll")
    if sys.platform == "darwin":
        return c.CDLL("/System/Library/Frameworks/OpenCL.framework/OpenCL")
    return c.CDLL("libOpenCL.so.1")


def devices(api):
    count = c.c_uint()
    check(api.clGetPlatformIDs(0, None, c.byref(count)))
    platforms = (c.c_void_p * count.value)()
    check(api.clGetPlatformIDs(count, platforms, None))
    for platform in platforms:
        ids = (c.c_void_p * 32)()
        status = api.clGetDeviceIDs(c.c_void_p(platform), c.c_ulonglong(4), 32, ids, c.byref(count))
        if status == -1:
            continue
        check(status)
        for value in ids[:count.value]:
            name = c.create_string_buffer(256)
            dev = c.c_void_p(value)
            check(api.clGetDeviceInfo(dev, 0x102B, c.c_size_t(256), name, None))
            yield name.value.decode(), dev


def partitions():
    # Pair each physical 15-bit mask with exactly the partners of size 15-k.
    masks = sorted(range(N), key=int.bit_count)
    offsets = [0]
    for k in range(16):
        offsets.append(offsets[-1] + math.comb(15, k))
    for mask in masks:
        other = 15 - mask.bit_count()
        yield mask, offsets[other], offsets[other+1], 0


class Counter:
    def __init__(self, match):
        self.api = open_driver()
        self.objects = []
        found = {name: device for name, device in devices(self.api) if match in name}
        if len(found) != 1:
            raise RuntimeError(f"Expected one GPU matching {match!r}, found {list(found)}")
        self.name, self.device = next(iter(found.items()))
        self.ctx = self.create("Context", None, 1, c.byref(self.device), None, None)
        self.queue = self.create("CommandQueue", self.ctx, self.device, c.c_ulonglong(0))
        program = self.create("ProgramWithSource", self.ctx, 1, c.byref(c.c_char_p(SOURCE)), None)
        status = self.api.clBuildProgram(program, 1, c.byref(self.device), b"-cl-std=CL1.2", None, None)
        if status:
            log = c.create_string_buffer(8192)
            self.api.clGetProgramBuildInfo(program, self.device, 0x1183, c.sizeof(log), log, None)
            raise RuntimeError(f"OpenCL build {status}: {log.value!r}")
        self.prepare, self.count, self.reduce = (
            self.create("Kernel", program, name) for name in (b"prepare", b"count", b"reduce"))
        self.pairs, self.cards, self.sums, self.results, self.totals = (
            self.create("Buffer", self.ctx, c.c_ulonglong(1), c.c_size_t(n), None)
            for n in (N*16, 30*8, N*16, N*WIDTH//GROUP*16, GROUP*16))
        self.transfer(self.pairs, (c.c_uint * (N*4))(*(x for p in partitions() for x in p)))

    def create(self, kind, *args):
        fn = getattr(self.api, "clCreate"+kind)
        fn.restype = c.c_void_p
        err = c.c_int()
        obj = c.c_void_p(fn(*args, c.byref(err)))
        check(err.value)
        release = {"Buffer": "MemObject", "ProgramWithSource": "Program"}.get(kind, kind)
        self.objects.append((getattr(self.api, "clRelease"+release), obj))
        return obj

    def close(self):
        while self.objects:
            release, obj = self.objects.pop()
            check(release(obj))

    def transfer(self, buffer, array, *, read=False):
        api = self.api
        fn = api.clEnqueueReadBuffer if read else api.clEnqueueWriteBuffer
        check(fn(self.queue, buffer, 1, c.c_size_t(0), c.c_size_t(c.sizeof(array)), array, 0, None, None))

    def run(self, kernel, n, *args):
        for i, obj in enumerate(args):
            check(self.api.clSetKernelArg(kernel, i, c.c_size_t(c.sizeof(obj)), c.byref(obj)))
        check(self.api.clEnqueueNDRangeKernel(self.queue, kernel, 1, None, c.byref(c.c_size_t(n)),
                                             c.byref(c.c_size_t(GROUP)), 0, None, None))

    def exact(self, row):
        stock, copies, length, high = (row[k] for k in ("stock", "copies", "length", "high"))
        if (len(stock) != 13 or sum(stock) != 30 or not all(0 <= x <= 4 for x in stock)
                or not 1 <= copies <= 4 or not 1 <= length <= 12 or not 0 <= high <= 12):
            raise ValueError("Invalid PP45 opening query")
        physical = [1 << (4*i) for i, n in enumerate(stock) for _ in range(n)]
        self.transfer(self.cards, (c.c_ulonglong * 30)(*physical))
        self.run(self.prepare, N, self.pairs, self.cards, self.sums)
        ones = 0x1111111111111
        ends = sum(8 << (4*i) for i in range(high+1, 13 if length == 1 else 12))
        wide = c.c_ulonglong
        self.run(self.count, N*WIDTH, self.pairs, self.sums, self.results, wide(sum(physical)),
                 wide(ones*(8-copies)), c.c_int(length), wide(ends), wide(ends if copies == 4 else ones*8))
        self.run(self.reduce, GROUP, self.results, self.totals)
        output = (c.c_uint * (GROUP*4))()
        self.transfer(self.totals, output, read=True)
        a, b, both, total = (sum(output[i::4]) for i in range(4))
        if a != b or total != WORLDS or not max(0, 2*a-total) <= both <= a:
            raise ValueError(f"Symmetry or cardinality violation: {a} {b} {both} {total}")
        return [a, both]


def gpu_status():
    fields = "name,temperature.gpu,memory.free,utilization.gpu"
    values = subprocess.check_output(["nvidia-smi", "--query-gpu="+fields, "--format=csv,noheader,nounits"],
                                     text=True, timeout=6).strip().splitlines()
    if len(values) != 1 or "3090" not in values[0]:
        raise RuntimeError("Check GPU selection")
    temp, free, util = map(int, values[0].split(",")[1:])
    workers = subprocess.check_output(["tasklist", "/FI", "IMAGENAME eq Runner.Worker.exe", "/NH"],
                                      timeout=6)
    procs = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                    timeout=6, text=True).split()
    desktop = set(os.environ.get("PLAYLEMMA_DESKTOP_PIDS", "").split(","))
    peers = [int(x) for x in procs if x.isdigit() and int(x) != os.getpid() and x not in desktop]
    return dict(temp=temp, free=free, util=util, ci=b"Runner.Worker" in workers, peers=len(peers))


def execute(args):
    start = time.monotonic()
    folder = args.path.resolve()
    jobs = (folder / "jobs.json").read_bytes()
    digest = hashlib.sha256(jobs).hexdigest()
    rows = json.loads(jobs)
    if args.sha256 != digest or not 1 <= len(rows) <= 50000:
        raise ValueError("Verify digest and job count")
    out = folder / "counts.jsonl"
    progress = folder / "monitor.jsonl"
    completed = 0
    if out.exists():
        with out.open() as f:
            for i, line in enumerate(f):
                key, index, _, _ = json.loads(line)
                if key != digest or i != index:
                    raise ValueError("Unexpected checkpoint")
                completed = i+1
    if completed == len(rows):
        print("Completed previously", completed)
        return
    if os.name == "nt" and "3090" not in args.device:
        raise ValueError("Use --device 3090 for the monitored Windows worker")
    if os.name == "nt":
        info = gpu_status()
        if info["temp"] >= 80 or info["free"] < 4096 or info["util"] > 65 or info["ci"] or info["peers"]:
            raise RuntimeError(f"Device busy: {info}")
    gpu = Counter(args.device)
    print("GPU", gpu.name, "jobs", len(rows), "resume", completed, "pid", os.getpid(), flush=True)
    next_check = 0
    try:
        with out.open("a", buffering=1) as f, progress.open("a", buffering=1) as log:
            for i in range(completed, len(rows)):
                if time.monotonic() >= next_check:
                    elapsed = time.monotonic()-start
                    info = gpu_status() if os.name == "nt" else {}
                    event = dict(done=i, seconds=round(elapsed, 3), **info)
                    print(json.dumps(event), file=log)
                    if next_check == 0 or i % 10 < 5:
                        print(event, flush=True)
                    if (elapsed > args.seconds or (folder / "STOP").exists() or info.get("temp", 0) >= 83
                            or info.get("ci") or info.get("peers") or info.get("free", 4096) < 2048):
                        raise SystemExit("Yielded. Checkpoint saved.")
                    next_check = time.monotonic()+3
                a, both = gpu.exact(rows[i])
                if [a, both] != rows[i].get("expected", [a, both]):
                    raise ValueError(f"Preflight mismatch for job {i}")
                print(json.dumps([digest, i, a, both]), file=f)
    finally:
        gpu.close()
    print("FINISHED", len(rows), "queries,", len(rows)*WORLDS, "worlds,", round(time.monotonic()-start, 2),
          "seconds. SHA256", hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", default="3090")
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--seconds", type=int, default=1200, choices=range(1, 3601), metavar="S")
    execute(parser.parse_args())
