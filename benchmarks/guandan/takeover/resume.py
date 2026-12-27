"""Continue the interrupted local holdout without touching its source files."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
import platform
import sys
from time import perf_counter
import zlib

from benchmarks.guandan import run
from . import arena, report

OLD = arena.HERE / 'local'
OUT = arena.HERE / 'completed'
PREFIX = OLD / 'partial.jsonl.gz'
LIMIT = 2080
PROTOCOL = '4df810af9e5639b32aac85fd5415530d8bae562b2557933fb19b47980277de2b'
MANIFEST = '884fc6b7070a85f1a97cf19ea554b5feebcf7cb3039b16c939e08a1243fdde52'


def locked_prefix():
    arena.verify()
    meta = OLD / 'partial.json'
    if run.digest(arena.FREEZE) != PROTOCOL or run.digest(meta) != MANIFEST:
        raise ValueError('unexpected protocol or checkpoint manifest')
    receipt = json.loads(meta.read_text())
    raw = OLD / 'games.jsonl.gz'
    if run.digest(raw) != receipt['source_sha256'] or run.digest(PREFIX) != receipt['digest']:
        raise ValueError('source or recovered data changed')
    stream = zlib.decompressobj(wbits=31)
    decoded = stream.decompress(raw.read_bytes())
    prefix = gzip.decompress(PREFIX.read_bytes())
    if decoded[:decoded.rfind(b'\n')+1] != prefix or prefix.count(b'\n') != LIMIT:
        raise ValueError('not the full set of complete original lines')
    return receipt, prefix


def check_deal(item, expected):
    if (item['seed'], item['level']) != expected:
        raise ValueError(f'wrong seed or level at {expected}')
    for row, case in zip(item['rows'], ((p, s) for p in arena.PAIRS for s in (0, 1)), strict=True):
        if (row['pair'], row['side']) != case or sorted(row['order']) != [0, 1, 2, 3]:
            raise ValueError('seat assignment or finish order changed')
        winner = row['order'][0]
        margin = 4 - row['order'].index(winner ^ 2)
        if row['net'] != (margin if winner % 2 == case[1] else -margin):
            raise ValueError('signed upgrade mismatch')


def audit_prefix():
    start = perf_counter()
    receipt, prefix = locked_prefix()
    plan = arena.scheduled('local')
    stats = {name: Counter() for name in arena.PAIRS}
    paths = 0
    for i, (line, expected) in enumerate(zip(prefix.splitlines(), plan[:LIMIT], strict=True)):
        arena.throttle()
        item = json.loads(line)
        check_deal(item, expected)
        paths += report.verify_rows(item)
        for row in item['rows']:
            stats[row['pair']].update(games=1, head=int(row['net'] > 0), net=row['net'])
        if (i + 1) % 520 == 0:
            print('referee replayed', i + 1, flush=True)
    if (receipt['counts'] != stats or receipt['next_seed'] != plan[LIMIT][0]
            or receipt['expected'] != len(plan) or receipt['deals'] != LIMIT):
        raise ValueError('summary does not match recovered prefix')
    result = dict(protocol=PROTOCOL, manifest=MANIFEST, deals=LIMIT, games=LIMIT*6,
                  unique_paths=paths, first=plan[0], last=plan[LIMIT-1], next=plan[LIMIT],
                  wall_s=round(perf_counter()-start, 3))
    OUT.mkdir(exist_ok=True)
    run.write_json(OUT / 'prefix-audit.json', result)
    print(result)


def require_audit():
    receipt, prefix = locked_prefix()
    plan = arena.scheduled('local')
    audit = json.loads((OUT / 'prefix-audit.json').read_text())
    if (audit['protocol'] != PROTOCOL or audit['manifest'] != MANIFEST
            or audit['deals'] != LIMIT or audit['games'] != receipt['games']
            or audit['last'] != list(plan[LIMIT-1]) or audit['next'] != list(plan[LIMIT])):
        raise ValueError('prefix replay certificate mismatch')
    return plan, prefix


def supplement():
    plan, _ = require_audit()
    tail = OUT / 'suffix.jsonl.gz'
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    # One closed gzip member per complete level cycle. No partial output
    # from this invocation is accepted by assemble() without its receipt.
    with tail.open('xb') as out:
        for offset in range(LIMIT, len(plan), 13):
            lines = []
            for expected in plan[offset:offset+13]:
                arena.throttle()
                item = arena.records(expected)
                check_deal(item, expected)
                lines.append(json.dumps(item, separators=(',', ':'), allow_nan=False))
            out.write(gzip.compress(('\n'.join(lines)+'\n').encode(), compresslevel=3, mtime=0))
            out.flush()
            if (offset + 13 - LIMIT) % 130 == 0:
                print('supplement', offset+13-LIMIT, round(perf_counter()-start, 3), flush=True)
    segment = dict(started=started, wall_s=round(perf_counter()-start, 3), workers=1,
                   first=plan[LIMIT], last=plan[-1], deals=len(plan)-LIMIT, protocol=PROTOCOL,
                   data=run.digest(tail), python=platform.python_version(), machine=platform.machine())
    run.write_json(OUT / 'suffix.json', segment)
    print(segment)


def assemble():
    plan, prefix = require_audit()
    supplement_path = OUT / 'suffix.jsonl.gz'
    segment = json.loads((OUT / 'suffix.json').read_text())
    if (segment['data'] != run.digest(supplement_path) or segment['protocol'] != PROTOCOL
            or segment['deals'] != len(plan)-LIMIT or segment['first'] != list(plan[LIMIT])
            or segment['last'] != list(plan[-1])):
        raise ValueError('supplement receipt mismatch')
    suffix = gzip.decompress(supplement_path.read_bytes())
    data = prefix + suffix
    visited = games = 0
    levels = Counter()
    cpu = [0., 0.]
    for i, (line, expected) in enumerate(zip(data.splitlines(), plan, strict=True)):
        if i % 65 == 0:
            arena.throttle()
        item = json.loads(line)
        check_deal(item, expected)
        visited += item['nodes']
        games += len(item['rows'])
        levels[item['level']] += 1
        cpu[i >= LIMIT] += item['cpu_s']
    if levels != {level: len(plan)//13 for level in range(2, 15)}:
        raise ValueError('unbalanced levels')
    path = OUT / 'games.jsonl.gz'
    # Preserve the exact JSON lines, including per-deal CPU timings.
    with path.open('xb') as out:
        out.write(gzip.compress(data, compresslevel=3, mtime=0))
    if gzip.decompress(path.read_bytes()) != data:
        raise ValueError('merged trace mismatch')
    receipt = dict(job='local', deals=len(plan), games_or_labels=games, shared_nodes=visited,
                   workers=1, protocol=PROTOCOL, data=run.digest(path), levels=levels,
                   prefix_data=run.digest(PREFIX), prefix_deals=LIMIT, suffix=segment,
                   prefix_cpu_s=round(cpu[0], 6), suffix_cpu_s=round(cpu[1], 6),
                   started=None, wall_s=None,
                   note='Original job interrupted. CPU sums are measured inside records(). '
                        'Only the separate supplement has a complete wall time.')
    run.write_json(OUT / 'receipt.json', receipt)
    print(receipt)


def check():
    """Read-only provenance and independent pair-level statistical check."""
    plan, prefix = require_audit()
    supplement_path = OUT / 'suffix.jsonl.gz'
    segment = json.loads((OUT / 'suffix.json').read_text())
    receipt = json.loads((OUT / 'receipt.json').read_text())
    results = json.loads((OUT / 'report.json').read_text())['result']
    if (segment != receipt['suffix'] or segment['data'] != run.digest(supplement_path)
            or receipt['prefix_data'] != run.digest(PREFIX) or receipt['prefix_deals'] != LIMIT
            or segment['first'] != list(plan[LIMIT]) or segment['last'] != list(plan[-1])
            or segment['deals'] != len(plan)-LIMIT or segment['protocol'] != PROTOCOL):
        raise ValueError('unexpected segment provenance')
    joined = prefix + gzip.decompress(supplement_path.read_bytes())
    if gzip.decompress((OUT / 'games.jsonl.gz').read_bytes()) != joined:
        raise ValueError('merged data differ from source lines')
    pairs = {p: [] for p in arena.PAIRS}
    levels = Counter()
    for i, item in enumerate(arena.read('local', OUT)):
        if i % 65 == 0:
            arena.throttle()
        check_deal(item, (85510001+i, 2+i%13))
        levels[str(item['level'])] += 1
        for row in item['rows']:
            pairs[row['pair']].append({'net': row['net']})
    if (levels != receipt['levels'] or set(levels.values()) != {240}
            or results['deals'] != len(plan) or results['games'] != 6*len(plan)):
        raise ValueError('wrong level or match count')
    for name, rows in pairs.items():
        arena.throttle()
        # Original GD108 evaluator resamples each match in isolation.
        stats = run.interval(rows)
        comparison = results['stats'][name]
        if any(comparison[key] != stats[key] for key in ('net', 'win')):
            raise ValueError(f'intervals changed for {name}')
        counts = comparison['counts']
        if (counts['net'] != sum(r['net'] for r in rows)
                or counts['wins'] != sum(r['net'] > 0 for r in rows)):
            raise ValueError(f'wrong total for {name}')
        print(name, 'verified', len(rows), 'games')
    print('Protocol, original stream, supplement, join, schedule and paired intervals verified.')


if __name__ == '__main__':
    commands = {'audit': audit_prefix, 'supplement': supplement, 'assemble': assemble, 'check': check}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit('choose audit, supplement, assemble or check')
    commands[sys.argv[1]]()
