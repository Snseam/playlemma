"""Guard-compatible entry point. Copy this launcher only inside the private bundle."""
from pathlib import Path
import sys

if __name__ == '__main__':
    root = next(p for p in Path(__file__).resolve().parents if (p/'projects/guandan/cards.py').is_file())
    sys.path.insert(0, str(root))
    from benchmarks.guandan.takeover.arena import JOBS, generate
    command, game, start, n, destination, flag, workers = sys.argv[1:]
    if (command, game, flag) != ('run','guandan','--workers'):
        raise ValueError('invalid task')
    job = next((k for k,v in JOBS.items() if v == (int(start), int(n))), None)
    if job not in ('nodePilot', 'node', 'trainPilot', 'train'):
        raise ValueError('only preassigned schedules')
    if Path(destination) != Path('/out') and (int(workers) != 1 or not job.endswith('Pilot')):
        raise ValueError('private pilot only')
    generate(job, Path(destination), int(workers))
    if job == 'train':
        from benchmarks.guandan.takeover.report import retrain
        retrain(Path(destination))
