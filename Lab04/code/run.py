"""Run the registered stages in order, or create an isolated fresh reproduction."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

from check_rigor import run as check
from config import RESULTS

STEPS = [
    [('environment.py',)], [('data.py',)], [('test_invariants.py',)],
    [('train.py', 'R0')], [('train.py', 'R1', 'R2', 'R1L', 'T0', 'T1', 'T0L')],
    [('generate.py',)], [('evaluate.py',)], [('analyze.py',)],
]


def fresh(through):
    Path('tmp').mkdir(exist_ok=True)
    dest = Path(mkdtemp(prefix='lab4-repro-', dir='tmp'))
    shutil.copytree('code', dest / 'code', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('environment.yml', 'requirements.txt', '实验报告模板.tex', 'AGENTS.md', 'WORKFLOW.md'):
        shutil.copy2(name, dest / name)
    print(f'Fresh run in {dest.as_posix()}', flush=True)
    subprocess.run([sys.executable, '-u', 'code/run.py', '--through', str(through)], cwd=dest, check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--start', type=int, choices=range(8), default=0)
    p.add_argument('--through', type=int, choices=range(8), default=7)
    p.add_argument('--fresh', action='store_true')
    args = p.parse_args()
    if args.fresh:
        fresh(args.through)
        raise SystemExit
    if args.start > args.through:
        p.error('start exceeds through')
    if args.start > 0:
        check(args.start - 1)
    if args.start <= 5 and (RESULTS / 'selection.json').exists():
        p.error('This directory has a frozen experiment. Use --fresh for a new run.')
    for stage in range(args.start, args.through + 1):
        for command in STEPS[stage]:
            print(f'Stage {stage} – {command}', flush=True)
            subprocess.run([sys.executable, '-u', 'code/' + command[0], *command[1:]], check=True)
        check(stage)
