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


def fresh(through, optimize):
    Path('tmp').mkdir(exist_ok=True)
    dest = Path(mkdtemp(prefix='lab4-repro-', dir='tmp'))
    shutil.copytree('code', dest / 'code', ignore=shutil.ignore_patterns('__pycache__'))
    files = ['README.md', 'requirements.txt', 'report.pdf']
    if Path('code/pack.py').exists():
        files.extend(['environment.yml', '实验报告模板.tex', 'AGENTS.md', 'WORKFLOW.md'])
    for name in files:
        shutil.copy2(name, dest / name)
    print(f'Fresh run in {dest.as_posix()}', flush=True)
    command = [sys.executable, '-u', 'code/run.py', '--through', str(through)]
    if optimize:
        command.append('--optimize')
    subprocess.run(command, cwd=dest, check=True)


def execute(script, *arguments):
    subprocess.run([sys.executable, '-u', 'code/' + script, *arguments], check=True)


def optimize_validation():
    if not (RESULTS / 'optimization' / 'selection.json').exists():
        execute('experiments.py', 'prepare')
        for key in ('R1', 'T0'):
            execute('experiments.py', key)
        execute('audit_optimization.py', '--stage', '4')
    execute('optimize.py', 'freeze')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--start', type=int, choices=range(8), default=0)
    p.add_argument('--through', type=int, choices=range(8), default=7)
    p.add_argument('--fresh', action='store_true')
    p.add_argument('--optimize', action='store_true', help='Include the second-round controls and final systems')
    args = p.parse_args()
    if args.fresh:
        fresh(args.through, args.optimize)
        raise SystemExit
    if args.start > args.through:
        p.error('start exceeds through')
    if args.start > 0:
        check(args.start - 1)
    if args.start <= 5 and (RESULTS / 'selection.json').exists():
        p.error('Frozen selection. Use --fresh for a new run or --start 6 to resume after selection.')
    if args.optimize and args.start >= 6:
        optimize_validation()
    for stage in range(args.start, args.through + 1):
        for command in STEPS[stage]:
            print(f'Stage {stage} – {command}', flush=True)
            execute(*command)
        if args.optimize and stage == 2:
            execute('test_optimization.py')
        check(stage)
        if args.optimize and stage == 5:
            optimize_validation()
        if args.optimize and stage == 6:
            execute('optimize.py', 'test')
        if args.optimize and stage == 7:
            execute('compare.py')
