"""Single-node launcher. Run once per job. A requeue must reuse the same POSIX root."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from . import ROOT
from .config import configure, verify
from contract import environment


def launch(path, dry=False):
    c = json.loads(path.read_bytes())
    verify(c)
    world = c['world']
    stop = c['smoke_steps'] if c['smoke'] else c['steps']
    cmd = [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone',
           '--nnodes=1', f'--nproc_per_node={world}', '--module',
           'experiments.exp011_v1_human300.worker', '--config', str(path), '--stop', str(stop)]
    print(json.dumps(dict(command=cmd, arm=c['arm'], world=world, stop=stop, micro_batch=8,
                          accumulation=c['accumulation'], global_batch=c['global_batch'],
                          workers_per_rank=c['data_workers'], schedule_steps=c['schedule_steps'],
                          rows_sha256=c['rows_sha256'], stats_sha256=c['stats_sha256'])), flush=True)
    if dry:
        return
    env = environment(c)
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env['PYTHONPATH']
    env.pop('PYTHONOPTIMIZE', None)
    size = subprocess.check_output([sys.executable, '-B', '-c', 'import torch;print(torch.cuda.device_count())'],
                                   cwd=ROOT, env=env, text=True)
    if int(size.strip().splitlines()[-1]) != world:
        raise ValueError(f'Expose exactly {world} GPU(s) to the single launcher')
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('base', 'v1'))
    parser.add_argument('--home', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--resources', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--gpus', type=int, choices=(1,8), default=8)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not args.smoke and args.gpus!=8:
        parser.error('Formal runs require eight H100 GPUs')
    if sys.flags.optimize:
        parser.error('Use a normal interpreter without -O')
    root = args.run_root.resolve()
    home = args.home.resolve()
    if root.is_relative_to(home) or home.is_relative_to(root):
        parser.error('Use a persistent run root separate from read-only resources')
    if os.environ.get('EXP011_ARCHIVE_ROOT'):
        parser.error('This launcher uses POSIX checkpoints only. Unset EXP011_ARCHIVE_ROOT.')
    root.mkdir(parents=True, exist_ok=True)
    name = f"human300-{args.arm}-s42" + (f"-smoke{args.gpus}" if args.smoke else "")
    with (root/(name+'.launcher.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = configure(home, root, name, args.arm, args.smoke, args.resources, args.gpus)
        launch(path, args.dry_run)


if __name__=='__main__':
    main()
