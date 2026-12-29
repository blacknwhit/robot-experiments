"""List, inspect, or fetch the three simulator files for each selected demonstration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from . import require
from .plan import read, verify

REPO = 'nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos'
REVISION = '522e4ffa3bb9d9729f79b241c65fc9e589f2659c'
ITEMS = ('ep_meta.json','model.xml.gz','states.npz')


def names(row):
    prefix = PurePosixPath(row['source_prefix'])
    require(not prefix.is_absolute() and '..' not in prefix.parts
            and prefix.parts[0]=='pretrain', 'source path')
    base=prefix/'lerobot/extras'/('episode_%06d'%row['source_episode_index'])
    return [(base/item).as_posix() for item in ITEMS]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--fetch-missing',action='store_true',help='opt in to downloading the pinned raw simulator files')
    ap.add_argument('--list-only',action='store_true')
    args=ap.parse_args()
    cfg=verify(args.cache)
    paths=[p for row in read(args.cache/'episodes.json') for p in names(row)]
    require(len(paths)==len(set(paths))==cfg['episodes']*3,'source correspondence')
    if args.list_only:
        print('\n'.join(paths))
        return

    def check(k):
        p=args.source/k
        if not p.exists() and args.fetch_missing:
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=REPO, repo_type='dataset', revision=REVISION, filename=k,
                            local_dir=str(args.source))
        return p.stat().st_size if p.is_file() else 0

    with ThreadPoolExecutor(args.workers) as pool:
        sizes=list(pool.map(check,paths))
    bad=[k for k,n in zip(paths,sizes)if n<=0]
    require(not bad,f'{len(bad)} missing or empty simulator files, first examples: {bad[:3]}')
    print('SOURCE_INVENTORY',len(paths),sum(sizes),'bytes; contents checked during replay')


if __name__=='__main__':
    main()
