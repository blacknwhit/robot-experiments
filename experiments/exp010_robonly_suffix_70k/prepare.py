"""Build/verify exact assets or create an immutable H/E training configuration."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
from contract import ASSET,BASE_SHA,NORM_SHA,TOKENIZER_SHA,EXP,ROOT,resolve,resolved_resources,spec,write_json,executable_for_spec,stage_tokenizer
from scope import sha,object_hash,REVISIONS,REGISTRY_SHA
from stats import build

def verify_inputs(resources,deep=False):
    data=Path(resources['data_root'])
    cache=Path(resources['arrow_cache'])
    stats=json.loads(ASSET.read_bytes())
    for rel,digest in stats['metadata_sha256'].items():
        if sha(data/rel)!=digest:raise ValueError('Episode metadata changed: '+rel)
    lock=json.loads((EXP/'assets/numeric_sources.json').read_bytes())
    manifests={}
    for ds in REVISIONS:
        files=sorted((data/ds).glob('data/*/*.parquet'))
        if {p.relative_to(data).as_posix() for p in files}!={k for k in lock if k.startswith(ds+'/')}:
            raise ValueError('Numeric shard list changed: '+ds)
        source=[]
        for p in files:
            entry=lock[p.relative_to(data).as_posix()]
            st=p.stat()
            if st.st_size!=entry['bytes'] or (deep and sha(p)!=entry['sha256']):
                raise ValueError('Numeric shard mismatch: '+p.name)
            source.append(dict(path=str(p.resolve()),size=st.st_size,mtime_ns=st.st_mtime_ns))
        name=hashlib.sha256('\n'.join(s['path'] for s in source).encode()).hexdigest()[:20]
        path=cache/'manifests'/(name+'.json')
        manifest=json.loads(path.read_bytes())
        if manifest.get('format_version')!=1 or manifest.get('source_files')!=source:
            raise ValueError('Arrow manifest is stale: '+ds)
        chunks=[Path(n) for n in manifest['arrow_files']]
        if not chunks or not all(p.is_file() and p.stat().st_size>0 for p in chunks):
            raise ValueError('Arrow shards missing: '+ds)
        manifests[ds]={'manifest_sha256':sha(path),'files':len(chunks),'rows':manifest['num_rows']}
        if deep:manifests[ds]['payload_sha256']=[sha(p) for p in chunks]
    return dict(numeric_shards=len(lock),numeric_sha_verified=deep,arrow=manifests)

def verify(path=ASSET):
    recorded=(EXP/'assets/stats_R_300.sha256').read_text().split()[0]
    stats=json.loads(path.read_bytes());counts=stats['valid_start_counts']
    if sha(path)!=recorded or (stats['tasks'],stats['episodes'],stats['frames'])!=(300,30000,27815381):
        raise ValueError('released statistics checksum or scope mismatch')
    if stats['revisions']!=REVISIONS or stats['registry_sha256']!=REGISTRY_SHA or stats['shorter_than_50']!=4:
        raise ValueError('stats source identities differ')
    halves=np.asarray(stats['half'])
    if halves.shape!=(9,12) or not np.isfinite(halves).all() or not (halves>0).all() or not (halves[0]>=.02).all():
        raise ValueError('invalid frozen normalization')
    if counts[0]!=27815381 or any(x<=0 or x>y for x,y in zip(counts[1:],counts)):raise ValueError('bad valid counts')
    return dict(sha256=recorded,frames=counts[0],valid=counts,scope=stats['selected_rows_sha256'])

def configure(home,run_root,run_id,world,mode,resources=None,gc=None):
    verify()
    c=resolve(home,run_root,run_id,world,mode,resources,gc)
    root=Path(c['run']);root.mkdir(parents=True,exist_ok=True)
    # Refuse to occupy or replace an active/partially configured experiment.
    if any(root.iterdir()):raise FileExistsError('target run directory is not empty: '+str(root))
    write_json(root/'config.json',c,exclusive=True)
    stage_tokenizer(c,root)
    end=c['steps']
    preview=spec(c,end,executable_for_spec(c,root));preview.update(config=f'exports/step_{end:07d}/inference.yaml',checkpoint=f'exports/step_{end:07d}/model.safetensors')
    write_json(root/'model_spec.json',preview,exclusive=True)
    return root/'config.json'

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    b=sub.add_parser('build-stats');b.add_argument('--home',type=Path,required=True);b.add_argument('--resources',type=Path)
    b.add_argument('--run-root',type=Path,required=True);b.add_argument('--out',type=Path,required=True)
    v=sub.add_parser('verify-stats');v.add_argument('--stats',type=Path,default=ASSET)
    g=sub.add_parser('configure');g.add_argument('--home',type=Path,default=os.getenv('ROBOT_EXPERIMENTS_HOME'))
    g.add_argument('--resources',type=Path);g.add_argument('--run-root','--experiment-root',type=Path,required=True)
    g.add_argument('--run-id',required=True);g.add_argument('--gpus',type=int,default=8);g.add_argument('--mode',choices=['smoke','formal'],default='formal')
    g.add_argument('--gradient-checkpointing',choices=('off','vision','full'),default=None)
    h=sub.add_parser('verify-resources');h.add_argument('--home',type=Path,required=True);h.add_argument('--resources',type=Path)
    h.add_argument('--deep',action='store_true',help='Read all numeric parquet and Arrow payloads to hash them')
    a=p.parse_args()
    if a.cmd=='verify-stats':print(json.dumps(verify(a.stats)));return
    if a.cmd=='verify-resources':
        from contract import code_hash
        if code_hash()!=(EXP/'assets/training_code.sha256').read_text().strip():raise ValueError('Training source preflight failed')
        res=resolved_resources(a.home,a.resources);proof={k:sha(res[k]) for k in ('base_checkpoint','norm_stats','tokenizer')}
        if (proof['base_checkpoint'],proof['norm_stats'],proof['tokenizer'])!=(BASE_SHA,NORM_SHA,TOKENIZER_SHA):
            raise ValueError('Base, normalization or tokenizer SHA mismatch')
        if not Path(res['data_root']).is_dir() or not Path(res['arrow_cache']).is_dir():raise FileNotFoundError('data or Arrow cache')
        print(json.dumps(dict(**proof,scene_seeds_sha256=sha(ROOT/'assets/eval_scene_seeds_v1.json'),inputs=verify_inputs(res,a.deep),stats=verify()),indent=2));return
    if a.cmd=='build-stats':
        if a.out.exists():raise FileExistsError(a.out)
        res=resolved_resources(a.home,a.resources);result=build(Path(res['data_root']),a.run_root)
        write_json(a.out,result,exclusive=True);print(sha(a.out));return
    if a.home is None:p.error('provide --home or ROBOT_EXPERIMENTS_HOME')
    print(configure(a.home,a.run_root,a.run_id,a.gpus,a.mode,a.resources,a.gradient_checkpointing))
if __name__=='__main__':main()
