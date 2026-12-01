"""Resolve paths once under the caller's resources and experiment roots."""
import hashlib,json,os,re,shlex,shutil,sys
from pathlib import Path
from scope import ROOT,object_hash,sha

EXP=Path(__file__).resolve().parent
ASSET=EXP/'assets/stats_R_300.json'
BASE_SHA='9fd36e337832960bbfc122bd686dfc64b89551522d891c0d21ae586385de297e'
NORM_SHA='4aed1af411bd0e0f49d2b0e6d6832b11b8682917231a07173fbc30fd493bbdee'
TOKENIZER_SHA='8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6'
DEFAULTS={'base_checkpoint':'models/pi05_base_pytorch/model.safetensors','norm_stats':'models/robocasa_norm/norm_stats.json',
          'tokenizer':'cache/openpi/big_vision/paligemma_tokenizer.model','data_root':'data/robocasa365','arrow_cache':'cache/arrow'}
sys.path.insert(0,str(ROOT/'scripts'))
from common import import_paths,environment as native_environment

def resolved_resources(home,overrides=None):
    home=Path(home).expanduser().resolve()
    values=dict(DEFAULTS)
    if overrides:
        extra=json.loads(Path(overrides).read_text())
        if set(extra)-set(values):raise ValueError('unknown resource key: '+str(set(extra)-set(values)))
        values.update(extra)
    return {k:str((home/Path(v).expanduser()).resolve()) for k,v in values.items()}

def runtime_paths():
    return [ROOT/'runtimes',*import_paths('baseline')]

def runtime_tokenizer(directory):
    return Path(directory)/'runtime_assets/openpi/big_vision/paligemma_tokenizer.model'

def stage_tokenizer(config,directory):
    # Native OpenPI may chmod its cache root even on a cache hit. Keep H read-only.
    dest=runtime_tokenizer(directory)
    (Path(directory)/'runtime_assets').mkdir(mode=0o700)
    dest.parent.mkdir(parents=True)
    shutil.copyfile(config['resources']['tokenizer'],dest)
    if dest.stat().st_size!=Path(config['resources']['tokenizer']).stat().st_size:
        raise ValueError('Tokenizer changed while staging its run-local cache')

def environment(config):
    env=native_environment('baseline',cpu_threads=4)
    env.pop('NVIDIA_TF32_OVERRIDE',None)
    extra=[Path(os.environ['EXP010_EXTENSIONS'])] if os.environ.get('EXP010_EXTENSIONS') else []
    env.update(PYTHONPATH=os.pathsep.join(map(str,[EXP,ROOT/'scripts',ROOT/'runtimes',ROOT/'runtimes/focalvla',*import_paths('baseline'),*extra])),
               OPENPI_DATA_HOME=str(runtime_tokenizer(config['run']).parents[1]),
               PYTHONHASHSEED='42',CUBLAS_WORKSPACE_CONFIG=':4096:8',TORCH_COMPILE_DISABLE='1',
               OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled')
    return env

def code_hash():
    directories=[EXP,ROOT/'runtimes/robonly_suffix',ROOT/'runtimes/baseline']
    files=set(f for p in directories for f in p.rglob('*.py'))
    files.update([ROOT/'configs/baseline.yaml',ROOT/'configs/robonly_suffix_70k.json',ROOT/'scripts/common.py',
                  ROOT/'experiments/c3_action/data.py',ROOT/'runtimes/focalvla/focalvla/video.py',
                  ROOT/'runtimes/focalvla/focalvla/data_contract.py',ROOT/'runtimes/focalvla/focalvla/adapter.py',EXP/'assets/modality.json',
                  ROOT/'assets/dataset_registry.py',ROOT/'scripts/strict_state_loader.py'])
    return object_hash({p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)})

def resolve(home,run_root,run_id,world,mode,resources=None,gc=None):
    import yaml
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',run_id):raise ValueError('invalid run id')
    home=Path(home).resolve();run=(Path(run_root)/run_id).resolve()
    if run.is_relative_to(home) or home.is_relative_to(run):raise ValueError('H and experiment run must be separate')
    if world not in (1,2,4,8) or mode not in ('formal','smoke') or (mode=='formal' and world!=8):
        raise ValueError('formal requires 8 GPUs; smoke supports 1/2/4/8')
    res=resolved_resources(home,resources)
    if Path(res['norm_stats']).name!='norm_stats.json':raise ValueError('expected norm_stats.json')
    c=json.loads((ROOT/'configs/robonly_suffix_70k.json').read_bytes())
    gc=c['gradient_checkpointing'] if gc is None else gc
    if isinstance(gc,bool):gc='full' if gc else 'off'
    if gc not in ('off','vision','full'):raise ValueError('Unsupported checkpoint mode')
    baseline=yaml.safe_load((ROOT/'configs/baseline.yaml').read_text(encoding='utf8'))
    framework=baseline['framework'];pi=framework['pi05']
    pi.update(init_checkpoint=res['base_checkpoint'],assets_dir=str(Path(res['norm_stats']).parent),openpi_root=str(ROOT/'runtimes/baseline/playground/Code/openpi_robocasa365'),
              gradient_checkpointing=False)
    c.update(run=str(run),home=str(home),run_id=run_id,mode=mode,world=world,accumulation=64//(8*world),resources=res,
             gradient_checkpointing=gc,resource_sizes={k:Path(res[k]).stat().st_size if Path(res[k]).is_file() else None for k in ('base_checkpoint','norm_stats','tokenizer')},base_sha256=BASE_SHA,norm_sha256=NORM_SHA,
             tokenizer_sha256=TOKENIZER_SHA,stats_sha256=(EXP/'assets/stats_R_300.sha256').read_text().split()[0],
             code_sha256=(EXP/'assets/training_code.sha256').read_text().strip(),
             framework_config={'framework':framework},policy_python=str(Path(sys.executable).absolute()))
    return c

def write_json(path,value,exclusive=False):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if exclusive:
        with p.open('xb') as f:f.write(text.encode())
    else:
        tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()));tmp.write_bytes(text.encode());os.replace(tmp,p)

def verify_config(config):
    if config['code_sha256']!=(EXP/'assets/training_code.sha256').read_text().strip() or config['stats_sha256']!=(EXP/'assets/stats_R_300.sha256').read_text().split()[0]:raise ValueError('code/stats identity changed')
    if config['world']*config['micro_batch']*config['accumulation']!=64:raise ValueError('global batch mismatch')
    if config['mode']=='formal' and (config['world']!=8 or config['steps']!=70000):raise ValueError('formal configuration mismatch')
    template=json.loads((ROOT/'configs/robonly_suffix_70k.json').read_bytes())
    for field,expected in template.items():
        if field not in ('world','accumulation','gradient_checkpointing') and config.get(field)!=expected:
            raise ValueError('Frozen training recipe changed: '+field)
    if config['mode'] not in ('smoke','formal') or config['world'] not in (1,2,4,8):
        raise ValueError('Unsupported execution topology')
    if config['gradient_checkpointing'] not in ('off','vision','full'):raise ValueError('Unexpected checkpoint mode')
    for key,expected in [('base_checkpoint',BASE_SHA),('norm_stats',NORM_SHA),('tokenizer',TOKENIZER_SHA)]:
        path=Path(config['resources'][key])
        if config[{'base_checkpoint':'base_sha256','norm_stats':'norm_sha256','tokenizer':'tokenizer_sha256'}[key]]!=expected:
            raise ValueError('Unexpected source identity: '+key)
        if not path.is_file() or path.stat().st_size!=config['resource_sizes'][key]:raise ValueError('Resource size differs: '+key)
    if runtime_tokenizer(config['run']).stat().st_size!=config['resource_sizes']['tokenizer']:raise ValueError('Staged tokenizer size differs')
def executable_for_spec(config,directory):
    python=Path(config['policy_python'])
    if os.name!='posix' or python.resolve()==python:
        return str(python)
    # The public evaluator realpaths all spec paths. Keep venv activation when
    # its python is a symlink to an unconfigured system interpreter.
    wrapper=Path(directory)/'policy_python.sh'
    wrapper.write_bytes(('#!/bin/sh\nexec '+shlex.quote(str(python))+' "$@"\n').encode())
    wrapper.chmod(0o755)
    return wrapper.name

def spec(config,step,python=None,runtime_directory=None):
    tokenizer=runtime_tokenizer(runtime_directory or config['run'])
    return dict(format='robot_eval_model_spec_v1',model_id=f"robonly-{config['run_id']}-{step}",factory='robonly_suffix.adapter:create',
                config='inference.yaml',checkpoint='model.safetensors',policy_python=python or config['policy_python'],
                python_paths=list(map(str,runtime_paths())),source_roots=[dict(path=str(ROOT/'runtimes'),include=['robonly_suffix/**/*.py','baseline/**/*.py']),
                                                                      dict(path=str(ROOT/'scripts'),include=['strict_state_loader.py'])],
                assets=dict(trajectory_stats=str(ASSET),norm_stats=config['resources']['norm_stats'],tokenizer=str(tokenizer),
                            source_tokenizer=config['resources']['tokenizer']),
                options={'stats_sha256':config['stats_sha256'],'norm_sha256':NORM_SHA,'tokenizer_sha256':TOKENIZER_SHA,
                         'check_first_rgb':config['mode']=='smoke'},environment={'OPENPI_DATA_HOME':str(tokenizer.parents[1])},
                backend='native',backend_version='model_native_v1',state_mode='stateless',rng_mode='explicit_per_request',max_concurrency=1)
