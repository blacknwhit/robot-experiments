"""Counter-indexed baseline sampler, time-aligned Arrow slices and bounded MP4 reads."""
from collections import defaultdict
import ast,hashlib,importlib.util,json,os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scope import selected,ROOT,REVISIONS,object_hash

NATIVE=ROOT/'runtimes/baseline/starVLA/dataloader/gr00t_lerobot'

@lru_cache(maxsize=1)
def native_sample_step():
    """Use the sealed sampler without importing unrelated vision/rotation models in every worker."""
    path=NATIVE/'datasets.py'
    tree=ast.parse(path.read_bytes())
    hash_function=next(n for n in tree.body if getattr(n,'name',None)=='safe_hash')
    mixture=next(n for n in tree.body if getattr(n,'name',None)=='LeRobotMixtureDataset')
    method=next(n for n in mixture.body if getattr(n,'name',None)=='sample_step')
    namespace={'np':np,'hashlib':hashlib,'LeRobotSingleDataset':object}
    exec(compile(ast.Module(body=[hash_function,method],type_ignores=[]),str(path),'exec'),namespace)
    return namespace['sample_step']

@lru_cache(maxsize=3)
def focal_component(name):
    # Import these self-contained files without FOCAL's vendor bootstrap displacing OpenPI.
    path=ROOT/'runtimes/focalvla/focalvla'/(name+'.py')
    spec=importlib.util.spec_from_file_location('exp010_'+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def arrow_reader():
    # The native reader is a standalone module; its package __init__ imports the VLM trainers.
    spec=importlib.util.spec_from_file_location('exp010_numeric_arrow',NATIVE/'v3_reader.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LeRobotV3ArrowReader

class WindowDataset:
    def __init__(self,c):
        self.c=c
        self.root=Path(c['resources']['data_root'])
        self.seed=c['seed'];self.epoch=0;self.mode='train'
        self.stats=json.loads((Path(__file__).parent/'assets/stats_R_300.json').read_bytes())
        self.owner=None

    def __len__(self):return 70000*64
    def bind_sampler(self,rows):
        grouped=defaultdict(list)
        for row in rows:grouped[row['task_name']].append(row)
        self.datasets=[];self.trajectory_sampling_weights=[];lengths=[]
        for entries in grouped.values():
            lens=np.asarray([r['length'] for r in entries])
            ids=np.asarray([r['episode_index'] for r in entries])
            self.datasets.append(SimpleNamespace(trajectory_ids=ids,trajectory_lengths=lens,name=entries[0]['dataset_name']))
            lengths.append(lens.sum())
            w=np.ones(len(entries));self.trajectory_sampling_weights.append(w/w.sum())
        weights=np.array([int(n)**.4 for n in lengths]);weights/=weights[0]
        self.dataset_sampling_weights=weights/weights.sum()
    def _open(self):
        if self.owner==os.getpid():return
        import pyarrow as pa
        VideoReader=focal_component('video').VideoReader
        from window_index import CAMERAS
        index=Path(self.c['window_index'])
        info=json.loads((index/'COMPLETE.json').read_bytes())
        records=np.load(index/'episodes.npy',mmap_mode='r',allow_pickle=False)
        self.datasets=[];self.trajectory_sampling_weights=[];lengths=[]
        self.meta={};self.tables={};self.languages={};self.pads={};self.langcol={};self.video_paths={}
        for rows in records:
            name=info['datasets'][int(rows[0]['dataset'])]
            self.datasets.append(SimpleNamespace(trajectory_ids=rows['episode'],trajectory_lengths=rows['length'],name=name))
            self.trajectory_sampling_weights.append(np.full(len(rows),1/len(rows)))
            lengths.append(rows['length'].sum())
            for row in rows:self.meta[name,int(row['episode'])]=row
        weights=np.asarray([int(n)**.4 for n in lengths]);weights/=weights[0]
        self.dataset_sampling_weights=weights/weights.sum()
        for ds,entry in info['assets'].items():
            self.languages[ds]={int(k):v for k,v in entry['language'].items()}
            self.pads[ds]=np.asarray(entry['absolute'],dtype=bool)
            self.langcol[ds]=entry['lang_key']
            cols=['observation.state','action',self.langcol[ds]]
            tables=[pa.ipc.open_stream(pa.memory_map(str(f),'r')).read_all().select(cols) for f in entry['arrow']]
            self.tables[ds]=pa.concat_tables(tables)
        self.video=VideoReader(max_open=16,cache_bytes=64*1024**2,max_forward_gap=32)
        self.cameras=CAMERAS
        self.low=np.asarray(self.stats['lower'],dtype=np.float32)
        self.span=np.asarray(self.stats['upper'],dtype=np.float32)-self.low
        self.owner=os.getpid()

    def __getitem__(self,index):
        return self.__getitems__([index])[0]

    def __getitems__(self,indices):
        from robonly_suffix.kinematics import encode_state_window
        self._open();items=[];requests=[]
        for raw_index in indices:
            idx=int(raw_index)
            if not 0<=idx<len(self):raise IndexError(idx)
            ds,e,t=native_sample_step()(self,idx)
            e,t=int(e),int(t);name=ds.name;row=self.meta[name,e]
            n=min(51,row['length']-t)
            sl=self.tables[name].slice(int(row['start'])+t,n)
            raw=sl['observation.state'].combine_chunks().flatten().to_numpy().reshape(n,16).astype('f4')
            action=sl['action'].combine_chunks().flatten().to_numpy().reshape(n,12)
            ids=np.arange(50)
            cmd=action[np.minimum(ids,n-1)][:,np.r_[5:12,0:5]].astype('f4')
            if n<50:cmd[np.ix_(ids>=n,~self.pads[name])]=0
            traj,valid=encode_state_window(raw,self.low,self.span)
            lang=int(np.asarray(sl[self.langcol[name]][0].as_py()).item())
            items.append(dict(index=idx,transform_seed=(self.seed+1009*idx)%2**32,episode=e,frame=t,dataset=name,
                traj=traj,valid=valid,
                example=dict(state=raw[0,np.r_[7:14,0:7,14:16]],action=cmd,lang=self.languages[name][lang],robot_tag='robocasa')))
            for j,cam in enumerate(self.cameras):
                chunk,file=int(row['video_chunk'][j]),int(row['video_file'][j])
                key=(name,j,chunk,file)
                if key not in self.video_paths:
                    self.video_paths[key]=str(self.root/name/f'videos/observation.images.{cam}/chunk-{chunk:03d}/file-{file:03d}.mp4')
                requests.append((self.video_paths[key],int(row['video_start'][j])+t))
        images=self.video.read_many(requests)
        for i,item in enumerate(items):
            item['example']['image']=images[3*i:3*i+3]
        return items

def worker_threads(worker_id):
    import torch
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['MKL_NUM_THREADS']='1'
    torch.set_num_threads(1)

def loader(c,start,stop,rank):
    import importlib.util
    import torch
    # Reuse EXP-006's rank partition of the 64 counter slots, including accumulation.
    file=ROOT/'experiments/c3_action/data.py'
    spec=importlib.util.spec_from_file_location('c3_counter',file);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    from collate import Collate
    workers=c['data_workers']
    options=dict(batch_size=8,sampler=mod.RankIndices(start,stop,rank,c['world']),collate_fn=Collate(c),pin_memory=True,
                 num_workers=workers,worker_init_fn=worker_threads,generator=torch.Generator().manual_seed(42+rank),drop_last=True)
    if workers:options.update(prefetch_factor=c['prefetch_factor'],persistent_workers=True,multiprocessing_context='spawn')
    return torch.utils.data.DataLoader(WindowDataset(c),**options)
