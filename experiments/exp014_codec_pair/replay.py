"""Replay recorded states directly in MuJoCo. Does not step a controller."""
import argparse
import ctypes
import gzip
import hashlib
import io
import json
import os
import time
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET
import zipfile
import numpy as np

from . import CAMERAS, require
from .images import encode, name, X264, RATE
from .plan import verify, fingerprint, read, sha, dump


def asset_paths():
    from importlib.util import find_spec
    return {k: Path(find_spec(k).origin).resolve().parent/'models/assets'
            for k in ('robocasa','robosuite')}


def recorded(row, source, context, assets):
    import mujoco
    require(os.environ.get('MUJOCO_GL') == 'egl' and mujoco.__version__ == '3.3.1',
            'Use the pinned MuJoCo 3.3.1 with EGL')
    rel = PurePosixPath(row['source_prefix'])
    require(not rel.is_absolute() and '..' not in rel.parts and rel.parts[0] == 'pretrain',
            'bad source prefix')
    src = source/rel/'lerobot/extras'/('episode_%06d'%row['source_episode_index'])
    entries = {k:(src/k).read_bytes() for k in ('ep_meta.json','states.npz','model.xml.gz')}
    context['source'] = {k:hashlib.sha256(v).hexdigest() for k,v in entries.items()}
    meta = json.loads(entries['ep_meta.json'])
    with np.load(io.BytesIO(entries['states.npz']),allow_pickle=False) as z:
        states = z['states']
    xml = ET.fromstring(gzip.decompress(entries['model.xml.gz']))
    for node in xml.iter():
        path = node.get('file')
        if not path:
            continue
        group, = [k for k in assets if f'/{k}/models/assets/' in path]
        rel = Path(os.path.normpath(path.split(f'/{group}/models/assets/',1)[1]))
        require(not rel.is_absolute() and '..' not in rel.parts, 'unexpected asset path')
        node.set('file',str(assets[group]/rel))
    for c in xml.findall('compiler'):
        c.attrib.pop('meshdir',None)
        c.attrib.pop('texturedir',None)
    for key in CAMERAS:
        info = meta['cam_configs'][key]
        parent = (xml.find(".//body[@name='%s']"%info['parent_body'])
                  if info.get('parent_body') else xml.find('worldbody'))
        require(parent is not None, 'unknown camera parent')
        cam = parent.find(".//camera[@name='%s']"%key)
        if cam is None:
            cam = ET.SubElement(parent,'camera',name=key,mode='fixed')
        if 'sensorsize' in info.get('camera_attribs',{}):
            cam.attrib.pop('fovy',None)
        cam.set('pos',' '.join(map(str,info['pos'])))
        cam.set('quat',' '.join(map(str,info['quat'])))
        cam.attrib.update(info.get('camera_attribs',{}))
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    data = mujoco.MjData(model)
    require(states.shape == (row['length'],1+model.nq+model.nv+model.na)
            and np.isfinite(states).all(), 'wrong recorded state array')
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1
    err = 0.
    with mujoco.Renderer(model,height=256,width=256,max_geom=10000) as rend:
        gl = ctypes.CDLL('libGL.so.1')
        gl.glGetString.restype = ctypes.c_char_p
        renderer = (gl.glGetString(0x1f01) or b'').decode()
        require('H100' in renderer and 'egl' in type(rend._gl_context).__module__.lower(),
                'Check H100 EGL and driver, refuse changing renderers')
        context.update(renderer=renderer, mujoco=mujoco.__version__, samples=int(model.vis.quality.offsamples))
        for s in states:
            q = 1+model.nq
            data.time = float(s[0])
            data.qpos[:] = s[1:q]
            data.qvel[:] = s[q:q+model.nv]
            if model.na:
                data.act[:] = s[-model.na:]
            mujoco.mj_forward(model,data)
            actual = np.concatenate(([data.time],data.qpos,data.qvel,data.act))
            err = max(err,float(np.max(np.abs(actual-s))))
            require(err < 1e-9, 'state mismatch')
            views = []
            for camera in CAMERAS:
                rend.update_scene(data,camera=camera,scene_option=opt)
                views.append(rend.render())
            yield np.stack(views)
    context['error'] = err


def location(root, idx):
    return root/'pairs'/f'{idx//100:03d}'/f'{idx:05d}.zip'


def validate(path, row, ids, plan_id):
    with zipfile.ZipFile(path) as z:
        v = json.loads(z.read('pair.json'))
        e = v['context']
        require(v['row'] == fingerprint(row) and v['indices'] == list(map(int,ids))
                and v['codec'] == X264 and v['rate'] == RATE and v['cameras'] == list(CAMERAS)
                and e['error'] < 1e-9 and e['plan'] == plan_id and 'H100' in e['renderer']
                and e['mujoco'] == '3.3.1' and len(e['source'])==3, 'incompatible cache')
        expected = {name(arm,t,j) for arm in ('U','C') for t in ids for j in range(3)}
        expected.add('pair.json')
        require(len(z.namelist())==len(expected) and set(z.namelist())==expected, 'missing frame')
    return v


def assign(rows, workers):
    loads = [0.]*workers
    pieces = [[] for _ in loads]
    def cost(r):
        return 4.26+.01092*r['length']+.04378*r['n_keep']
    for r in sorted(rows,key=cost,reverse=True):
        i = min(range(workers),key=loads.__getitem__)
        pieces[i].append(r['row'])
        loads[i] += cost(r)
    return pieces


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',required=True,type=Path)
    ap.add_argument('--source',type=Path,help='directory above pretrain/')
    ap.add_argument('--worker',type=int,default=0)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--seal',action='store_true')
    args = ap.parse_args()
    root = args.cache.resolve()
    plan = verify(root,deep=args.seal)
    pid = fingerprint(plan)
    rows = read(root/'episodes.json')
    keep = np.load(root/'keep.npy',mmap_mode='r',allow_pickle=False)
    require(0 <= args.worker < args.workers <= len(rows),'worker range')
    sealed = root/'PAIRED.json'
    require(args.seal or not sealed.exists(), 'already sealed')
    if not args.seal:
        import av
        require(av.__version__=='18.0.0','replay needs PyAV 18.0.0 in the simulation environment')
        require(args.source and args.source.is_dir(), 'need source folder')
        assets = asset_paths()
    pieces = (range(len(rows)) if args.seal else assign(rows,args.workers)[args.worker])
    versions = set()
    hashes = []
    for idx in pieces:
        t0 = time.monotonic()
        row = rows[idx]
        require(row['row']==idx,'out of order')
        ids = np.flatnonzero(keep[row['start']:row['start']+row['length']]).tolist()
        path = location(root,idx)
        if not args.seal and not path.exists():
            evidence = dict(plan=pid)
            stream = recorded(row,args.source.resolve(),evidence,assets)
            encode(stream,row,ids,path,evidence)
        v = validate(path,row,ids,pid)
        e = v['context']
        versions.add((e['renderer'],e['mujoco'],v['av']))
        if args.seal:
            hashes.append([idx,path.stat().st_size,sha(path)])
        elif plan['smoke'] or len(hashes)%25==0:
            print('PAIR_OK',idx,len(ids),round(time.monotonic()-t0,3),e['error'],flush=True)
        if not args.seal:
            hashes.append(idx)
    require(len(versions)==1,'do not mix renderers or encoders')
    if args.seal:
        payload = dict(plan=pid,episodes=len(rows),versions=list(next(iter(versions))),
                       inventory=hashes,code=sha(Path(__file__)),images=sha(Path(__file__).with_name('images.py')))
        if sealed.exists():
            require(read(sealed)==payload,'cache drift')
        else:
            dump(sealed,payload)
        print('SEALED',len(hashes),sum(h[1] for h in hashes),fingerprint(payload),payload['versions'])
    else:
        print('SHARD_DONE',args.worker,len(pieces))


if __name__=='__main__':
    main()
