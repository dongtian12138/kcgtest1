"""Compare a newly finished registered run with the bytes actually retained
from a previous interruption. No missing bytes are filled or spliced back.
The final evidence and every metric must still come from the complete run.
"""
from pathlib import Path
import sys,os,tarfile,json,hashlib,subprocess as sp,argparse
import numpy as np
from 整程 import read,sha
interest={'bearing.f64','pressure.f64','separation.f64','0.f64','1.f64','2.f64','digits.f32',
 'digits.f32.hand','digits.f32.contact','digits.f32.split','digits.f32.fixture','harness.f64','orbit.f64','cable_hand.f64',
 'trajectory.csv','trajectory.csv.bridge','trajectory.csv.ticks','trajectory.csv.mesh',
 'trajectory.csv.qualification','trajectory.csv.reserve','trajectory.csv.transfer_state','trajectory.csv.policy',
 'trajectory.csv.lock','trajectory.csv.preload','trajectory.csv.events','trajectory.csv.datum','trajectory.csv.forces',
 'trajectory.csv.guard','trajectory.csv.poses','trajectory.csv.sensing','trajectory.csv.allocation','m2_steps.f64',
 'poses.npy','coordinates.npz','packets.npz','depth.npz','state.npz','tap.npz','carry.npz','index.json',
 'live.mjb','arm.mjb','input.json','prefix.json','start.json','harness.json','wire_contact.json'}
def emit(f,q):
    f.parent.mkdir(parents=True,exist_ok=True)
    t=f.with_suffix('.tmp');t.write_text(json.dumps(q,allow_nan=False,ensure_ascii=False,indent=1)+'\n');t.replace(f)
def archive(src):
    meta=next(z for z in map(json.loads,(src.parent/'closed.jsonl').read_text().splitlines())if z['tag']==src.name)
    assert meta['kind']=='prefix_only'and src.name=='current_'+meta['case']
    for name,h in meta['saved'].items():assert sha(src/name)==h
    tar=src/'整段.tar.zst';assert sha(tar)==(src/'整段.sha256').read_text().split()[0]
    entries={}
    with sp.Popen(['zstd','-dqc',str(tar)],stdout=sp.PIPE)as raw:
        with tarfile.open(fileobj=raw.stdout,mode='r|',bufsize=2**20)as stream:
            for f in stream:
                if not f.isfile():continue
                path=Path(f.name);leaf=path.name
                if leaf not in interest and not leaf.startswith('trajectory.csv.at_'):continue
                rel=path.relative_to('前缀');top=rel.parts[0]
                assert top in (meta['case'],meta['case']+'-meter')and '..' not in rel.parts
                if top==meta['case']and leaf in ('carry.npz','index.json','state.npz')and rel.parts[1] not in ('pickup','start'):continue
                n=f.size
                with stream.extractfile(f)as fp:h=hashlib.file_digest(fp,'sha256').hexdigest()
                entries[rel.as_posix()]=[n,h]
        while raw.stdout.read(1024*1024):pass
        assert raw.wait()==0
    tag=meta['case']
    for k,f in (('input.json','input.json'),('pickup/prefix.json','prefix.json'),('start/start.json','start.json'),('start/carry.npz','carry.npz')):
        assert entries[tag+'/'+k][1]==meta['saved'][f]
    assert entries[tag+'/pickup/index.json'][1]==read(src/'start.json')['prefix']
    o=dict(case=tag,archive=(src/'整段.sha256').read_text().split()[0],files=entries,station_count=meta['stages'])
    emit(src/'摘要.json',o)
    print(tag,len(entries),'saved bytes',sum(z[0]for z in entries.values()),'missing final delivery bytes',176*read(src/'prefix.json')['steps']-entries[tag+'-meter/0.f64'][0],flush=True)
def audit(src,root,ev,partial):
    h=read(src/'摘要.json');tag=h['case'];r=root/tag;f=r/'start'
    if partial and not(f/'carry.npz').is_file():return
    bound=next(x for x in map(json.loads,(src.parent/'closed.jsonl').read_text().splitlines())if x['tag']==src.name)
    assert src.name=='current_'+tag and bound['case']==tag and bound['stages']==h['station_count']
    assert (src/'整段.sha256').read_text().split()[0]==h['archive']
    assert len([k for k in h['files']if '/trajectory.csv.at_'in k])==h['station_count']
    for label,digest in bound['saved'].items():
        assert sha(src/label)==digest
        dst=('finish/'+label if label.startswith('trajectory.csv.at_')else 'pickup/'+label if label=='prefix.json'else
             label if label=='input.json'else 'start/'+label)
        assert h['files'][tag+'/'+dst][1]==digest
    assert sha(src/'start.json')==h['files'][tag+'/start/start.json'][1]
    for path in ('digits.f32','digits.f32.hand','digits.f32.contact','harness.f64','start/poses.npy','pickup/depth.npz','finish/trajectory.csv.sensing','finish/trajectory.csv.guard','finish/trajectory.csv.poses','finish/m2_steps.f64'):
        assert tag+'/'+path in h['files'],(tag,path)
    if read(src/'prefix.json')['request']['gravity']==0.:assert tag+'/orbit.f64'in h['files']
    for path in ('0.f64','1.f64','2.f64','bearing.f64'):
        assert tag+'-meter/'+path in h['files']
    assert sha(r/'input.json')==h['files'][tag+'/input.json'][1]
    a=read(src/'prefix.json');b=read(r/'pickup/prefix.json')
    assert a['steps']==b['steps'] and a['time_s']==b['time_s']
    assert a.pop('seconds')>=0. and b.pop('seconds')>=0. and a==b
    left=read(src/'start.json');right=read(f/'start.json')
    assert left.pop('prefix')==h['files'][tag+'/pickup/index.json'][1]
    assert right.pop('prefix')==sha(r/'pickup/index.json')
    assert left['log'].pop('wall_s')>=0 and right['log'].pop('wall_s')>=0 and left==right
    with np.load(src/'carry.npz',allow_pickle=False)as x,np.load(f/'carry.npz',allow_pickle=False)as y:
        assert set(x.files)==set(y.files)=={'live','arm','wire','line','estimate'}
        for key in x.files:assert np.array_equal(x[key],y[key]),key
    if partial:print('matched entry',tag,a['steps'],a['time_s']);return
    manifest=read(r/'manifest.json');assert sha(r/'result.json')==manifest['result.json']
    meter=root/(tag+'-meter');meta=read(meter/'summary.json')
    assert meta['evidence_sha']==sha(r/'result.json')
    entry=left['log']['ticks']+960
    assert meta['stages']['transfer']['steps']==a['steps'] and meta['stages']['entry']['steps']==entry
    for idx,name in enumerate(['transfer','entry','finish']):
        fpath=meter/(str(idx)+'.f64')
        assert fpath.stat().st_size==meta['stages'][name]['steps']*176 and sha(fpath)==meta['stages'][name]['file_sha256']
    press=read(ev/'全程止推'/(tag+'.json'))
    assert press['trace']==sha(meter/'bearing.f64') and press['records']==meta['measured_steps'] and press['input']==sha(r/'input.json')
    assert press['model']==read(meter/'registration.json')['model']
    skip={'pickup/index.json','pickup/prefix.json','start/start.json'}
    ok={}
    for path,(n,digest)in h['files'].items():
        x=root/path
        if path.startswith(tag+'/')and path[len(tag)+1:]in skip:continue
        if path.startswith(tag+'/'):
            part=path[len(tag)+1:]
            assert sha(x)==manifest[part],part
        assert x.is_file()and x.stat().st_size>=n,(tag,path,n)
        chk=hashlib.sha256();remaining=n
        with x.open('rb')as fp:
            while remaining:
                data=fp.read(min(remaining,2**20));assert data;chk.update(data);remaining-=len(data)
        assert chk.hexdigest()==digest,(tag,path,'saved range differs')
        ok[path]=dict(n=n,sha=digest)
    record=dict(name=tag,input=sha(r/'input.json'),result=sha(r/'result.json'),manifest=sha(r/'manifest.json'),
          steps_pickup=a['steps'],archive=h['archive'],checks=ok,compared_bytes=sum(v['n'] for v in ok.values()),
          program=sha(Path(__file__)),same_seam_fields=['live','arm','wire','line','estimate'],injected_bytes=0,
          number_saved_stations=h['station_count'],model=press['model'],old_entry_bytes_short=entry*176-h['files'][tag+'-meter/1.f64'][0],
          old_pickup_bytes_short=a['steps']*176-h['files'][tag+'-meter/0.f64'][0],
          status='new run from tray, independently checked up to last available raw bytes',rescored=False)
    emit(ev/'中断重验'/(tag+'.json'),record);print(tag,len(ok),record['compared_bytes'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks are required')
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--build',action='store_true');p.add_argument('--partial',action='store_true');p.add_argument('--tag')
    x=p.parse_args()
    for f in sorted((x.folder/'截停清单').glob('current_*')):
        if x.tag and f.name!='current_'+x.tag:continue
        if x.build:archive(f)
        audit(f,x.folder/'工况',x.dest,x.partial)
