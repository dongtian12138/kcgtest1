"""Decode the actual browser files independently of the L encoder. Check every
lead against CAD coordinates and every displayed frame against its archive."""
import gzip,base64,numpy as np
from pathlib import Path
import os,argparse,json,csv,hashlib
from 硬件 import read,sha
def packet(path,var):
    raw=path.read_text().strip()
    assert raw.startswith('window.'+var+'=')and raw.endswith(';')
    return json.loads(raw.split('=',1)[-1][:-1])
def layout(viewer,project,ev,subset=False):
    now=read(ev/'场景来源.json');ref=project/'辨识/控制器/data/wiring.json'
    p=viewer/'硬件.js'
    assert sha(p)==now['arm_hand_file'] and now['lead_origin_sha']==sha(ref)
    geo=packet(p,'K_GEOMETRY');w=geo['wiring'];original=read(ref)
    assert all(w[k]==v for k,v in original.items()if k!='description')
    assert len(geo['shapes'])==21 and now['discarded']==['core','nut','band','socket']
    assert not {n['name']for n in geo['shapes']}.intersection(now['discarded'])
    assert hashlib.sha256(gzip.decompress(base64.b64decode(geo['geom']))).hexdigest()==now['arm_hand_sha']
    xy=np.array(w['rear_face_xy_mm']);index=np.array(w['index'])-1
    assert len(index)==len(set(index))==32 and len(set(w['unwired']))==96
    assert set(w['index']).isdisjoint(w['unwired']) and set(w['index']+w['unwired'])==set(range(1,129))
    assert np.array_equal(xy[index],w['wired_xy_mm'])
    rows=[]
    for item in now['connectors']:
        k=item['variant'];f=viewer/('接头-'+k+'.js');u=packet(f,'J35_PARTS')
        assert sha(f)==item['file'] and item['new_drawing']==u['glb']
        assert u['variant']==k and u['definition']==item['assembly']==read(ev/'编号'/(k+'.json'))['model_sha']
        parts={t['name']:t for t in u['parts']};ix=np.array(u['wiring'],int)-1
        plug=np.array(parts['P26_collet']['instances'])[:,:2]
        socket=np.array(parts['S20_collet']['instances'])[:,:2]
        assert plug.shape==socket.shape==(128,2)and np.array_equal(plug*np.array([-1,1]),socket)
        d=np.linalg.norm(xy[:,None,:]-plug[None,:,:],axis=2)
        frame=np.argmin(d,1);assert len(set(frame))==128 and np.array_equal(frame[index],ix)
        assert d.min(1).max()<1.e-7
        assert ('P26_pin'in parts)==(k in ('C','TE'))
        assert ('S20_hood'in parts)==(k!='A')
        if 'P26_pin'in parts:assert np.array_equal(plug,np.array(parts['P26_pin']['instances'])[:,:2])
        if 'S20_hood'in parts:assert np.array_equal(socket,np.array(parts['S20_hood']['instances'])[:,:2])
        assert u['lead_depth']==item['lead_plane_mm'] and u['clamp_depth']==item['mount_mm']
        rows.append(dict(model=k,assembly=u['definition'],receptacle_to_plug=128,
           wired_geometry=len(index),spare_geometry=len(w['unwired']),link_error_mm=float(d.min(1)[index].max()),
           pin_pairs=128 if k in ('C','TE') else 0,mechanical_only=k in ('A','B'),
           mechanical_mount_mm=u['clamp_depth'],visual_lead_mm=u['lead_depth'],record=item['file']))
    expect={'A','B','C','TE'}
    if subset:expect={read(p)['variant']for p in (ev/'整程').glob('*.json')}
    assert expect and set(a['model']for a in rows)==expect
    return dict(source=sha(ref),scene=sha(ev/'场景来源.json'),script=sha(Path(__file__)),original_arm_parts=21,checked=rows)
def read_column(buf,k,n,off,size,dtype):
    # The browser receives shuffled modular differences of bytes.
    x=np.frombuffer(buf,'u1',count=k*n*size,offset=off).reshape(k,size,n)
    v=np.cumsum(x,axis=2,dtype='u1')
    return np.ascontiguousarray(v.transpose(2,0,1)).view(dtype).reshape(n,k)
def inspect(viewer,ev,archive,tag):
    item=read(ev/'整程'/(tag+'.json'))
    witness=read(ev/'导帧'/(tag+'.json'))
    f=viewer/(tag+'.js')
    assert sha(f)==witness['payload']and witness['proof']==sha(ev/'整程'/(tag+'.json'))
    assert item['animation_input']==sha(archive/tag/'姿态.npz')==witness['source']
    pack=packet(f,'K_FRAME');d=pack['data'];z=gzip.decompress(base64.b64decode(pack['clip']))
    n=d['n'];assert n==witness['n']and len(z)==1060*n
    assert d['id']==item['name']==tag and d['result']==item['grade']and d['sha']==item['receipt']['trial_manifest']
    assert d['evidence']==item['retained']and d['variant']==item['variant']
    assert d['cores']==32 and d['radius']==3.5 and d['rate']==24
    assert bool(d['orbit'])==(item['lab']=='轨道')
    signals=read_column(z,87,n,0,4,'<f4')
    quant=np.cumsum(read_column(z,356,n,348*n,2,'<i2'),axis=0,dtype='<i2')
    w=quant[:,161:260].reshape(n,33,3)/20.
    with np.load(archive/tag/'姿态.npz',allow_pickle=False)as ref:
        assert np.array_equal(signals[:,0],ref['seconds'].astype('<f4'))
        assert np.array_equal(signals[:,1:5],ref['extra'].T.astype('<f4'))
        assert np.array_equal(signals[:,8:86].reshape(n,26,3),ref['channels'].transpose(2,0,1).astype('<f4'))
        assert np.array_equal(signals[:,86],ref['valid'])
        src=ref['wire'].transpose(2,0,1).astype('d')
        assert np.array_equal(quant[:,161:260].reshape(n,33,3),np.rint(src*20))
        assert np.array_equal(quant[:,260:].reshape(n,32,3),np.rint(ref['frame'].transpose(2,0,1).astype('d')*32766))
    maxerr=float(np.abs(w-src).max());assert maxerr<.02500001
    p=np.max(signals[:,74:77],axis=0);assert np.allclose(p,item['forces']['峰N'],atol=1.e-4,rtol=0)
    curve=np.diff(w,axis=1);drift=np.linalg.norm(curve,axis=2).sum(1)-550
    assert np.max(abs(drift))<1.0
    return dict(tag=tag,model=item['model'],case=sha(f),trial=d['sha'],frames=n,channels=78,
        nodes=33,directors=32,peak_error_N=float(np.max(abs(p-item['forces']['峰N']))),
        coordinate_error_mm=maxerr,display_length_error_mm=float(np.max(abs(drift))),
        physical_frames=item['wire']['frames'],physical_length_error_mm=max(abs(item['wire'][k]-550)for k in ('max_length_mm','min_length_mm')),
        mount_error_mm=item['wire']['max_root_error_mm'],copy_check_program=sha(Path(__file__)))
def emit(f,y):
    f.parent.mkdir(exist_ok=True,parents=True);t=f.with_suffix('.stage')
    t.write_text(json.dumps(y,ensure_ascii=False,allow_nan=False,indent=1)+'\n');t.replace(f)
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('project','viewer','proof','archive'):p.add_argument(k,type=Path)
    p.add_argument('--subset',action='store_true');p.add_argument('--case');p.add_argument('--geometry',action='store_true')
    a=p.parse_args();v=a.viewer/'回放数据';e=a.proof
    if a.geometry or not a.case:
        y=layout(v,a.project,e,a.subset);emit(e/'出线核对.json',y)
        print('CAD positions',[(q['model'],q['wired_geometry'],q['link_error_mm'])for q in y['checked']])
    tags=[a.case] if a.case else [k['id']for k in packet(v/'目录.js','K_RUNS')]
    for name in tags:
        r=inspect(v,e,a.archive,name);emit(e/'显示回读'/(name+'.json'),r)
        print(r['tag'],r['frames'],r['coordinate_error_mm'],r['display_length_error_mm'],flush=True)
