"""Offline comparison on identical original depth samples. Use a coarse
global set of 15 exterior phases plus one crest spacing either side of
the fitted phase. A changed bin is logged even if it has higher confidence.
This prospective implementation is never substituted inside a prior test.
"""
import numpy as np,sys,json,inspect,time,math
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 腕机估角 import sha,read,points,readimg,wrap
import 外环配准 as original
def candidate(s):
    k='    full=slice(None);phases=np.arange(0.,45.,.5)'
    assert s.count(k)==1
    return s.replace(k,'''    full=slice(None)
    phases=np.unique(np.r_[np.arange(0.,45.,3.),np.mod(theta+np.arange(-3.,3.1,.5),45.)])''')
def stream(z,v,tag):
    src=z/'记录'/tag;m=z/'构建'/tag.split('_')[0]/'模型'
    sys.path[:0]=[str(m/'finish'),str(m)]
    from twin import rays
    from twin.route import CENTER
    from twin.estimate import fit_rim
    with np.load(src/'pickup/depth.npz')as x:empty=[x['fixture_'+k]for k in ['z','rays','matrix']]
    O,B,_,_=fit_rim(points(empty,CENTER),True);axes=np.eye(4);axes[:3,:3]=B;axes[:3,3]=O
    rays.usd('nut');length=31. if tag.startswith('TE')else 30.31
    env=dict(vars(original));exec(compile(candidate(inspect.getsource(original.angle)),'<candidate>','exec'),env)
    fast=env['angle']
    output=v/'随环/时延';output.mkdir(exist_ok=True,parents=True)
    def test(img,origin,file,index):
        functions=[original.angle,fast]
        order=[0,1]if index%2==0 else [1,0]
        estimates=[None,None];times=[0.,0.]
        for k in order:
            t=time.perf_counter()
            estimates[k]=functions[k](img,empty,CENTER,axes,length,fit_rim,rays)
            times[k]=time.perf_counter()-t
        assert all(origin[k]==val for k,val in estimates[0].items())
        a,b=estimates
        def code(x):return int(round(x['angle']*2))+1 if x.get('sector_delta',99.)<=.5 else 0
        return dict(image=sha(file),reference=code(a),candidate=code(b),same=code(a)==code(b),
            full_s=times[0],short_s=times[1],which_first=order[0],shift_equal=a.get('trim_shift_mm')==b.get('trim_shift_mm'),
            retained=b['why'],estimated=b.get('angle'),delta=b.get('sector_delta'))
    def write(name,r,control):
        items=dict(observations=r,full=sha(here/'外环配准.py'),previous=sha(control),source=sha(Path(__file__)),tag=tag,
           scored=False,physically_replayed=False,latency_of_hardware=False,compares_raw_bytes=True,
           sensor_measured=False,same=sum(x['same']for x in r),changed=sum(not x['same']for x in r))
        for k in ['full_s','short_s']:items[k]=np.percentile([x[k]for x in r],[50,95,100]).tolist()
        print(name,len(r),items['changed'],*[round(items[k][0],4)for k in ['full_s','short_s']],flush=True)
        (output/name).write_text(json.dumps(items,indent=1,allow_nan=False)+'\n')
    for archive in sorted((v/'随环/同图').glob(tag+'_*.json')):
        f=v/'腕机角度'/archive.name;old=read(f);r=[]
        for i,(frame,hint) in enumerate(zip(old['input_records'],read(archive)['frames'],strict=True)):
            path=z/'新策略/测角'/tag/old['branch']/frame['sample']
            assert sha(path)==hint['input']==frame['sha']
            r.append(test(readimg(path),hint['observation'],path,i))
        write(archive.name,r,archive)
    if tag=='C_L01':
        f=v/'合力/随环驱动.json';r=[]
        for i,snap in enumerate(read(f)['exposures']['captures']):
            path=z/'新策略/随环驱动/C/C_L01/camera'/('phase_%s.npz'%snap['frame'])
            assert sha(path)==snap['image_sha']
            with np.load(path)as a:img=[a[k]for k in ['z','rays','matrix']]
            r.append(test(img,snap,path,i))
        write('回握图码.json',r,f)
if __name__=='__main__':assert __debug__;stream(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
