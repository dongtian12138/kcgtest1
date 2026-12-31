"""Compare the same absolute time interval when subdivision began long
before that interval. No changes to physics, signals or solver calls. The
saved inputs cover both starts and the entire region of interest.
"""
import sys,json,math,hashlib,shutil
from pathlib import Path
import numpy as np
from 复证峰窗 import execute,read,sha,window
here=Path(__file__).resolve().parent
def compare(e,o,number):
    f=o/'峰段核查';t=read(f/'敏感峰.json');focus=read(f/t['episode'])
    assert t['original']==sha(f/t['episode']) and t['action']==253
    old=read(f/'范围.json')
    j=focus['entry'];root=e/'全部峰段'/str(j);motion=read(f/f'动作{j}.json')
    u=[q for q in old['windows']if q['entry']==j and q['stop']<=t['begin']]
    assert len(u)==2 and number in [0,1];picked=u[number]
    a=e/'整程/A_L09';m=e/'A/模型'
    assert all(sha(m/k)==x for k,x in read(a/'input.json')['source'].items())and sha(a/'manifest.json')==old['manifest']
    assert motion['state']==sha(a/f'finish/trajectory.csv.at_{j}') and motion['binary']==sha(root/'probe.so')
    assert motion['force']==sha(root/'nominal/2.f64')and motion['commands']==sha(root/'actions')
    first=u[0]['begin']-focus['origin'];start=picked['begin']-focus['origin'];end=focus['stop']-focus['origin']
    delta=focus['begin']-picked['begin'];width=t['stop']-t['begin']
    initial=read(f/('区间%d.json'%picked['begin']))
    src=root/str(start);out=root/('prior%d'%start)
    assert end-start==width+delta and delta>0 and end<=motion['stop']
    assert shutil.disk_usage(e).free>315*2**30
    out.mkdir(exist_ok=True)
    assert initial['snapshot']==sha(src/'event')and initial['latches']==sha(src/'lip')
    actions=(root/'actions').read_bytes();size=len(actions)//(motion['stop']-first);assert size*(motion['stop']-first)==len(actions)
    commands=actions[(start-first)*size:(end-first)*size]
    assert commands[-width*size:]==(root/str(focus['begin']-focus['origin'])/'actions').read_bytes()
    for name,buf in [('event',(src/'event').read_bytes()),('actions',commands),('lip',(src/'lip').read_bytes())]:
        if not(out/name).exists():(out/name).write_bytes(buf)
        assert (out/name).read_bytes()==buf
    raw=np.memmap(root/'nominal/2.f64','<f8',mode='r').reshape(-1,22)[start:end]
    def measure(x,k):
        z=x[:,[19,13,7]];step=int(np.argmax(z[:,2]))
        return dict(factor=k,peak=z.max(0).tolist(),time_F3_us=(step+1)*1.e6/(7680.*k),
                 first_tick_peak=z[:k].max(0).tolist(),after_tick_peak=z[k:].max(0).tolist(),
                 actual_cluster=z[old['pad']*k:-old['pad']*k].max(0).tolist(),
                 impulse=(z.sum(0)/(k*7680)).tolist(),peak1=window(z,k),peak10=window(z,k*10),
                 overshoot_ms=float(np.sum(z.max(1)>30.)*1000./(7680*k)))
    data=[]
    for scale in (1,64):
        p=out/str(scale);y=execute(m,a,root/'probe.so',p,out,j,start,end,scale)
        assert len(y)==len(raw)*scale and np.max(abs(y[scale-1::scale,0]-raw[:,0]))<1.e-6
        if scale==1:assert y.tobytes()==raw.tobytes()
        assert not np.any(y[:,[21,15,9]])and not(p/'cable_hand.f64').stat().st_size
        Z=y[delta*scale:]
        assert len(Z)==width*scale
        q=measure(Z,scale)
        print('earlier steps',delta,'factor',scale,'peak',q['peak'],'old switch',q['first_tick_peak'],flush=True)
        data.append(dict(**q,stream=sha(p/'2.f64'),aligned=hashlib.sha256(Z.tobytes()).hexdigest(),samples=len(y)))
    rec=dict(test=sha(Path(__file__)),posthoc=True,scored=False,start=initial['begin'],earlier_s=delta/7680,
         base=sha(f/'敏感峰.json'),target=sha(f/t['episode']),state=initial['snapshot'],drive=sha(out/'actions'),
         start_clock=raw[delta-1,0],end_clock=raw[-1,0],common_target_instructions=focus['actions'],records=data)
    (f/('提前切换%d.json'%number)).write_text(json.dumps(rec,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':assert __debug__;compare(*[Path(x).resolve() for x in sys.argv[1:3]],int(sys.argv[3]))
