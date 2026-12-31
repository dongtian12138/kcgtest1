"""Source- and timing-checked subdivision at a completed early turning
stroke. Requires the nominal reader to reproduce the physics and control
history. No grading and no re-use inside the full run.
"""
from pathlib import Path
import sys,math,json,os,hashlib
import numpy as np
from 封版 import ad,sha,read,origin
from 复证峰窗 import library,window,execute
from 比对实参 import report,write
import csv
def sparse(f,w):
    return np.memmap(f,dtype='<f8',mode='r',shape=(f.stat().st_size//(w*8),w))
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def check(U,v,tag,turn):
    e=U/v/'新策略/联试整程';r=e/'整程'/tag;meter=r.with_name(tag+'-meter');t=r/'finish'
    assert tag.startswith('A_') and (t/f'trajectory.csv.at_{turn}').exists()
    with (t/'trajectory.csv.forces').open() as h:rows=[a for a in csv.DictReader(h)if a.get('steps','').isdigit()and a.get('index','').isdigit()]
    pos=next(i for i,x in enumerate(rows)if int(x['index'])==turn)
    assert pos<len(rows)-1 and rows[pos]['act']=='6'
    # For a completed, ordinary stroke no renewal or pending transfer
    # has to be restored. A later terminal stroke needs a different audit.
    with (t/'trajectory.csv.regrasp').open()as h:before=[a for a in csv.DictReader(h)if int(a['turn'])<turn]
    assert not any(int(x['work'])or int(x['original'])or int(x['repeat'])or int(x['release'])for x in before)
    lo=sum(int(x['steps'])for x in rows[:pos]);n=int(rows[pos]['steps'])
    raw=sparse(meter/'2.f64',22)[lo:lo+n]
    assert len(raw)==n and not np.any(raw[:,[21,15,9]])
    ch=[19,13,7];x=raw[:,ch];index=int(np.argmax(x.max(1)))
    leads=[46,192,768];tail=47;assert n>index+tail and index>max(leads)
    offsets=[index-w for w in leads]
    b=min(offsets);end=index+tail
    m=e/'A/模型';p=U/v/'局部核峰'/tag/str(turn);p.mkdir(exist_ok=True,parents=True)
    inputs=read(r/'input.json');assert all(sha(m/k)==h for k,h in inputs['source'].items())
    reg=report/v/'实参.json';a=next(z for z in read(reg)['data']if z['name']==tag)
    assert a['input']==sha(r/'input.json')and a['assembly']==sha(m/'finish/continuous.cpp')
    plan=dict(plant=sha(m/'model_provenance.json'),case=tag,turn=turn,controller=a['controller'],input=a['input'],source=sha(Path(__file__)),
        loaded=sha(t/f'trajectory.csv.at_{turn}'),lo=lo,n=n,within=index,selected=lo+index,measured_s=float(raw[index,0]),
        duration=n/7680,levels=[1,4,16,64],lead=leads,tail=tail,scored=False,compiled_from=sha(origin/'复证峰窗.py'),
        trial=digest(raw),peak_by_finger=x.max(0).tolist(),coincident=x[index].tolist(),raw_1ms=window(x,1),raw_10ms=window(x,10),
        raw_100ms=window(x,100),fixed_force=raw[index,[21,15,9]].tolist(),above_for_digit=int((x[:,int(np.argmax(x[index]))]>30).sum()))
    if not(p/'plan.json').exists():
        lib=library(m,p,offsets,False,False)
        write(p/'plan.json',dict(plan,lib=sha(lib)))
    else:
        lib=p/'probe.so';assert read(p/'plan.json')==dict(plan,lib=sha(lib))
    nominal=execute(m,r,lib,p/'nominal',p,turn,b,end,0)
    assert nominal.tobytes()==raw[:end].tobytes()
    packet={}
    for q,w in [('guard',78),('sensing',14)]:
        g=sparse(p/'nominal'/('trace.csv.'+q),w);full=sparse(t/('trajectory.csv.'+q),w)
        assert len(g)>1 and abs(len(g)-((lo+end)//32-lo//32))<=1 and g.tobytes()==full[lo//32:lo//32+len(g)].tobytes()
        packet[q]=dict(common=len(g),sha=digest(g))
    blob=(p/'actions').read_bytes();size=len(blob)//(end-b);assert size*(end-b)==len(blob)
    out=[]
    for first,lead in zip(offsets,leads,strict=True):
        base=p/('lead'+str(lead));base.mkdir(exist_ok=True)
        for name,s in [('event',(p/('snap'+str(first))).read_bytes()),('actions',blob[(first-b)*size:]),('lip',(p/('lip'+str(first))).read_bytes())]:
            if not (base/name).exists():(base/name).write_bytes(s)
            assert (base/name).read_bytes()==s
        for factor in plan['levels']:
            f=base/str(factor);y=execute(m,r,lib,f,base,turn,first,end,factor)
            assert len(y)==(end-first)*factor and np.max(abs(y[factor-1::factor,0]-raw[first:end,0]))<1e-6
            if factor==1:assert raw[first:end].tobytes()==y.tobytes()
            assert not np.any(y[:,[21,15,9]]) and not (f/'cable_hand.f64').stat().st_size
            a1=y[(lead-46)*factor:];scope=a1[:,ch]
            assert len(scope)==93*factor
            out.append(dict(lead_steps=lead,factor=factor,rate_hz=factor*7680,peak=scope.max(0).tolist(),first_tick=scope[:factor].max(0).tolist(),
                subsequent=scope[factor:].max(0).tolist(),peak1=window(scope,factor),peak10=window(scope,10*factor),
                timestamp_us=((np.argmax(scope,axis=0)+1)*1.e6/(7680*factor)).tolist(),over30_us=float(np.count_nonzero(scope.max(1)>30)*1.e6/(7680*factor)),
                size=len(scope),aligned=digest(a1),actions=sha(base/'actions'),snap=sha(base/'event'),lip=sha(base/'lip')))
            print(tag,turn,lead,factor,np.round(scope.max(0),3),round(max(out[-1]['peak1']),3),flush=True)
    write(report/v/'力峰'/(tag+'_'+str(turn)+'.json'),dict(**plan,packets=packet,steps_recreated=len(nominal),matched_force=digest(nominal),
      observed=out,common_range=[lo+index-46,lo+end],summary='fixed inputs, original nominal grade preserved'))
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],int(sys.argv[4]))
