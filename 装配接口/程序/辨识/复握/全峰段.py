"""Leave the raw full run unchanged. Select every nominal contact sample
with a finger resultant above 30 N, merge overlapping +/-6 ms envelopes,
reproduce all original motor instructions and seal memory, then repeat
only the short neighborhoods with a held actuator vector. All selections
are made before the first finer integration. No global convergence claim.
"""
from pathlib import Path
import sys,os,json,inspect,math,hashlib,shutil,datetime
import numpy as np
import 复证峰窗 as driver
from 复证峰窗 import window,read,sha,table,execute
here=Path(__file__).resolve().parent
levels=[1,4,16,64]
def save(p,d):
    data=json.dumps(d,indent=1,allow_nan=False,ensure_ascii=False)+'\n'
    if p.exists():assert p.read_text()==data
    else:
        t=p.with_suffix('.part');t.write_text(data);t.replace(p)
def compile_one(m,d,offsets,schedule,reduced):
    code=inspect.getsource(driver.library)
    if reduced:
        code=code.replace("change+='    }'","change+='        next_supported_test=true;\\n    }'")
        assert 'next_supported_test=true'in code
    env=dict(vars(driver));exec(compile(code,'<support-aware-snapshot>','exec'),env)
    return env['library'](m,d,offsets,schedule,True)
def stamp(e,o):
    tag='A_L09';r=e/'整程'/tag;meter=r.with_name(tag+'-meter')
    trial=o/'整程'/(tag+'.json');a=read(trial)
    assert a['native_ok']and a['receipt']['trial_manifest']==sha(r/'manifest.json')
    src=meter/'2.f64';s=read(meter/'summary.json')
    assert s['stages']['finish']['file_sha256']==sha(src)
    raw=np.memmap(src,'<f8',mode='r').reshape(-1,22)
    assert not np.any(raw[:,[21,15,9]]) and (r/'digits.f32.fixture').stat().st_size==0
    # Compare double precision diagnostics with the kit's vector components
    # on the primary run and account for possible threshold rounding.
    digit=np.memmap(r/'digits.f32','<f4','r').reshape(-1,24)
    assert len(digit)==a['steps']
    def threshold(b):
        return np.flatnonzero(b.max(1)>30.)
    hits=threshold(raw[:,[19,13,7]])
    primary=[]
    for b in range(0,len(digit),30000):
        f=digit[b:b+30000,15:24].astype(float).reshape(-1,3,3)
        primary.extend((b+threshold(np.linalg.norm(f,axis=2))).tolist())
    assert np.array_equal(np.array(primary),hits+len(digit)-len(raw))
    assert abs(len(hits)/7680.-a['forces']['任一超30秒'])<1.e-10
    n=0;nodes={};ranges=[];pad=round(7680*.006)
    for row in table(r/'finish/trajectory.csv.forces'):
        i=int(row['index'])
        if i<0:continue
        right=n+int(row['steps']);act=int(row['act']);nodes[i]=(n,right,act)
        subset=hits[(hits>=n)&(hits<right)]
        if len(subset):
            assert act in (5,6);entry=i-2 if act==5 else i
            for group in np.split(subset,np.flatnonzero(np.diff(subset)>2*pad+1)+1):
                begin=int(group[0])-pad;end=int(group[-1])+pad+1
                assert begin>=n and end<=right
                ranges.append(dict(action=i,entry=entry,origin=nodes[entry][0],begin=begin,stop=end,count=len(group),
                   rise_events=1+int(np.sum(np.diff(group)>1)),above30_first=int(group[0]),above30_last=int(group[-1])))
        n=right
    assert n==len(raw)and sum(x['count']for x in ranges)==len(hits)
    assert all(x['stop']<=y['begin'] for x,y in zip(ranges,ranges[1:]))
    plan=dict(trial=sha(trial),manifest=a['receipt']['trial_manifest'],monitor=sha(src),production=sha(r/'digits.f32'),
        source=sha(Path(__file__)),capture=sha(here/'复证峰窗.py'),runner=sha(here/'单抓多窗.py'),program=sha(here.parents[1]/'短窗复核.py'),
        complete_steps=len(digit),original_rate=7680,selected=len(hits),levels=levels,pad=pad,windows=ranges,scored=False)
    dest=o/'峰段核查';dest.mkdir(exist_ok=True)
    save(dest/'范围.json',plan)
    return r,raw,plan,dest
def calculate(e,o,choice):
    r,raw,plan,dest=stamp(e,o);tag=r.name;fin=r/'finish';m=e/'A/模型'
    signals=read(r/'input.json')['source']
    assert all(sha(m/k)==u for k,u in signals.items())
    reg=read(o/'整程/A_L09.json')
    assert reg['witness_epochs']['canceled_at']==228 and reg['witness_epochs']['permitted']==dict(first=243,second=258)
    entry=sorted(set(w['entry']for w in plan['windows']));assert entry==[238,253]
    for j in entry:
        if choice and choice!=j:continue
        root=e/'全部峰段'/str(j);root.mkdir(parents=True,exist_ok=True)
        data=[w for w in plan['windows']if w['entry']==j];seq=[w['begin']-w['origin']for w in data]
        s=data[0]['origin'];stop=data[-1]['stop']-s;start=seq[0]
        profile=next(x for x in reg['qualification']if int(x['turn'])==j-15)
        prev=next(x for x in reg['regrasp']if int(x['turn'])==j-15)
        scheduled=prev['original']=='1'and prev['repeat']=='0' and prev['views']!='0'
        reduced=profile['request_support']=='1'
        assert scheduled==(j==253)and reduced==(j==238)
        cap=root/'capture.json'
        if not cap.exists():
            assert shutil.disk_usage(e).free>309*2**30
            lib=compile_one(m,root,seq,scheduled,reduced)
            save(cap,dict(plan=sha(dest/'范围.json'),binary=sha(lib),cpp=sha(root/'probe.cpp'),step=s,stop=stop,
                 state=sha(fin/f'trajectory.csv.at_{j}'),request_support=reduced,verification=scheduled))
        record=read(cap);lib=root/'probe.so'
        assert record['plan']==sha(dest/'范围.json') and record['binary']==sha(lib)and record['cpp']==sha(root/'probe.cpp')
        rec=execute(m,r,lib,root/'nominal',root,j,start,stop,0)
        assert np.array_equal(rec.view('<u8'),raw[s:s+stop].view('<u8'))
        packet={}
        for q,w in [('guard',78),('sensing',14)]:
            g=np.fromfile(root/('nominal/trace.csv.'+q),'<f8').reshape(-1,w)
            ref=np.memmap(fin/('trajectory.csv.'+q),'<f8',mode='r').reshape(-1,w)
            assert abs(len(g)-((s+stop)//32-s//32))<=1 and ref[s//32:s//32+len(g)].tobytes()==g.tobytes()
            packet[q]=dict(n=len(g),digest=hashlib.sha256(g.tobytes()).hexdigest())
        controls=(root/'actions').read_bytes();size=len(controls)//(stop-start)
        assert size%8==0 and size*(stop-start)==len(controls)
        save(dest/('动作%d.json'%j),dict(**record,common=stop,packets=packet,force=sha(root/'nominal/2.f64'),commands=sha(root/'actions')))
        print('verified',j,'nominal steps',stop,'intervals',len(data),flush=True)
        for w,b in zip(data,seq,strict=True):
            sub=root/str(b);sub.mkdir(exist_ok=True)
            span=w['stop']-w['begin']
            for key,content in [('event',(root/f'snap{b}').read_bytes()),('lip',(root/f'lip{b}').read_bytes()),
                   ('actions',controls[(b-start)*size:(b-start+span)*size])]:
                f=sub/key
                if not f.exists():f.write_bytes(content)
                assert f.read_bytes()==content
            out=[]
            for factor in levels:
                parent=sub/str(factor);x=execute(m,r,lib,parent,sub,j,b,b+span,factor);hz=7680*factor
                assert len(x)==span*factor
                y=raw[w['begin']:w['stop']]
                assert np.max(abs(x[factor-1::factor,0]-y[:,0]))<1.e-6 and np.max(abs(x[:,1]-1./hz))<1.e-10
                if factor==1:assert y.tobytes()==x.tobytes()
                assert not np.any(x[:,[21,15,9]])and not(parent/'cable_hand.f64').stat().st_size
                z=x[:,[19,13,7]];over=np.any(z>30.,axis=1)
                out.append(dict(factor=factor,samples=len(z),rate=hz,peak=z.max(0).tolist(),peak1=window(z,factor),
                    peak10=window(z,10*factor),impulse_Ns=(z.sum(0)/hz).tolist(),over30_steps=int(over.sum()),
                    over30_s=float(over.sum()/hz),zero_steps=int(np.sum((x[:,[17,11,5]]<=0).all(1))),force=sha(parent/'2.f64')))
            assert out[0]['over30_steps']==w['count']
            save(dest/('区间%d.json'%w['begin']),dict(**w,levels=out,records=sha(dest/('动作%d.json'%j)),
                actions=sha(sub/'actions'),snapshot=sha(sub/'event'),latches=sha(sub/'lip'),return_branch=sum((sub/'lip').read_bytes())))
            print(w['action'],w['count'],[round(max(s['peak']),2)for s in out],flush=True)
def summary(o):
    target=o/'峰段核查';plan=read(target/'范围.json');assert plan['source']==sha(Path(__file__))
    items=[target/('区间%d.json'%q['begin']) for q in plan['windows']]
    rows=[read(p)for p in items]
    result=[]
    for i,factor in enumerate(levels):
        group=[r['levels'][i]for r in rows];assert all(t['factor']==factor for t in group)
        total=sum(t['samples']for t in group)
        r=dict(factor=factor,steps=total,seconds=total/(7680.*factor),
            over30_s=sum(t['over30_s']for t in group),zero_steps=sum(t['zero_steps']for t in group),
            windows_over30=sum(t['over30_steps']>0 for t in group))
        for name in ['peak','peak1','peak10']:
            a=np.array([t[name]for t in group]);r[name]=np.max(a,axis=0).tolist()
            r[name+'_stage']=[rows[k]['action']for k in np.argmax(a,axis=0)]
        result.append(r)
        print(factor,r['peak'],r['over30_s'],r['windows_over30'])
    save(target/'汇总.json',dict(source=sha(Path(__file__)),plan=sha(target/'范围.json'),
         intervals={p.name:sha(p)for p in items},scope='only neighborhoods of the original over-30 samples',levels=result,scored=False))
if __name__=='__main__':
    assert __debug__
    e,o=map(lambda x:Path(x).resolve(),sys.argv[1:3])
    if sys.argv[3]=='total':summary(o)
    else:calculate(e,o,int(sys.argv[3]))
