"""Probe inside the terminal *verification*, which does not have a native
restart point. Replay from the preceding positive turn. Rebuild the order
only from decisions taken before that turn. Require bitwise agreement of
the nominal trace, the incoming controller history and its actual event.
A sampled actuator vector is held only for the short integration comparison.
"""
from pathlib import Path
import sys,inspect,os,hashlib,json,math
import numpy as np
import 单抓多窗 as core
from 单抓多窗 import execute,window,table,sha,read,once
from 复证票据 import trace
here=Path(__file__).resolve().parent
def library(m,folder,offsets,scheduled,renewed):
    key='    std::vector<double> scheduled;'
    change='\n    if(at>0){\n'
    if renewed:change+='        gap_deferred=true;\n'
    if scheduled:change+='''
        if(at<7 || shoulder!=at)throw std::runtime_error("expected shoulder command");
        verification=at;scheduled.assign(table,table+count*COL);
        double* v=scheduled.data()+verification*COL;
        constexpr double span=12.+5.5;
        if(v[0]!=6. || v[2]<span || scheduled[(at-7)*COL+7]<span)throw std::runtime_error("invalid replay window");
        v[1]*=std::sqrt(span/v[2]);v[2]=span;
        table=scheduled.data();
'''
    change+='    }'
    # Preserve all 128 branch latches separately. The raw Station format
    # deliberately remains unchanged. Never infer a lip state from pressure.
    pattern='        std::ifstream sample(scratch+"/actions",std::ios::binary);'
    restore='''        {
            std::ifstream in0(scratch+"/lip",std::ios::binary);
            in0.read((char*)p.interface.reversed,sizeof(p.interface.reversed));
            if(!in0)throw std::runtime_error("missing lip state");
        }
'''
    t=once(inspect.getsource(core.original.compile_window),'str(f),str(sdk/','str(f),*flags(src),str(sdk/')
    at="    anchor='    if(at)Station(source,true).visit(at,p,memory,a,sensor,wrist,out);'"
    t=once(t,at,'    s=s.replace('+repr(key)+','+repr(key+change)+')\n'+at)
    t=once(t,pattern,restore+pattern)
    hook='if(index_probe==first0)Station(scratch+"/event",false).visit(at,p,memory,a,sensor,wrist,out);'
    shots=[]
    for off in offsets:
        shots.append('''if(index_probe=='''+str(off)+'''){
                Station(scratch+"/snap'''+str(off)+'''",false).visit(at,p,memory,a,sensor,wrist,out);
                std::ofstream out0(scratch+"/lip'''+str(off)+'''",std::ios::binary);
                out0.write((const char*)p.interface.reversed,sizeof(p.interface.reversed));
                if(!out0)throw std::runtime_error("record lip");
            }''')
    t=once(t,hook,'\n            '.join(shots))
    env=dict(vars(core.original),flags=core.flags)
    exec(compile(t,'<independent-probe>','exec'),env)
    return env['compile_window'](m,folder)
def run(e,o,tag):
    f=o/'瞬时失载'/(tag+'.json');d=read(f);tr=e/'整程'/tag;m=e/tag.split('_')[0]/'模型'
    archive=read(o/'整程'/f.name);rec=tr/'finish';log=tr.with_name(tag+'-meter')/'2.f64'
    assert archive['native_ok']and d['trajectory']==sha(tr/'manifest.json') and sha(log)==d['digest']['2.f64']
    assert all(sha(m/k)==v for k,v in read(tr/'input.json')['source'].items())
    assert archive['mission']==sha(m/'finish/continuous.cpp')
    assert archive['controller']==sha(m/'control/load_guard.hpp')
    votes=table(rec/'trajectory.csv.regrasp');renew=table(rec/'trajectory.csv.gap')
    assert trace(votes,renew)['permitted']==archive['witness_epochs']['permitted']
    raw=np.memmap(log,'<f8',mode='r').reshape(-1,22)
    ix=int(np.argmax(raw[:,[19,13,7]].max(1)))
    events=[('zero',a['first'])for a in d['events']if a['count']==1]+[('peak',ix)]
    stages={};s=0
    for row in table(rec/'trajectory.csv.forces'):
        i=int(row['index'])
        if i<0:continue
        n=int(row['steps']);stages[i]=(s,s+n,int(row['act']));s+=n
    assert s==len(raw)
    picked={};pad=round(7680*.006)
    for kind,i in events:
        key,=[t for t,(a,b,act) in stages.items()if a<=i<b]
        a,b,act=stages[key];assert act in (6,5) and a+pad<=i<b-pad
        turn=key-2 if act==5 else key;assert stages[turn][2]==6
        picked.setdefault((key,turn),[]).append((kind,i))
    out=o/'瞬态';out.mkdir(parents=True,exist_ok=True)
    for (k,turn),targets in picked.items():
        start=stages[turn][0]
        prior=[q for q in votes if int(q['open'])<turn]
        status=[q for q in renew if int(q['open'])<turn]
        canceled=trace(prior,status)['canceled_at']
        schedule=bool(prior and int(prior[-1]['turn'])==turn-15 and prior[-1]['original']=='1'
                      and prior[-1]['repeat']=='0' and prior[-1]['views']!='0')
        station=rec/f'trajectory.csv.at_{turn}';assert sha(station)==read(tr/'manifest.json')['finish/'+station.name]
        print('target',k,turn,targets,schedule,canceled,flush=True)
        root=e/'多窗'/tag/str(k);root.mkdir(parents=True,exist_ok=True)
        offsets=[int(i-start-pad)for _,i in targets]
        first=min(offsets);last=max(offsets)+2*pad+1
        stamp=dict(code=sha(Path(__file__)),input=sha(f),model=archive['mission'],guard=archive['controller'],event=sha(station),indices=offsets,
                turn=turn,scheduled=schedule,renewed=canceled,prior_commands=sha(rec/'trajectory.csv.regrasp'),
                observer=sha(Path(core.original.__file__)),driver=sha(Path(core.__file__)))
        if (root/'capture.json').exists():
            got=read(root/'capture.json');lib=root/'probe.so'
            assert got==dict(stamp,library=sha(lib))
        else:
            lib=library(m,root,offsets,schedule,canceled is not None)
            (root/'capture.json').write_text(json.dumps(dict(stamp,library=sha(lib)),indent=1)+'\n')
        sample=execute(m,tr,lib,root/'nominal',root,turn,first,last,0)
        expect=raw[start:start+last]
        assert len(sample)==len(expect)and sample.tobytes()==expect.tobytes()
        guards={}
        for key,width in [('guard',78),('sensing',14)]:
            prev=np.memmap(rec/('trajectory.csv.'+key),'<f8',mode='r').reshape(-1,width)
            actual=np.fromfile(root/('nominal/trace.csv.'+key),'<f8').reshape(-1,width)
            off=start//32
            assert len(actual)>0 and abs(len(actual)-((start+last)//32-off))<=1
            assert prev[off:off+len(actual)].tobytes()==actual.tobytes(),key
            guards[key]=dict(records=len(actual),start=off,sha=hashlib.sha256(actual.tobytes()).hexdigest())
        print('shared',last,'packets',guards['guard']['records'],flush=True)
        size=(root/'actions').stat().st_size//(last-first)
        assert size%8==0 and size*(last-first)==(root/'actions').stat().st_size
        for (kind,i),off in zip(targets,offsets,strict=True):
            cap=root/(kind+'_'+str(i));cap.mkdir(exist_ok=True)
            begin=i-pad;end=i+pad+1
            cmd=(root/'actions').read_bytes()[(off-first)*size:(off-first+end-begin)*size]
            assert len(cmd)==(end-begin)*size
            for name,buf in [('actions',cmd),('event',(root/('snap'+str(off))).read_bytes()),('lip',(root/('lip'+str(off))).read_bytes())]:
                if not (cap/name).exists():(cap/name).write_bytes(buf)
                assert (cap/name).read_bytes()==buf
            mem=(cap/'lip').read_bytes()
            assert len(mem)==128 and set(mem)<={0,1}
            rec0=dict(case=tag,event=kind,stage=k,step_zero=i,source=sha(f),referenced=sha(log),binary=sha(lib),
                instrument=sha(root/'probe.cpp'),driver=sha(Path(__file__)),original_rate=7680,original_s=raw[i,0],
                start_clock=raw[begin-1,0],start_step=begin,stop_step_exclusive=end,capture_step=start,capture_stage=turn,
                unchanged=True,rows=[],record=sha(root/'nominal/2.f64'),shared=last,shared_targets=len(targets),packets=guards,
                commands=sha(cap/'actions'),snapshot=sha(cap/'event'),lip_state=sha(cap/'lip'),lip_reverse_count=sum(mem),recovered=stamp)
            for factor in [1,2,4,8,16,32,64]:
                p=cap/str(factor);val=execute(m,tr,lib,p,cap,turn,off,off+end-begin,factor)
                assert len(val)==(end-begin)*factor and np.max(abs(val[factor-1::factor,0]-raw[begin:end,0]))<1.e-6
                if factor==1:assert val.tobytes()==raw[begin:end].tobytes()
                assert np.max(abs(val[:,1]-1./(7680*factor)))<1.e-10
                x=val[:,[19,13,7]];ring=(val[:,[17,11,5]]>0).sum(1)
                assert not np.any(val[:,[21,15,9]]) and not (p/'cable_hand.f64').stat().st_size
                rec0['rows'].append(dict(factor=factor,rate=7680*factor,peak_N=x.max(0).tolist(),average_peak_1ms_N=window(x,factor),
                   average_peak_10ms_N=window(x,10*factor),impulse_Ns=(x.sum(0)/(7680*factor)).tolist(),
                   ring_0_to_3=np.bincount(ring,minlength=4).tolist(),unloaded_us=int((ring==0).sum())*1.e6/(7680*factor),
                   min_sum_N=float(val[:,[17,11,5]].sum(1).min()),sha=sha(p/'2.f64')))
            (out/(tag+'_'+kind+'_'+str(i)+'.json')).write_text(json.dumps(rec0,indent=1,allow_nan=False)+'\n')
            print('complete',kind,i,[round(max(x['peak_N']),3)for x in rec0['rows']],flush=True)
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
