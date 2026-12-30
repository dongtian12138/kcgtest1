"""Matched TE replay using only the saved at-223 state plus prior scheduler
decisions and wrist camera codes. Compare a constant radial plan versus
increasing radial pressure in response to measured torsion on a side wall.
The control variant can run only after all original high-rate streams match.
"""
from pathlib import Path
import os,sys,math,shutil,datetime,json,ctypes,hashlib
import numpy as np
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,once,read,sha,table
TAG='TE_L09';J=223
def prep(z,store,variant):
    e=z/'新策略/终检版';src=e/'对槽/TE';old=src/TAG;root=e/'对槽同姿'
    source=root/'来源'/TAG;t=z/'记录'/TAG
    prior=read(old/'receipt.json');assert not prior['scored']and prior['station']==208
    assert prior['source']==sha(t/'manifest.json') and prior['build']==sha(src/'build.json')
    assert read(src/'build.json')['pilot']==sha(here/'双边复握.py')
    posture=old/'trace.csv.at_223';last=table(old/'trace.csv.regrasp')[0]
    assert int(last['open'])==J-10 and last['original']=='1'and last['repeat']==last['release']=='0'
    qual=table(old/'trace.csv.qualification')[0]
    assert all(qual[k]=='0'for k in ['stop','retry','reverse_count','request_support','pressure_test'])
    phase,=table(old/'trace.csv.reset');assert int(phase['method'])==60
    first=float(phase['upper_minus_start_deg']);relative=.5*(int(phase['open'])-int(phase['initial']))
    v=first+relative-18.25;delta=v-45.*math.floor(v/45.)
    assert abs(delta-float(phase['inward_deg']))<1e-12
    req=read(t/'finish/request.json');assert req['actions'][J][0]==6
    originals=read(t/'manifest.json')
    for k in ['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','harness.json','wire_contact.json','finish/request.json']:
        assert originals[k]==sha(t/k)
        dest=source/k;dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists():dest.symlink_to(t/k)
        assert dest.resolve()==t/k
    target=source/'finish/trajectory.csv.at_223'
    if not target.exists():target.symlink_to(posture)
    assert target.resolve()==posture
    manifest={k.relative_to(source).as_posix():sha(k)for k in sorted(source.rglob('*'))if k.is_file()and k.name!='manifest.json'}
    if not (source/'manifest.json').exists():(source/'manifest.json').write_text(json.dumps(manifest,indent=1)+'\n')
    assert manifest==read(source/'manifest.json')
    ref=read(src/'build.json');m=root/variant/'模型';base=src/'模型'
    assert all(sha(base/k)==x for k,x in ref['source'].items())
    if not m.is_dir():
        shutil.copytree(base,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
        f=m/'finish/continuous.cpp';key='    std::vector<double> scheduled;'
        s=once(f.read_text(),key,key+'''
    // Restore the original second-grip scheduler from the already read
    // two-frame decision. The command span is identical to the one that
    // produced this checkpoint, not inferred from later motion.
    if(at>0){
        if(!mark.high||mark.chosen!=23.1421||!mark.bearing||at<7)
            throw std::runtime_error("not a paired hold");
        verification=at;
        scheduled.assign(table,table+count*COL);
        double* vv=scheduled.data()+verification*COL;
        constexpr double span=12.+5.5;
        if(vv[0]!=6. || vv[2]<span || scheduled[(at-7)*COL+7]<span)
            throw std::runtime_error("insufficient room");
        vv[1]*=std::sqrt(span/vv[2]);vv[2]=span;
        table=scheduled.data();seat_bias=paired_shift;
        const double start_roll=channel.center+.5*table[(at-7)*COL+7]*rad-rad*'''+repr(delta)+''';
        const auto axis=tripod::apply({0.,0.,start_roll},tripod::n[1]);
        for(int k=0;k<2;k++)aim_side[k]=axis[k]*paired_shift;
    }''')
        f.write_text(s)
        if variant=='carry':
            f=m/'control/load_guard.hpp';key='                if(x.proof){'
            f.write_text(once(f.read_text(),key,'''                // Keep the same 19.6 N closure reference during this
                // registered side-wall stroke. Keep original relief,
                // reserve and independent supervisor dynamics.
                if(flat_finish && turn)nominal=19.6;
'''+key))
        for key in ['control/load_guard.hpp','finish/continuous.cpp']:
            ref['source'][key]=ref['changes'][key]=sha(m/key)
        ref.update(test_only=True,code=sha(Path(__file__)),saved=sha(posture),reference=sha(src/'build.json'),variant=variant,
           optical_state=sha(old/'trace.csv.reset'),station_qualification=sha(old/'trace.csv.qualification'))
        (m.parent/'build.json').write_text(json.dumps(ref,ensure_ascii=False,indent=1)+'\n')
    b=read(m.parent/'build.json')
    assert b['code']==sha(Path(__file__))and b['saved']==sha(posture)
    assert all(sha(m/k)==x for k,x in b['source'].items())
    if variant=='carry':
        baseline=read(root/'replay/build.json')
        assert [k for k,w in b['source'].items()if w!=baseline['source'][k]]==['control/load_guard.hpp']
        ok=read(store/'恢复核对.json');assert ok['same']and ok['program']==b['code']
    return m,old,source
def execute(z,v,variant):
    o=v/'对槽';assert variant in ('replay','carry')
    m,old,source=prep(z,o,variant);p=m.parent/TAG
    if variant=='carry'and not (o/'握力登记.json').is_file():
        (o/'握力登记.json').write_text(json.dumps(dict(program=sha(Path(__file__)),build=sha(m.parent/'build.json'),
             station=sha(old/'trace.csv.at_223'),starting=J,reference=sha(o/'恢复核对.json'),protocol='change only the radial plan on main turn; do not relax guard or reserve',
             goal='more retained advance through opening, identical fixture clearance requirement, no trip and no higher peak force',
             time=datetime.datetime.now(datetime.timezone.utc).isoformat(),scored=False),indent=1)+'\n')
    if not(p/'receipt.json').exists():
        os.chdir(m);run(m,source,p,J)
        fn=ctypes.CDLL(None).fflush;fn.argtypes=[ctypes.c_void_p];fn.restype=ctypes.c_int
        if fn(None):raise OSError('native logger flush')
    if variant=='replay':
        prior=table(old/'trace.csv.forces');i=sum(int(f['steps'])for f in prior if 0<=int(f['index'])<J)
        pairs={}
        for key,w in [('2.f64',22),('thread.f64',18),('pressure.f64',12),('bearing.f64',9),('trace.csv.poses',31),('trace.csv.mesh',4),('trace.csv.guard',78),('trace.csv.sensing',14)]:
            a,b=[np.memmap(q/key,'<f8',mode='r').reshape(-1,w)for q in (old,p)]
            if w in (78,14):a=a[a[:,1]>=J]
            else:a=a[i:]
            n=min(len(a),len(b));d=np.flatnonzero(np.any(a[:n].view('<u8')!=b[:n].view('<u8'),axis=1))
            h=int(d[0])if len(d)else n
            pairs[key]=dict(rows=len(b),old_rows=len(a),matched=h,original=hashlib.sha256(a.tobytes()).hexdigest(),new=sha(p/key))
            print(key,h,len(a),len(b))
        same=all(t['matched']==t['rows']==t['old_rows']and t['new']==t['original']for t in pairs.values())
        doc=dict(tag=TAG,same=same,program=sha(Path(__file__)),first_index=i,source=sha(old/'receipt.json'),station=sha(old/'trace.csv.at_223'),
            streams=pairs,receipt=sha(p/'receipt.json'),result=read(p/'run.json'),trial=read(old/'run.json')['decision'])
        (o/('恢复核对.json'if same else'首差诊断.json')).write_text(json.dumps(doc,indent=1)+'\n')
        assert same and doc['result']['decision']==doc['trial']
if __name__=='__main__':assert __debug__;execute(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
