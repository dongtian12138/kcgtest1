"""Small counterfactual at a single previous grasp. Reuse the validated
plant, original schedule and duty envelope. No physical edits or re-grading."""
from pathlib import Path
import sys,shutil,json,os
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 几何 import once
from 整程 import sha,read
def make(src,dst):
    doc=read(src.parent/'build.json');assert not dst.exists()
    assert doc['source']['finish/continuous.cpp']==sha(src/'finish/continuous.cpp')
    assert shutil.disk_usage(src).free>311*2**30
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__'))
    new=dst/'finish'
    for name in ('腕机估角.py','腕机限转.py'):shutil.copyfile(here/name,new/name)
    f=new/'光学接口.py'
    s=once(f.read_text(),'    def sample(a,pose,angle,line,which,clock):','''    from 腕机限转 import OpticalBrake
    observer=OpticalBrake(empty,CENTER,fit_rim,profile,rays)
    def sample(a,pose,angle,line,which,clock):''')
    s=once(s,'            imgs={k:acquire(k,cable,4800+which)for k in optics}', '''            if which<0:
                index=-which-1;op=index//100;slot=index%100
                raw=acquire('wrist',cable,7000+index)
                now=time.perf_counter()
                response=observer.observe(raw,op,clock)
                response.update(slot=slot,compute_s=time.perf_counter()-now,total_s=time.perf_counter()-start)
                with (out/'phase.jsonl').open('a')as stream:
                    stream.write(json.dumps(response,ensure_ascii=False,allow_nan=False)+'\\n')
                return int(response['brake'])
            imgs={k:acquire(k,cable,4800+which)for k in optics}''')
    f.write_text(s)
    f=new/'continuous.cpp'
    s=once(f.read_text(),'        double brake_start=-1.;','''        double brake_start=-1.;
        bool optical_stop=false,optical_pending=false;
        const int sample_period=p.sys.hz/4;''')
    key='            p.step(a.carried);'
    s=once(s,key,key+'''
            // It is impossible to act on the current image immediately.
            // Consume its result one full 250 ms sampling period later.
            if(support && i%sample_period==0 && brake_start<0. && !reg.active){
                optical_stop=optical_pending;
                if(!optical_stop){
                    if(!depth_camera || i/sample_period>=100)throw std::runtime_error("camera schedule");
                    int v=depth_camera(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,
                        -(j*100+i/sample_period+1),d->time);
                    if(v<0)throw std::runtime_error("slip exposure failed");
                    optical_pending=(v==1);
                }
            }''')
    s=once(s,'(jam>=.10 || reserve || one_pitch)','(jam>=.10 || reserve || one_pitch || optical_stop)')
    # Do not begin another closure with an unqualified registration.
    key='        if(j>=3)channels.application=0.;'
    s=once(s,key,'''        if(verification>=0 && j==verification-2 &&
           (!mark.high || mark.chosen!=26.6 || reverse_next || !mark.bearing))
            throw std::runtime_error("invalid open regrasp");
'''+key)
    f.write_text(s)
    doc['parent']=sha(src.parent/'build.json');doc['revised_by']=sha(Path(__file__))
    for k in ['光学接口.py','continuous.cpp','腕机估角.py','腕机限转.py']:
        doc['source']['finish/'+k]=doc['changes']['finish/'+k]=sha(new/k)
    for k,h in doc['source'].items():assert sha(dst/k)==h,k
    (dst.parent/'build.json').write_text(json.dumps(doc,indent=1,ensure_ascii=False)+'\n')
if __name__=='__main__':
    assert __debug__;make(*[Path(v).resolve()for v in sys.argv[1:3]])
