"""Test a phase-aware open wrist reset. Two exposures give a relative
slot target modulo 45 degrees, never an unwrapped turn count or a key.
Try the original phase first. A cyclic assignment (15 degrees) is only
a heuristic and is logged distinctly. The second proof is unchanged.
"""
from pathlib import Path
import sys,shutil,json
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 几何 import once
from 整程 import sha,read
def make(src,dst):
    doc=read(src.parent/'build.json')
    assert not dst.exists() and shutil.disk_usage(src).free>311*2**30
    for k,h in doc['source'].items():assert sha(src/k)==h,k
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__'))
    new=dst/'finish';shutil.copyfile(here/'腕机估角.py',new/'腕机估角.py')
    f=new/'光学接口.py'
    s=once(f.read_text(),'    def sample(a,pose,angle,line,which,clock):','''    from 腕机估角 import scan
    from 后环测高 import points
    origin,basis,_,_=fit_rim(points(empty,CENTER),True)
    axes=np.eye(4);axes[:3,:3]=basis;axes[:3,3]=origin
    def sample(a,pose,angle,line,which,clock):''')
    s=once(s,'            imgs={k:acquire(k,cable,4800+which)for k in optics}', '''            if which<0:
                raw=acquire('wrist',cable,7000-which)
                now=time.perf_counter()
                a0=scan(raw,empty,CENTER,axes,profile[0],fit_rim,rays)
                # Hold at the usual origin when unobservable. Encode a half-
                # degree angle separately from the unavailable sentinel.
                code=0
                if a0['why']=='measured' and a0['sector_delta']<=.5:
                    code=int(round(2*a0['angle']))+1
                a0.update(clock=clock,frame=-which,code=code,compute_s=time.perf_counter()-now)
                with (out/'phase.jsonl').open('a')as stream:
                    stream.write(json.dumps(a0,allow_nan=False)+'\\n')
                np.savez_compressed(out/('wrist_'+str(-which)+'.npz'),z=raw[0],rays=raw[1],matrix=raw[2])
                return code
            imgs={k:acquire(k,cable,4800+which)for k in optics}''')
    f.write_text(s)
    f=new/'continuous.cpp'
    s=once(f.read_text(),'    int verification=-1,views=-2;','''    int verification=-1,views=-2;
    int initial_view=0,rest_view=0,view_turn=-1;
    double initial_roll=0.;
    std::ofstream resets(std::string(log)+".reset");
    resets<<"turn,initial,open,upper_minus_start_deg,span_deg,method,inward_deg"<<std::setprecision(16)<<std::endl;''')
    key='            window_start=channel.center+sense*.5*r[7]*rad;'
    s=once(s,key,key+'''
            if(verification>=0 && j==verification-7 && sense>0. && view_turn==verification-15){
                const double room=r[7]-table[verification*COL+2];
                const double base=(window_start-initial_roll)/rad;
                double rel=.5*(rest_view-initial_view);
                double shift=0.;int mode_used=0;
                // No clipping at a limit. Uncertain or unproductive
                // observations retain the old approach. Check both nodes.
                if(initial_view>0 && rest_view>0 && std::abs(std::remainder(rel,45.))>3.){
                    for(double period : {45.,15.}){
                        double v=base+rel;
                        double h=v-period*std::floor(v/period);
                        if(h>=0. && h<=room && h<=r[7]){
                            shift=h;mode_used=int(period);break;
                        }
                    }
                }
                resets<<view_turn<<','<<initial_view<<','<<rest_view<<','<<base<<','<<r[7]<<','
                      <<mode_used<<','<<shift<<std::endl;
                window_start-=rad*shift;
            }''')
    key='            ledger.observe(p,f,j==count-1&&i>=N-3*p.sys.hz);'
    s=once(s,key,'''            // Late positive grasp and following open pause only.
            // Target is consumed three actions after the second exposure.
            if(verification<0 && support && i==0){
                if(!depth_camera)throw std::runtime_error("missing phase camera");
                initial_view=depth_camera(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,-(2*j+1),d->time);
                if(initial_view<0)throw std::runtime_error("initial exposure");
                initial_roll=twist_start;view_turn=j;rest_view=0;
            }
            if(open_test && verification<0 && j==view_turn+5 && i+1==N-p.sys.hz/2){
                rest_view=depth_camera(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,-(2*j+2),d->time);
                if(rest_view<0)throw std::runtime_error("open exposure");
            }
'''+key)
    key='        if(j>=3)channels.application=0.;'
    s=once(s,key,'''        if(verification>=0 && j==verification-2 &&
           (!mark.high || mark.chosen!=26.6 || reverse_next || !mark.bearing))
            throw std::runtime_error("invalid open regrasp");
'''+key)
    f.write_text(s)
    doc['parent']=sha(src.parent/'build.json');doc['revised_by']=sha(Path(__file__))
    for k in ['光学接口.py','continuous.cpp','腕机估角.py']:
        doc['source']['finish/'+k]=doc['changes']['finish/'+k]=sha(new/k)
    for k,h in doc['source'].items():assert sha(dst/k)==h,k
    (dst.parent/'build.json').write_text(json.dumps(doc,indent=1,ensure_ascii=False)+'\n')
if __name__=='__main__':
    assert __debug__;make(*[Path(x).resolve()for x in sys.argv[1:3]])
