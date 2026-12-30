"""One preregistered, TE-only closed-loop pilot. Trained on TE09 geometry,
no independent transfer claim. The measured two-camera-time relative phase
of external flats determines whether the proposed grasp can be attempted.
The grip, lead, 5.5 degree proof reserve, guard and evaluator are unchanged."""
import os,sys,math,shutil,datetime,json,ctypes
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,once,read,sha,table
def prepare(src,m,grid):
    a=read(src.parent/'build.json')
    assert all(sha(src/k)==u for k,u in a['source'].items())
    shutter=read(grid)
    assert shutter['middle']==4.75 and shutter['fingers']==[3.,6.5]
    r=shutter['offset_analytic']
    assert abs(r-23.6728*math.radians(1.75)/math.sin(math.pi/3))<1.e-8
    assert not m.exists()
    shutil.copytree(src,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    f=m/'finish/continuous.cpp'
    t=f.read_text()
    t=once(t,'    int initial_view=0,rest_view=0,view_turn=-1;','''    int initial_view=0,rest_view=0,view_turn=-1;
    // Bias in the two-dimensional controlled hand frame only.
    double aim_side[2]={},seat_bias=0.;
    const double paired_shift='''+repr(float(r))+''';''')
    key="                resets<<view_turn"
    t=once(t,key,'''                // Empirical proposal for this TE grip, modulo one of
                // eight sectors. Relative optical readings are half degrees.
                // No angle wrapping to a shortened or impossible stroke.
                if(initial_view>0 && rest_view>0 && std::abs(std::remainder(rel,45.))>3.){
                    const double v=base+rel-18.25;
                    const double h=v-45.*std::floor(v/45.);
                    if(h>=0. && h<=room && h<=r[7]){
                        shift=h;mode_used=60;seat_bias=paired_shift;
                        const auto axis=tripod::apply({0.,0.,window_start-rad*h},tripod::n[1]);
                        for(int k=0;k<2;k++)aim_side[k]=axis[k]*paired_shift;
                    }
                }
'''+key)
    key='                if(spread)a.goal[2]=start[2]-ramp*tripod::hover;'
    t=once(t,key,'''                if(seat_bias>0. && j==verification-7 && r[7]>0.)
                    for(int k=0;k<2;k++)a.goal[k]+=ramp*aim_side[k];
'''+key)
    # Static centre in the opening reference. Keep the regular transverse
    # shear admittance; a contact can dislodge the gripper from its target.
    key='const double track=reg.anchor[k]+reg.adjust[k]-actual;'
    t=once(t,key,'''const double track=reg.anchor[k]+reg.adjust[k]-actual+
                        (seat_bias>0. && flat?aim_side[k]:0.);''')
    f.write_text(t)
    a['source']['finish/continuous.cpp']=a['changes']['finish/continuous.cpp']=sha(f)
    a.update(reference=sha(src.parent/'build.json'),pilot=sha(Path(__file__)),grid=sha(grid),test_only=True,
             inward_phase_correction_deg=-18.25,lateral_registration_mm=r)
    (m.parent/'build.json').write_text(json.dumps(a,indent=1,ensure_ascii=False)+'\n')
def launch(z,v):
    e=z/'新策略/终检版';src=e/'后缘/TE';tag='TE_L09';trial=z/'记录'/tag;ref=src/tag
    root=e/'对槽/TE';m=root/'模型';grid=v/'实握载荷/双指对槽/TE_L09.json'
    assert shutil.disk_usage(e).free>315*2**30
    if not m.exists():prepare(src/'模型',m,grid)
    q=read(root/'build.json');assert q['pilot']==sha(Path(__file__))
    assert all(sha(m/k)==r for k,r in q['source'].items())
    prior=read(src/'build.json')
    assert [k for k,r in prior['source'].items()if q['source'][k]!=r]==['finish/continuous.cpp']
    item=read(ref/'receipt.json');assert item['station']==208 and item['source']==sha(trial/'manifest.json')
    assert item['build']==q['reference']
    j=208;f=ref/'trace.csv.forces'
    before=sum(int(a['steps']) for a in table(f)if 208<=int(a['index'])<216)
    assert before>80000
    dst=v/'对槽';dst.mkdir(exist_ok=True,parents=True);r=dst/'登记.json'
    if not r.exists():
        r.write_text(json.dumps(dict(trial=tag,station=j,reference=sha(ref/'receipt.json'),build=sha(root/'build.json'),code=q['pilot'],
             registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),input=sha(trial/'manifest.json'),shared_min=before,
             observed_reset=sha(ref/'trace.csv.reset'),fitted_on_same_episode=True,scored=False,
             condition='more feed retained after opening, rolling 100 ms moment up, no extra contact with flange or trip, report all three peaks',
             command_bias_mm=q['lateral_registration_mm'],phase_offset_deg=q['inward_phase_correction_deg']),indent=1)+'\n')
    assert read(r)['build']==sha(root/'build.json')
    os.chdir(m);run(m,trial,root/tag,j)
    fflush=ctypes.CDLL(None).fflush;fflush.argtypes=[ctypes.c_void_p];fflush.restype=ctypes.c_int
    if fflush(None):raise OSError('history flush')
    print(table(root/tag/'trace.csv.reset'))
if __name__=='__main__':
    assert __debug__;launch(*[Path(k).resolve() for k in sys.argv[1:3]])
