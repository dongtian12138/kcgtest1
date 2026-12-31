"""Can the controller acquire a second loaded exterior flank after the
current ring is demonstrably shy of the seat? One additional measured
regrasp only. Never transfer an old positive vote across a visible gap.
"""
from pathlib import Path
import json,sys,os,datetime,ctypes,shutil
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import read,sha,table,run,once
def prepare(s):
    s=once(s,'        if(at && j==at+6)return;', '''        if(at && j==at+21)return;
        if(at && j==at+6 && !regrip_position)return;''')
    key='    int ramp_end=-1;'
    s=once(s,key,key+'''
    bool positive_gap=false,regrip_position=false;''')
    s=once(s,'views=-2;moving_estimate=0.;','views=-2;positive_gap=false;moving_estimate=0.;')
    s=once(s,'                if(views<0)throw std::runtime_error("optical reconstruction failed");','''                if(views<0)throw std::runtime_error("optical reconstruction failed");
                positive_gap=views==2;
                if(positive_gap)views=0;''')
    s=once(s,'            previous_work=complete && !ok && release.station==shoulder?release.station:-1;',
            '''            // The veto invalidates positive evidence. A reliable
            // measured rotation may guide positioning only.
            regrip_position=positive_gap && complete && !ok && release.station==shoulder &&
                            !reg.active && !bridge.bad && !reverse_next;
            previous_work=complete && !ok && views!=0 && release.station==shoulder?release.station:-1;''')
    s=once(s,'j==clock_turn+8 && previous_work==clock_turn &&',
          'j==clock_turn+8 && regrip_position &&')
    # The measured registration resolution is a half degree. Demand
    # nonoverlapping bins at the two exposures. Only position is affected.
    s=once(s,'std::remainder(net,45.)>1.', 'std::remainder(net,45.)>.5')
    s=once(s,'        if(j>=3)channels.application=0.;','''        if(at && j==at+9 && registered_turn!=at+15)return;
        if(j>=3)channels.application=0.;''')
    return s
def launch(d,v):
    u=v/'合力';old=d/'承载回落/C';new=d/'相邻再握/C';m=new/'模型';a=old/'模型';tag='C_L01'
    f=u/'回落对照.json';res=read(f)
    assert res['meets_comparison'] and res['actual']['gate']['views']=='0' and not res['release_granted']
    assert res['actual']['receipt']==sha(old/tag/'receipt.json')
    doc=read(old/'build.json')
    assert all(sha(a/k)==s for k,s in doc['source'].items())
    key='finish/continuous.cpp';cam='finish/光学接口.py'
    cpp=prepare((a/key).read_text())
    sensor=once((a/cam).read_text(),'            return 1 if compatible else 0',
        '''            # Distinguish an observed gap from an unavailable image.
            visible=len(checks)==2 and all(r.get('status')=='gap' and
                           r['minimum_mm']>r['margin_mm'] for r in checks)
            return 1 if compatible else 2 if visible else 0''')
    if not m.exists():
        assert shutil.disk_usage(d).free>315*2**30
        shutil.copytree(a,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
        for k,s in [(key,cpp),(cam,sensor)]:
            (m/k).write_text(s);doc['source'][k]=doc['changes'][k]=sha(m/k)
        doc.update(start=sha(f),previous_trial=sha(old/'build.json'),next_grip=sha(Path(__file__)))
        (new/'build.json').write_text(json.dumps(doc,indent=1,ensure_ascii=False)+'\n')
    b=read(new/'build.json');assert b['next_grip']==sha(Path(__file__))
    assert all(sha(m/k)==s for k,s in b['source'].items())
    assert {k for k,s in read(old/'build.json')['source'].items()if b['source'][k]!=s}=={key,cam}
    reg=u/'相邻登记.json';plan=dict(case=tag,turn=133,last=153,one_additional=True,scored=False,
      starting=sha(old/tag/'trace.csv.at_133'),prefix=sha(f),previous=sha(old/tag/'receipt.json'),version=b['next_grip'],
      control=sha(new/'build.json'),registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      criterion='match previous raw record through opening. Next grip must advance after reopening without a higher peak, alarm, fixture or cable contact. No old release evidence and no scoring.')
    if not reg.exists():reg.write_text(json.dumps(plan,indent=1)+'\n')
    else:assert read(reg)==dict(plan,registered=read(reg)['registered'])
    assert not (new/tag).exists()
    os.chdir(m);run(m,d/'合力输入/来源'/tag,new/tag,133)
    f=ctypes.CDLL(None).fflush;f.argtypes=[ctypes.c_void_p];f.restype=ctypes.c_int
    if f(None):raise OSError('flush')
    print(table(new/tag/'trace.csv.clock'),table(new/tag/'trace.csv.regrasp'))
if __name__=='__main__':assert __debug__;launch(*[Path(x).resolve() for x in sys.argv[1:3]])
