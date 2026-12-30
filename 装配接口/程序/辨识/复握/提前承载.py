"""Change the registration itself at the measured end of travel. Neither
elapsed assembly progress nor a known connector state is given to the loop.
Test-only horizon stops after at most two newly acquired working strokes
if no prior vote. No dropped guard, deferred grip or changed pass condition.
"""
from pathlib import Path
import sys,json,shutil
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 整程 import sha,read
from 几何 import once
def make(old,new,short):
    doc=read(old.parent/'build.json')
    assert not new.exists()and shutil.disk_usage(old).free>311*2**30
    assert read(old/'model_provenance.json')['target'] in ('A','B','C')
    for k,v in doc['source'].items():assert sha(old/k)==v
    shutil.copytree(old,new,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    f=new/'finish/continuous.cpp'
    s=once(f.read_text(),'    int verification=-1,views=-2;','''    int verification=-1,views=-2;
    int shoulder=-1;
    std::ofstream loaded(std::string(log)+".shoulder");
    loaded<<"measure,tick,advance,increment,mean_spread_mm,old,new"<<std::setprecision(16)<<std::endl;''')
    key='        const bool flat=verification>=0 && j>=verification-3 && j<=verification+5;'
    s=once(s,key,'''        // The axial registration has finished before the next closure.
        // No high grip is entered while in backoff or guard recovery.
        if(shoulder>=0 && j==shoulder-2){
            if(!mark.high || mark.chosen!=26.6 || reverse_next || !mark.bearing || reg.off_crown)
                throw std::runtime_error("invalid open regrasp");
        }
        const bool flat=shoulder>=0 && j>=shoulder-2 && j<=shoulder+5;''')
    s=once(s,'(support?(j==verification?5.:24.):r[3])','(support?(flat?5.:24.):r[3])')
    s=once(s,'''                if(flat && j==verification-3 && mark.phase==2. && !reg.off_crown && mark.high)
                    mark.chosen=26.6;''','''                if(mark.phase==2. && mark.high && mark.bearing && !reg.off_crown &&
                   !reverse_next && !reg.active && !bridge.bad && j+3<count &&
                   table[(j+3)*COL]==6. && table[(j+3)*COL+2]>0. && shoulder!=j+3){
                    loaded<<j<<','<<step<<','<<mark.advance<<','<<mark.increment<<','<<mark.dispersal
                          <<','<<mark.chosen<<','<<26.6<<std::endl;
                    shoulder=j+3;
                    mark.chosen=26.6;
                }''')
    if short:
        s=once(s,'    int shoulder=-1;','    int shoulder=-1,observed_strokes=0;')
        s=once(s,'                    shoulder=j+3;','                    shoulder=j+3;++observed_strokes;')
        key='        if(verification>=0 && j==verification+6 && !torqued)'
        s=once(s,key,'''        // Stop only after an ordinary open, never credit the test horizon.
        if(shoulder>=0 && verification<0 && observed_strokes>=2 && j==shoulder+6)
            throw std::runtime_error("diagnostic open boundary");
'''+key)
    f.write_text(s)
    doc.update(precursor=sha(old.parent/'build.json'),horizon=2 if short else None,revision=sha(Path(__file__)))
    doc['source']['finish/continuous.cpp']=doc['changes']['finish/continuous.cpp']=sha(f)
    for k,h in doc['source'].items():assert sha(new/k)==h
    (new.parent/'build.json').write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n')
if __name__=='__main__':
    assert __debug__;make(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),'--short'in sys.argv)
