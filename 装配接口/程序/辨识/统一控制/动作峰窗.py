"""A local convergence diagnostic. Retain the actual 240 Hz command stream,
never reinterpret a refined sample as a replacement for the full trial."""
from pathlib import Path
import sys
from 封版 import sha,read
from 比对实参 import report,write
from 同参核查 import procedure
from 顺序票据 import trace
import 复证峰窗 as pulse
def check(U,v,tag):
    e=U/v/'新策略/联试整程';o=report/v/'地面'
    s=read(o/'整程'/(tag+'.json'));assert s['native_ok']and s['mechanical_observation']
    run=procedure(pulse.run,trace=trace)
    run(e,o,tag)
    files=sorted((o/'瞬态').glob(tag+'_*.json'))
    seen={}
    for f in files:
        x=read(f);assert x['unchanged']and x['original_rate']==7680
        assert [r['factor']for r in x['rows']]==[1,2,4,8,16,32,64]
        assert x['driver']==sha(Path(pulse.__file__))
        seen[f.name]=dict(digest=sha(f),phase=x['stage'],shared=x['shared'],case=x['case'],type=x['event'],
            instants=[max(y['peak_N'])for y in x['rows']],milliseconds=[max(y['average_peak_1ms_N'])for y in x['rows']])
    top,=[a for a in seen.values()if a['type']=='peak']
    assert abs(top['instants'][0]-max(s['forces']['峰N']))<1.e-5
    write(o/'峰窗回读'/(tag+'.json'),dict(program=sha(Path(__file__)),decision=sha(Path(__file__).with_name('顺序票据.py')),
          source=sha(o/'整程'/(tag+'.json')),scores_unchanged=True,factors=[1,2,4,8,16,32,64],windows=seen))
    print('peak windows',top['phase'],top['instants'])
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
