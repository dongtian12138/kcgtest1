"""Check the recovered power-stroke alternative against the original full
arm path on each available high-rate channel. Do not merge the segments."""
from 进度 import *
from 封存 import reference_rows
def check(v,t,mode,start,offset,limit):
    u,m,o=paths(v,t)
    key=Path('跨抓')/mode/f'{t}_{start}_{offset}_{limit}'
    doc=read((O/v/key).with_suffix('.json'))
    x=D/v/key;d=x/'记录';a=read(x/'登记.json')
    assert doc['registration']==sha(x/'登记.json') and not doc['scored']
    ref=lines(u/'finish/trajectory.csv.forces')
    at=sum(int(r['steps'])for r in ref if 0<=int(r['index'])<start)+offset
    led=lines(d/'trace.csv.forces');count=sum(int(r['steps'])for r in led if int(r['index'])>=0)
    rows=raw(d/'thread.f64',18);tips=raw(d/'2.f64',22)
    assert count==len(rows)==len(tips)
    keys=[('2.f64',m/'2.f64',22,1),('thread.f64',u/'finish/m2_steps.f64',18,1)]
    keys.extend(('trace.csv.'+k,u/('finish/trajectory.csv.'+k),w,s) for k,w,s in [
             ('poses',31,1),('mesh',4,1),('sensing',14,32),('guard',78,32)])
    streams={}
    for tag,source,w,div in keys:
        z=raw(d/tag,w);ref=reference_rows(v,t,source,w,at//div,(at+count)//div)
        n=min(len(z),len(ref))
        t0=np.flatnonzero((ref[:n].view('u8')!=z[:n].view('u8')).any(1))
        match=int(t0[0]) if len(t0)else n
        streams[tag]=dict(shared=match,test=len(z),verifiable=len(ref),
            equal=match==len(z)==len(ref),sha=sha(d/tag))
        assert doc['channels'][tag]['sha']==sha(d/tag)
    release=[r for r in doc['entry'] if int(r['release'])]
    clear=bool(release and led[-1]['index']=='-1' and int(led[-1]['steps'])==23040 and
       (rows[-23040:,9:11]>0.).all() and (rows[-23040:,13]==128).all()and(rows[-23040:,14]>0.).all()
       and not tips[-23040:,[4,10,16,9,15,21]].any())
    detail=dict(from_tray=False,scored=False,case=t,version=v,mode=mode,independent_motion=True,trial=sha(x/'登记.json'),
        evidence=sha((O/v/key).with_suffix('.json')),compared_to=sha(o/'整程.json'),channels=streams,
        verified_step_count=count,overlap=all(s['equal']for s in streams.values()),hold3=clear,peak=doc['peaks'],
        minimum_stop=rows[-23040:,10].min()if clear else None,script=sha(Path(__file__)))
    write((O/v/'跨抓与主试'/mode/(key.name+'.json')),detail)
    print(mode,count,'physical overlap',streams['2.f64']['shared'],detail['overlap'],clear,detail['minimum_stop'])
if __name__=='__main__':assert __debug__;check(*sys.argv[1:4],*map(int,sys.argv[4:]))
