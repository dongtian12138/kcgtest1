"""Compare the same closed pre-test state until normal regrasp. A failed
tactile handoff cannot be converted to an assembly decision by this scan."""
from 进度 import *
from 接触扇区 import get
from 起点与独立整程 import diff
from 临界复算 import sources
def analyze():
    v='P70';t='C_L11';start=194;end=198
    base=f'接续试段/release_loss/{t}_179_228'
    old=D/v/base/'记录';published=read(O/v/(base+'.json'))
    config=old.parent/'登记.json';assert sha(config)==published['registration']and not published['scored']
    rows=lines(old/'trace.csv.forces');first=next(a for a in rows if int(a['index'])==start)
    before=sum(int(r['steps']) for r in rows if 0<=int(r['index'])<start)
    report=[]
    for name in ('original','hold_plane','encoder_release'):
        folded=base if name=='original'else f'同抓/release_loss/{name}/{t}_{start}_{end}'
        p=D/v/folded/'记录';record=O/v/(folded+'.json');doc=read(record)
        assert not doc['scored'] and not read(p/'run.json')['warnings']
        row=lines(p/'trace.csv.forces')
        if name!='original':
            assert row[0]==first and doc['entry']['locked']==sha(config)
            for x in ('','.ctrl'):
                assert doc['entry']['signals'][f'finish/trajectory.csv.at_{start}'+x]==sha(old/(f'trace.csv.rest_{start}'+x))
        k=next(r for r in lines(p/'trace.csv.transfer_state')if int(r['index'])==196)
        w=next(r for r in lines(p/'trace.csv.regrasp')if int(r['open'])==198)
        a=get(v,p/'2.f64',22);s=get(v,p/'trace.csv.guard',78)
        t0=int(s[0,0])-int(round(s[0,3]*7680));hit=int(k['hit'])
        idx=sum(int(r['steps'])for r in row if 0<=int(r['index'])<195)
        length=int(next(r['steps']for r in row if int(r['index'])==195))
        plate=a[idx:idx+length,[21,15,9]]
        touched=(plate>0).any(1)
        assert k['evidence']=='0' and k['new_ready']=='0'and w['release']=='0'and hit>0
        if name=='original':assert int(touched.sum())==597
        else:assert not touched.any()
        metrics=dict(name=name,source=sha(record),tick=hit,verified_release=False,
          peak_plate_N=plate.max(0).tolist(),plate_steps=int(touched.sum()),
          relative_ms=None if not touched.any()else float((int(np.argmax(touched))+t0+idx+1-hit)/7.68),
          risk_active=int((s[(s[:,1]==195),71]>0).sum()))
        if name!='original':
            screen=read(O/v/'分段余量'/('-'.join(folded.split('/'))+'.json'))
            assert screen['trace']==sha(record)
            tight=read(O/v/'松力轨迹'/('-'.join(folded.split('/'))+'_195_步间.json'))
            surface=O/v/'松力轨迹'/('-'.join(folded.split('/'))+'_195_有限面.json')
            assert tight['pilot']==folded and tight['finite']==sha(surface)
            assert read(surface)['pilot']==sha(record) and tight['action']==195
            metrics.update(grouped_lower_mm=screen['lower_mm'],stepwise_lower_mm=tight['bounds']['min_lower_bound_mm'],
                           conservatively_clear=screen['eligible_distal_screen'])
        report.append(metrics)
    common={}
    for name,width,sub in sources:
        streams=[]
        for m in ['hold_plane','encoder_release']:
            folder=D/v/'同抓/release_loss'/m/'C_L11_194_198/记录'
            streams.append(get(v,folder/name,width))
        count=diff(*streams)
        first_t=int(get(v,folder/'trace.csv.guard',78)[0,0])
        assert count>=(report[1]['tick']-first_t)//sub-1
        common[name]=count
    out=dict(case=t,formal=False,source=sha(Path(__file__)),before=before,replay=report,prefix_until_lift=common)
    write(O/v/'未确认卸力间隙.json',out)
    for r in report:print(r['name'],r['plate_steps'],np.round(r['peak_plate_N'],3),r.get('grouped_lower_mm'))
if __name__=='__main__':assert __debug__;analyze()
