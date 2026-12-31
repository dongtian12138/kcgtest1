"""Verify the restoration of the original grip state and isolate command
changes from movement of the arm and of the ring. Report blocked variants
and end-of-motion peaks without scoring any bounded experiment."""
from 进度 import *
from 试段 import points
from 临界复算 import sources
def window(x,lo,hi):
    a=raw(x/'trace.csv.sensing',14)
    entries=lines(x/'trace.csv.forces')
    rows=[]
    for z in entries:
        j=int(z['index'])
        if not lo<=j<=hi:continue
        part=a[a[:,1]==j]
        if not len(part):continue
        rows.append(dict(j=j,mode=int(z['act']),roll_read=part[0,5]-part[-1,5],
            from_deg=part[0,10],to_deg=part[-1,10],command_deg=part[0,10]-part[-1,10],
            depth=float(z['depth1']),delta_mm=float(z['depth1'])-float(z['depth0']),
            spin_rel_deg=math.degrees(float(z['spin1'])-float(z['spin0']))))
    return rows

def report():
    v='P55';t='C_L05';p,g,o=paths(v,t)
    f=p/'finish';primary=read(o/'整程.json')
    assert primary['original']=='STOP_GUARD' and primary['alarms']==2 and not primary['outcome']
    a=lines(f/'trajectory.csv.events');sel=lines(f/'trajectory.csv.shoulder')
    assert [(int(k['index']),int(k['event'])) for k in a]==[(208,2),(217,-1),(223,2)]
    assert int(sel[-1]['measure'])==220 and int(sel[-1]['tick'])%32==1
    old=float(sel[-1]['old']);new=float(sel[-1]['new'])
    z0=lines(f/'trajectory.csv.datum')[-1];assert new==float(z0['operating'])
    rec={}
    for k,end in [('committed',228),('balance_axial',208),('per_digit',213)]:
        x,d,ref=points(v,t,208,end,k);meta=read(ref)
        assert not meta['score'] and not meta['release']
        assert not meta['fixture_steps']
        row=meta['plan']
        assert row['inputs']['finish/trajectory.csv.at_208']==sha(f/'trajectory.csv.at_208')
        b=raw(d/'2.f64',22);loc=raw(d/'trace.csv.guard',78)
        peak=int(b[:,7:20:6].max(1).argmax())
        ptr=np.searchsorted(loc[:,0],row['pre_steps']+peak+1,side='right')-1
        st=window(d,208,end)
        datum=lines(d/'trace.csv.datum')
        step={}
        if k=='committed':
            m=datum[-1]
            assert old==float(m['operating']) and int(m['index'])==220
            for tag in ['observed','advance','spread_mm','axial_N']:assert m[tag]==z0[tag]
            assert not lines(d/'trace.csv.shoulder')
            for label,(w,unit,n) in ((q,(data['common'],stride,data['rows'])) for q,width,stride in sources for data in [meta['streams'][q]]):
                step[label]=row['pre_steps']+unit*(w+1)if w<n else None
            assert step['trace.csv.guard']==int(sel[-1]['tick'])+31
            assert step['2.f64']>int(m['step'])and step['thread.f64']>int(m['step'])
        if k=='per_digit':
            y=D/v/'瞬态/C_L05_208/per_digit_21120_24576/记录'
            for q,cols,stride in sources:
                z=raw(d/q,cols)[21120//stride:24576//stride]
                r=raw(y/q,cols)
                assert np.array_equal(z.view('u8'),r.view('u8')) and len(z)
        rec[k]=dict(ledger=sha(ref),turns=[q for q in st if q['mode']==6],event_count=sum(int(k['event'])>0 for k in meta['alerts']),
               changes=step,peak_N=meta['peak'],highest_index=int(loc[ptr,1]),peak_step=peak+1,notice=meta['reason'])
    temporal=[]
    for h in sorted((O/v/'瞬态/C_L05_208').glob('*.json')):
        m=read(h)
        if m['start']!=21120:continue
        temporal.append(dict(test=h.stem,receipt=sha(h),n=m['stop']-m['start'],peak=m['peak'],spin=m['spin_delta_deg'],alerts=len(m['events'])))
    write(o/'恢复选择核对.json',dict(script=sha(Path(__file__)),enrollment=sha(o/'登记.json'),main=sha(o/'整程.json'),
         reference_choice=sel[-1],alternate=rec,substeps=temporal,score_diagnostic=False))
    print('matched release',old,new,'branches',list(rec),'short windows',len(temporal))
if __name__=='__main__':assert __debug__;report()
