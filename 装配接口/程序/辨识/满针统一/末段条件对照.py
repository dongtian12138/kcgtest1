"""Local control experiment data only. Guard against credit for overlap,
a different receipt, missing end state, or a regraded original run."""
from 进度 import *
from 接触扇区 import get
from 试段 import control
from 受力全窗 import worst

def one(v,where):
    file=O/v/(where+'.json');s=read(file);r=D/v/where;d=r/'记录';q=read(r/'登记.json')
    t=q['case'];k=where.split('/')[-2];pair='entry'in s
    assert s.get('scored' if pair else 'score') is False and q['scored']is False
    assert s['entry' if pair else 'plan']==q and read(d/'receipt.json')['registration']==sha(r/'登记.json')
    assert q['program']['program']==hashlib.sha256(control(v,k).encode()).hexdigest()
    f=get(v,d/'2.f64',22);b=get(v,d/'thread.f64',18)
    assert len(f)==len(b)==s['steps'if pair else 'count']
    m=lines(d/'trace.csv.qualification')[-1];j=int(m['turn'])
    folded=(O/v/'分段余量'/('-'.join(where.split('/'))+'.json'))
    x=read(folded);assert x['trace']==sha(file)
    assert np.all(b[-23040:,9:11]>0)and np.all(b[-23040:,13]==128)and np.all(b[-23040:,14]>0)
    assert np.max(abs(f[-23040:,[7,13,19,4,10,16,9,15,21]]))==0 and not f[:,[9,15,21]].any()
    assert not (d/'cable_hand.f64').stat().st_size and not s['alerts']
    assert s['held3'if pair else 'clear3'] and int(m['current'])==1
    assert max(abs(f[:,[19,13,7]].max(0)-s['peak']))<1.e-9
    extra=O/v/('预检分组-'+k+'-'+t+'.json')
    grouped=read(extra) if extra.exists() else None
    if grouped:assert grouped['pilot']==sha(file)
    return dict(v=v,trial=t,source=where,mode=k,assembly=q['program']['program'],raw=sha(file),score=False,
      action=j,started=int(q['start']),steps=len(b),reference_identical_rows=s['streams']['2.f64']['common']if not pair else None,
      proof_mJ=1000.*(float(m['actual_work_J'])-float(m['required_J'])),
      approach_mNm=1000.*(float(m['approach_peak_Nm'])-float(m['required_Nm'])),
      peaks=s['peak'],mean100=[float(worst(f[:,i],100)[0])for i in [19,13,7]],
      stop_min3=float(b[-23040:,10].min()),local_lower=x['lower_mm'],local_upper=x['minimum_sample_mm'],
      full_layout_forecast=grouped['worst_grouped_mm']if grouped else None,
      boundary_record=sha(folded),regrouped=sha(extra)if grouped else None)

def compile_notes():
    items=[one(*e)for e in [
      ('P70','试段/support_check/C_L09_193_213'),('P69','试段/support_check/C_L13_238_273'),
      ('P70','同抓/forward_budget/support_check/C_L11_223_243'),('P69','试段/whole_contact/C_L17_223_228')]]
    assert len({y['assembly']for y in items[:3]})==1
    prev=D/'P69/试段/wrist_rise/C_L17_193_228/记录'
    q=lines(prev/'trace.csv.qualification')[-1]
    assert q['turn']=='223' and q['current']=='0'
    difference=1000.*(float(q['approach_peak_Nm'])-float(q['required_Nm']))
    n=sum(int(r['steps'])for r in lines(prev/'trace.csv.forces')if 0<=int(r['index'])<223)
    prior=read(O/'P69/试段/wrist_rise/C_L17_193_228.json')
    assert prior['streams']['2.f64']['common']>=n
    a=D/'P69/整程/C_L17/finish/trajectory.csv.at_223'
    assert read(D/'P69/试段/whole_contact/C_L17_223_228/登记.json')['inputs']['finish/'+a.name]==sha(a)
    evidence=dict(graded=False,version_count=2,probes=items,previous_223_mNm=difference,
        previous_223_file=sha(prev/'trace.csv.qualification'),formula=sha(O/'P73/三指触测下界.json'),
        reader=sha(Path(__file__)))
    write(O/'P73/末段条件对照.json',evidence)
    for y in items:
        print(y['trial'],round(max(y['peaks']),2),round(max(y['mean100']),2),
                   round(y['stop_min3'],2),round(y['proof_mJ'],3),y['local_lower'],y['full_layout_forecast'])
if __name__=='__main__':assert __debug__;compile_notes()
