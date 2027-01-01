"""Reconstruct the command and observation histories of same-start
braking experiments, then report evidence. Does not award any release.
Use actual end-of-turn rolling data, never a maximum at a later stage.
"""
from 进度 import *
from 运动测矩 import restored
from 接触扇区 import get
def one(mode,lo=88320,end=193):
    v='P55';name='C_L05_193_monotone_stop+support_view'
    root=D/v/'旋进快窗'/name;meta=O/v/'旋进快窗'/name
    key=f'{mode}_{lo}_{end}';seed='support_view_0_193'
    original=read(meta/(seed+'.json'))
    assert original['equal'] and read(meta/f'support_view_{lo}_193.json')['equal']
    receipt=read(meta/(key+'.json'));assert receipt['start']==original['start']
    old=root/seed/'记录';d=root/key/'记录'
    assert receipt['registration']==sha(d.parent/'登记.json')
    prior=D/v/'同抓/monotone_stop/support_view/C_L05_179_198/记录'
    source=lines(prior/'trace.csv.qualification')[-1]
    raw0=get(v,old/'trace.csv.sensing',14)
    raw1=get(v,d/'trace.csv.sensing',14)
    s=np.vstack([raw0[:lo//32],raw1[raw1[:,1]==193]])
    assert np.all(np.diff(s[:,0])==32.)
    nq=int(source['approach_n'])
    before=float(lines(prior/'trace.csv.preload')[-1]['loaded_Nm'])
    zero=raw0[-24:,3].mean()-before
    peak=restored(s[len(raw0)-nq:],zero)
    if mode=='support_view':assert abs(peak['peak']-float(source['approach_peak_Nm']))<1.e-9
    top=float(source['required_Nm'])
    tail=s[-24:,3].mean()-zero
    g=get(v,d/'trace.csv.guard',78);g=g[g[:,1]==193]
    y=get(v,d/'thread.f64',18)
    j=int(lines(d/'trace.csv.forces')[0]['steps'])
    record=dict(name=mode,controller=read(d.parent/'登记.json')['program']['driver'],observable=peak['peak'],threshold=top,
        first_delta=lo+receipt['signals']['2.f64']['common'],actuation_delta=lo//32+receipt['signals']['trace.csv.guard']['common'],
        last_resisted=tail,stop_force_N=y[j-1,10],max_stop_N=y[:j,10].max(),max_rolling_risk_N=g[:,58:61].max(),
        drive_deg=s[0,10]-s[-1,10],window_peak=receipt['peak'],events=receipt['alerts'],local=True,score=False,
        ground_evidence=sha(meta/(key+'.json')),point=receipt['start'],steps=receipt['steps'],reader=sha(Path(__file__)))
    write(O/v/'制动回读'/(key+'.json'),record)
    print(mode,np.round([peak['peak'],top,tail,y[j-1,10],y[:j,10].max(),record['max_rolling_risk_N']],5),len(receipt['alerts']),receipt['peak'])
if __name__=='__main__':assert __debug__;one(sys.argv[1],*map(int,sys.argv[2:]))
