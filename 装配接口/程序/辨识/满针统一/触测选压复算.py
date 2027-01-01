"""Independent replay of pressure selection from low-load rim packets.
These calculations do not participate in running, scoring or qualifying
a controller. Cross-check the inferred command against the existing
unmodified 90-ms filter at every available active turn packet.
"""
from 进度 import *
from 控制身份 import identity,registered
from 接触扇区 import get
from 封存 import reference_rows

def inputs():
    # A layout of recorded trajectories for the observer, never a dispatch
    # table for a control law. The first completed stroke may use a lip
    # registered just before this independently saved point.
    yield 'P55','C_L05','试段/confirmed_seal/C_L05_178_213',None
    yield 'P59','C_L17','试段/confirmed_seal/C_L17_178_228',None
    yield 'P60','C_L09','同抓/phase_grid/confirmed_seal/C_L09_208_228','试段/phase_grid/C_L09_178_228'
    yield 'P56','C_L01','同抓/seal_mode/confirmed_seal/C_L01_193_198','试段/seal_mode/C_L01_178_198'

def selection(r):
    n=float(r['reference'])-float(r['observed'])
    previous=n-float(r['delta'])
    eligible=bool(int(r['attempt'])>=2 and not int(r['reject']) and min(n,previous)>=14.605-7.85)
    return previous,n,eligible

def compare(g,row,engaged):
    assert int(row['success'])==1 and np.isfinite(g).all()and (np.diff(g[:,0])==32).all()
    angular=.92*np.pi/180.
    beta=np.arctan2(.355-24.*(1.-np.cos(angular)),24.*np.sin(angular))
    entry=27.6*np.cos(beta+np.arctan(.45))
    prior,current,active=selection(row)
    # In the symmetric hand frame, the three tangent directions sum to 0.
    # The sum of the local moment estimates gives back the current moment.
    T=np.abs(g[:,55:58].sum(axis=1))
    base=g[:,77]
    demand=base[1:]+.090*240*np.diff(base)
    values=np.clip(T/(.003*23.6*np.tan(beta)),entry,19.6) if active else np.full(len(T),19.6)
    ok=(g[1:,70]==0)&(g[1:,73]>0)
    delta=np.abs(demand-values[1:])
    if not engaged:return None
    assert ok.any()and np.all(delta[ok]<1e-6),(row['index'],len(g),delta[ok].max(initial=0.))
    return dict(tick=int(row['step']),latest_mm=current,previous_mm=prior,confirmed=active,
          measured_min_N=float(np.min(demand[ok])),measured_max_N=float(np.max(demand[ok])),
          calibration=entry,max_error_N=float(np.max(delta[ok])),packets=int(ok.sum()))

def observation(v,t,k,earlier):
    target=D/v/k;src=target/'记录'
    sheet=O/v/(k+'.json')
    if not sheet.exists():return []
    reg=read(target/'登记.json')
    assert reg['case']==t and not reg['scored'] and identity(v,reg['program'])==registered('P63')
    assert sha(target/'登记.json')==read(src/'receipt.json')['registration']
    j=reg['start'];p=paths(v,t)[0]
    anchor=p/'finish/trajectory.csv' if not earlier else D/v/earlier/'记录/trace.csv'
    first=Path(str(anchor)+'.at_'+str(j));assert sha(first)==read(src/'receipt.json')['source']
    def rows(d,ext):return lines(Path(str(d)+'.'+ext))
    a=src/'trace.csv'
    high={int(r['measure'])+3 for r in rows(a,'shoulder')}
    candidates={int(r['index'])for r in rows(a,'engagement')if r['near']=='1'}
    if int(j)in candidates:high.add(int(j))
    past=rows(anchor,'datum')+rows(a,'datum')
    marks={int(r['index'])+3:r for r in past}
    w=get(v,src/'trace.csv.guard',78)
    answer=[]
    for i in sorted(high&candidates):
        packets=w[w[:,1]==i]
        if len(packets)<2:continue
        assert (packets[:,2]==6).all()and np.all(packets[:,8]==0)
        r=compare(packets,marks[i],True)
        assert r['tick']<packets[0,0]
        r.update(v=v,t=t,turn=i,source=k,scored=False,traced=sha(sheet),anchor=sha(first))
        answer.append(r)
    return answer
def run():
    entries=[r for case in inputs()for r in observation(*case)]
    for r in entries:print(r['t'],r['turn'],r['confirmed'],round(r['previous_mm'],3),round(r['latest_mm'],3),r['packets'],round(r['measured_min_N'],3),round(r['measured_max_N'],3))
    if entries:write(O/'P63/触测选压.json',dict(reader=sha(Path(__file__)),controller=registered('P63'),records=entries))
if __name__=='__main__':assert __debug__;run()
