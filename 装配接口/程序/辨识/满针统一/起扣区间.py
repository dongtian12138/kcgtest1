"""Compare cost at a common physical depth. Never used in any grade or policy."""
from 进度 import *
from 封存 import reference_rows
def entry(v,t,j_last,level):
    p,g,o=paths(v,t);req=read(o/'登记.json')
    f=p/'finish'
    ft=[a for a in lines(f/'trajectory.csv.forces')if 0<=int(a['index'])<=j_last]
    assert int(ft[-1]['index'])==j_last
    count=sum(int(a['steps'])for a in ft)
    h=reference_rows(v,t,f/'m2_steps.f64',18,0,count)
    u=np.flatnonzero(h[:,16]>=level)
    assert len(h)==count and len(u)
    pos=int(u[0]);t0=float(ft[0]['t0'])
    a=reference_rows(v,t,g/'2.f64',22,0,pos+1)
    assert len(a)==pos+1
    tips=a[:,[19,13,7]];total=np.cumsum(np.vstack([np.zeros((1,3)),tips]),axis=0)
    av=(total[768:]-total[:-768])/768.
    moves=[x for x in ft if int(x['act'])==6]
    turns=[x for x in lines(f/'trajectory.csv.policy')if x['record']=='turn'and int(x['index'])<=j_last]
    assert len(turns)==len(moves)
    crossing=next(k for k in ft if float(k['t1'])>=t0+(pos+1)/7680-1.e-6)
    assert int(crossing['index'])==j_last
    previous=[x for x in turns if int(x['index'])<j_last]
    return dict(version=v,condition=t,record=sha(o/'登记.json'),program=req['program'],
      input=canonical([req[k]for k in ('case','task','scene','motion','harness','assessment','contact')]),
      first_step=pos+1,elapsed_s=t0+(pos+1)/7680,act=j_last,turns_started=len(turns),
      previous_zero=sum(abs(float(x['command_deg']))<1.e-9 for x in previous),
      previous_reverse=sum(float(x['command_deg'])<0 for x in previous),
      impulse_peak_N=tips.max(0).tolist(),mean_peak_100ms_N=av.max(0).tolist(),
      before_mm=float(h[pos-1,16]),at_mm=float(h[pos,16]),seated_at_crossing=bool(h[pos,10]>0),
      hands=hashlib.sha256(a).hexdigest(),link=hashlib.sha256(h[:pos+1]).hexdigest(),
      moves=canonical(ft))
if __name__=='__main__':
    assert __debug__
    t='C_L19';ref=O/'P69/记录'/t/'起扣逐步核对.json'
    assert read(ref)['continuous_measured_match']
    rec=[entry(v,t,j,10.)for v,j in [('P67',223),('P69',43)]]
    assert rec[0]['input']==rec[1]['input']
    out=dict(start_of_force_ledger='handoff',time_origin='tray',cut_mm=10.,scored=False,
      entries=rec,difference_s=rec[0]['elapsed_s']-rec[1]['elapsed_s'],proof=sha(ref),script=sha(Path(__file__)))
    write(ref.with_name('同深时刻.json'),out)
    for r in rec:print(r['version'],r['elapsed_s'],r['turns_started'],r['previous_zero'],r['previous_reverse'],r['impulse_peak_N'],r['mean_peak_100ms_N'])
    print('elapsed diff',out['difference_s'])
