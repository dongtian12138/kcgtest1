"""Locate where the high-band redistribution would be available.
Only untampered registration, measured bridge readings and prior tactile
measurements enter the opportunity screen. The columns describing progress,
contact peaks or protection are post-hoc diagnostics, never policy inputs.
"""
from 进度 import *
from 封存 import sample
def summary(v,t):
    p,g,o=paths(v,t);first=read(o/'登记.json')
    assert first['from_tray']and first['controller']==sha(cmodel(v)/'finish/continuous.cpp')
    full=p/'finish'
    readrows=lambda lab:lines(full/('trajectory.csv.'+lab))
    locks={int(i['index']):i for i in readrows('lock')}
    marks={int(i['index']):i for i in readrows('datum')}
    triggers={int(i['index']):int(i['step'])for i in readrows('events') if int(i['event'])>0}
    sensors=sample(v,t,'主试/finish/trajectory.csv.allocation',24)
    out=[]
    for r in readrows('forces'):
        j=int(r['index'])
        if int(r['act'])!=6 or j-3 not in marks or j not in locks:continue
        measured=marks[j-3];start=float(measured['advance'])
        if float(measured['operating'])<=24.6 or int(float(measured['near']))!=1 or int(float(measured['reject'])):continue
        sel=sensors[sensors[:,1]==j]
        if not len(sel):continue
        assert (np.diff(sel[:,0])==32).all()
        # Only use current/previously delivered messages, including
        # the tare and the actual current 3-sigma band. No centered filter.
        e=sel[:,4:7]-sel[:,10:13]-sel[:,7:10]
        d=.5*(np.roll(e,1,axis=0)+e);d[0]=.5*e[0]
        margin=np.minimum(d.max(1),-d.min(1))/sel[:,19]
        online=(sel[:,20]==0)&(sel[:,21]>0)&(sel[:,22]>0)
        valid=online&(margin>1.)
        flags=np.flatnonzero(valid)
        alarm=triggers.get(j)
        if not np.any(online):continue
        x=dict(v=v,trial=t,grip=j,origin=float(measured['reference']),lip_mm=float(measured['observed']),
          advance_mm=start,increment_mm=float(measured['delta']),squeeze_packets=int(online.sum()),
          disagreement_packets=int(valid.sum()),peak_units=float(margin[online].max()),
          first_trigger_tick=int(sel[flags[0],0]) if len(flags)else None,
          available_before=start>=14.605-7.85,with_end_play=start+2.*.525>=14.605-7.85,
          gate_entry_previous=start-float(measured['delta'])+2.*.525>=14.605-7.85,
          previous_rolling_Nm=float(locks[j]['rolling_Nm']),
          measured_T_100ms_Nm=float(locks[j]['turn_Nm']),
          body_mm=float(r['depth1'])-float(r['depth0']),
          spin_deg=math.degrees(float(r['spin1'])-float(r['spin0'])),
          first_guard_tick=alarm)
        out.append(x)
    return dict(version=v,case=t,origin=sha(o/'登记.json'),profile=first['program'],source=sha(o/'整程.json'),
      physical=sha(p/'manifest.json'),screen=sha(Path(__file__)),posthoc=True,ranking_only=True,rows=out)
if __name__=='__main__':
    assert __debug__
    for tag in sys.argv[1:]:
        v,t=tag.split('/');x=summary(v,t);write(paths(v,t)[-1]/'外环载荷转移.json',x)
        print(tag,[(a['grip'],round(a['advance_mm'],2),a['disagreement_packets'],round(a['peak_units'],2),round(a['previous_rolling_Nm'],2))for a in x['rows']if not a['available_before']and a['with_end_play']])
