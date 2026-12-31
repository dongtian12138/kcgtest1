"""Validate two independent paired probes. Neither branch may decide
to depart. Compare support, recovered torque, contact load and late angle.
These are descriptive tests on previously observed trials."""
import math,sys
import numpy as np
from pathlib import Path
from 比对实参 import report,sha,write,read
from 指令与驱动 import table,raw
from 同握验算 import digest,window
from 降载辨识 import places,choices
streams=[('thread.f64','finish/m2_steps.f64',18,1),('trace.csv.poses','finish/trajectory.csv.poses',31,1),
         ('trace.csv.mesh','finish/trajectory.csv.mesh',4,1),('trace.csv.guard','finish/trajectory.csv.guard',78,32),
         ('trace.csv.sensing','finish/trajectory.csv.sensing',14,32),('2.f64','2.f64',22,1),
         ('bearing.f64','bearing.f64',9,1),('pressure.f64','pressure.f64',12,1)]
def analyze(U,v,t):
    p,m,base,proof=places(U,v,t);reg=read(proof);meter=p.with_name(t+'-meter')
    assert all(sha(p/k)==h for k,h in reg['assets'].items())
    assert reg['source']==sha(Path(__file__).with_name('降载辨识.py'))
    assert reg['model']==sha(m.parent/'build.json') and reg['input']==sha(p/'input.json')
    ledger=table(p/'finish/trajectory.csv.forces')
    def offset(k):return sum(int(a['steps'])for a in ledger if 0<=int(a['index'])<k)
    head=round(float(ledger[0]['t0'])*1920)
    rows=[]
    for at in reg['stations']:
        first,pulse,end=map(offset,[at,at+2,at+3])
        dirs=[base/z/f'记录{at}' for z in choices];reference,pilot=dirs
        checks={};moments=[]
        for a,b,w,d in streams:
            src=p/b if '/' in b else meter/b;skip=head if a=='bearing.f64'else 0
            old=raw(src,w)[skip+first//d:skip+end//d];x,y=[raw(f/a,w)for f in dirs]
            assert len(old)==len(x) and digest(old)==digest(x),(a,len(old),len(x),digest(old),digest(x))
            n=min(len(x),len(y));diff=np.flatnonzero((x[:n].view('<u8')!=y[:n].view('<u8')).any(1));common=int(diff[0])if len(diff)else n
            # No intervention during turn, pause or moving pulse samples.
            count=(pulse+11520)//d-first//d
            assert common>=count,(a,common,count)
            checks[a]=dict(source_start=skip+first//d,source_rows=len(x),source_sha=sha(reference/a),
                          intervention_rows=len(y),intervention_sha=sha(pilot/a),unchanged=common)
        stored=next(r for r in table(p/'finish/trajectory.csv.reserve')if int(r['turn'])==at)
        loc=next(r for r in table(p/'finish/trajectory.csv.lock')if int(r['index'])==at)
        vote=next(r for r in table(p/'finish/trajectory.csv.qualification')if int(r['turn'])==at)
        assert vote['reduce_support']=='1'
        for f in dirs:
            cmd,=table(f/'trace.csv.reserve')
            assert cmd['active']=='1'and cmd['alarm']=='0'and not read(f/'run.json')['warnings']and not table(f/'trace.csv.regrasp')
            assert not table(f/'trace.csv.events')and [int(z['index'])for z in table(f/'trace.csv.forces')]==[at,at+1,at+2]
            if f==reference:assert cmd==stored
            w=raw(f/'2.f64',22);thread=raw(f/'thread.f64',18);assert len(w)==len(thread)
            pulse_start=pulse-first
            d=w[:,[19,13,7]];z=thread[pulse_start:];ang=w[pulse_start:,3]
            assert d.shape[0]>pulse_start+19200 and not (w[:,[21,15,9]]>0).any()
            selected=raw(f/'trace.csv.sensing',14);selected=selected[selected[:,1]==at+2]
            delivery=int(selected[0,0])-pulse
            assert 0<delivery<=32
            # Last complete 24 samples of an unextended probe.
            braked=selected[576:600];assert len(braked)==24
            assert abs(float(braked[:,2].mean())-float(loc['open_N'])-float(cmd['braked_N']))<1e-9
            assert abs(float(braked[:,3].mean())-float(loc['open_Nm'])-float(cmd['braked_Nm']))<1e-9
            detail={k:float(cmd[k])for k in ['drive_N','drive_Nm','force_target_N','braked_N','braked_Nm','net_work_J','arm_roll_deg','weak_root_Nm','lever_mm','spread_mm']}
            detail.update(peak_finger_N=d.max(0).tolist(),peak100_N=window(d),peak100_probe_N=window(d[pulse_start:]),
                probe_stop_N=[float(z[:,10].min()),float(z[:,10].max())],probe_thread_N_min=float(z[:,9].min()),
                spin_deg=math.degrees(float(ang[-1]-ang[0])),peak_range_deg=math.degrees(float(np.ptp(ang))),
                body_delta_mm=float(z[-1,16]-z[0,16]),end_stop_N=float(z[-1,10]),late_usable=cmd['valid']=='1',
                steps=len(w),receipt=sha(f/'receipt.json'))
            moments.append(detail)
        a,b=moments
        assert (a['drive_N'],a['drive_Nm'])==(b['drive_N'],b['drive_Nm'])
        assert a['force_target_N']>b['force_target_N']
        dz=a['braked_N']-b['braked_N'];fs=3.*math.sqrt(2)*float(loc['sigma_N'])
        dt=b['braked_Nm']-a['braked_Nm'];ms=3.*math.sqrt(2)*float(loc['sigma_Nm'])
        rows.append(dict(station=at,first=first,probe=pulse,end=end,full_match=end-first,source_check=checks,
            target_drop_N=a['force_target_N']-b['force_target_N'],measured_drop_N=dz,nominal_force_band_N=fs,
            braked_moment_change_Nm=dt,nominal_moment_band_Nm=ms,recorded=a,reduce=b))
        print(at,'matched',end-first,'pose prefix',checks['trace.csv.poses']['unchanged'],
              'F/M change',dz,dt,'spin',a['spin_deg'],b['spin_deg'],'stop',a['end_stop_N'],b['end_stop_N'])
    write(report/v/'独立起步'/(t+'_降载对照.json'),dict(code=sha(Path(__file__)),registered=sha(proof),
          version=v,tag=t,observations=rows,scored=False,open_or_withdrawal=False,
          interpretation='3 sigma bands use the native estimator floors for two windows, not independent experimental confidence intervals.'))
if __name__=='__main__':
    assert __debug__;analyze(Path(sys.argv[1]).resolve(),*sys.argv[2:4])
