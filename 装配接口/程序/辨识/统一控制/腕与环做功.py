"""Independent utility for closed trajectories only. Align the 240 Hz
delivered wrist packet interval with all physics steps on the same clock.
Do not infer frictional heating by subtracting the two work estimates.
The independent variable is the moving ring angle relative to the body.
"""
from pathlib import Path
from contextlib import contextmanager
import re,sys,math,tempfile,shutil,numpy as np
from 比对实参 import report,root,read,sha,write
from 指令与驱动 import table,raw

@contextmanager
def streams(U,v,p,src):
    # Use the path with the original digest or read a temporary verified
    # decode from the private archive. Never modify archived inputs.
    index=U/v/'冷存'/p.name/'索引.json'
    items={'监测/2.f64':(p.with_name(p.name+'-meter')/'2.f64',22),
        '主试/finish/trajectory.csv.sensing':(p/'finish/trajectory.csv.sensing',14)}
    with tempfile.TemporaryDirectory(dir=U) as temp:
        arrays=[]
        for name,(f,width)in items.items():
            if not f.exists():
                sys.path.insert(0,str(root.parent/'管理'))
                from 统一结果封存 import unpack
                item=read(index)[name];assert item['sha']==src[name]
                assert shutil.disk_usage(U).free-item['size']>301*(1<<30)
                f=Path(temp)/f.name
                with f.open('xb')as dst:unpack(item,dst)
            assert sha(f)==src[name] and f.stat().st_size%(width*8)==0
            arrays.append(raw(f,width))
        try:yield arrays
        finally:
            for a in arrays:a._mmap.close()

def summarize(U,v,tag):
    p=U/v/'新策略/联试整程/整程'/tag;mm=p.with_name(tag+'-meter')
    manifest=read(p/'manifest.json');doc=report/v/'地面/整程'/(tag+'.json')
    rec=read(doc);traj=rec['receipt']['trial_manifest']
    assert traj==sha(p/'manifest.json') and rec['name']==tag
    def rows(k):
        n='finish/trajectory.csv.'+k;assert sha(p/n)==manifest[n]
        return table(p/n)
    src_carry=p/'start/carry.npz'
    assert sha(src_carry)==manifest['start/carry.npz']
    fields=p.parents[1]/'A/模型/control/fields.hpp'
    assert sha(fields)==read(p/'input.json')['source']['control/fields.hpp']
    keys=re.findall(r'^(?:SETTING|SOURCE)\((\w+),',fields.read_text(),re.M)
    with np.load(src_carry)as saved:line=str(saved['line']).split(',')
    signals=dict(zip(keys,line[43:],strict=True))
    code_Nm=.001*float(line[40])
    assert float(line[40])==float(signals['source_moment'])==.5 and float(signals['input_hz'])==100
    ledger={int(z['index']):z for z in rows('forces') if int(z['index'])>=0}
    offsets={};n=0
    for k,b in ledger.items():offsets[k]=n;n+=int(b['steps'])
    Q={int(r['turn']):r for r in rows('qualification')}
    B={int(r['turn']):r for r in rows('preload')}
    L={int(r['index']):r for r in rows('lock')}
    D={int(r['turn']):r for r in rows('regrasp')}
    tip=read(mm/'summary.json')['stages']['finish']
    src={'监测/2.f64':tip['file_sha256'],'主试/finish/trajectory.csv.sensing':manifest['finish/trajectory.csv.sensing']}
    probes=rows('reserve');result=[];omitted=[]
    assert probes==rec['reserve']
    with streams(U,v,p,src)as(w,g):
        assert len(w)==n==rec['receipt']['late'] and np.max(abs(w[:,1]-1/7680.))<1.e-14
        assert np.array_equal(g[:,0],32*np.arange(1,len(g)+1)) and len(g)==n//32
        for u in probes:
            if u['active']!='1':continue
            t=int(u['turn']);i=t+2
            if u['valid']!='1' or t not in Q:
                omitted.append(dict(probe=i,valid=u['valid'],alarm=u['alarm'],opening_recorded=t in Q));continue
            q=Q[t];b=B[t];d=D[t];c=L[t];op=ledger[t+5]
            assert i==int(u['index'])and t+5==int(d['open'])and ledger[i]['act']=='5'
            packets=600+24*int(q['settle_blocks']);start=offsets[i]//32
            s=g[start:start+packets];assert len(s)==packets and np.all(s[:,1]==i)
            lo,hi=int(s[0,0])-1,int(s[-1,0])-1
            assert lo>=offsets[i] and hi<offsets[i]+int(ledger[i]['steps'])
            assert hi-lo==(packets-1)*32
            zeroF=float(c['open_N']);zeroM=float(c['open_Nm'])
            effort=s[:,3]-zeroM;dz=s[:,2]-zeroF
            def check(a,y,key):
                assert abs(a-float(y[key]))<1.e-8,(tag,i,key,a,y[key])
            check(float(effort[180:360].mean()),u,'drive_Nm');check(dz[180:360].mean(),u,'drive_N')
            check(float(effort[-24:].mean()),u,'braked_Nm');check(dz[-24:].mean(),u,'braked_N')
            enc=float(s[0,5]-s[-24:,5].mean());check(enc,u,'arm_roll_deg')
            power=np.deg2rad(-np.diff(s[:,5]))*(effort[1:]+effort[:-1])/2.
            wrist=float(power.sum());check(wrist,u,'net_work_J')
            marker=.55+3.*float(c['sigma_Nm']);need=marker*math.radians(max(0.,enc)+.20)
            # Perturb only the measured torque after tare on a fixed
            # history. A constant offset through the tare would cancel.
            # No force flags or trajectory are updated here.
            def test(delta):
                shifted=effort+delta
                W=float((np.deg2rad(-np.diff(s[:,5]))*(shifted[1:]+shifted[:-1])/2.).sum())
                assert abs(W-wrist-delta*math.radians(s[0,5]-s[-1,5]))<1.e-12
                high=(q['early']=='1' and float(u['drive_Nm'])+delta>marker and
                      W>need and float(b['loaded_Nm'])+delta>marker)
                return dict(post_tare_Nm=delta,W_J=W,work_test=high,margin_J=W-need)
            sensitivity=[test(delta) for delta in (-code_Nm,0.,code_Nm)]
            ok=sensitivity[1]['work_test']
            assert ok==bool(int(q['above_work']))==bool(int(d['work']))
            # digit_meter stores the contact moment that generated this step
            # together with its post-integration hinge angle. The first
            # matched post-step sample is the common origin of both integrals.
            batch=w[lo:hi+1]
            angle=batch[:,3];diff=np.diff(angle)
            torque=batch[:,[20,14,8]].sum(axis=1)*.001
            swing=torque[1:]*diff
            avg=.5*(torque[1:]+torque[:-1])*diff
            assert np.isfinite(swing).all() and (batch[:,[9,15,21]]==0.).all()
            # Reconstruct the requested support on ordinary active probes.
            # The stored target is the end value, not proof that it changed.
            planned=float(b['loaded_N'])+zeroF;final=float(u['force_target_N'])
            lever=-1000.*effort[-24:].mean()/dz[-24:].mean()
            check(lever,u,'lever_mm')
            result.append(dict(turn=t,probe=i,open=t+5,packets=packets,first_step=lo+1,last_step=hi+1,
                seconds=(hi-lo)/7680.,wrist_encoder_span_deg=enc,wrist_E_J=wrist,work_min_J=need,
                work_pass=ok,one_count_sensitivity=sensitivity,threshold_Nm=marker,brake_early=q['early']=='1',drive_Nm=float(u['drive_Nm']),
                high_Nm=float(b['loaded_Nm']),hold_Nm=float(u['braked_Nm']),brake_N=float(u['braked_N']),
                lever_mm=float(lever),initial_command_before_clipping_N=planned,final_target_N=final,
                requested_less=q['reduce_support']=='1',change_vs_unclipped_N=final-planned,
                balanced_Nm=float(q['balanced_capacity']),eligible=q['eligible']=='1',first_vote=d['original']=='1',
                second_test=d['repeat']=='1',views=int(d['views']),permitted=d['release']=='1',
                ring_body_net_deg=math.degrees(float(angle[-1]-angle[0])),ring_body_range_deg=math.degrees(float(np.ptp(angle))),
                ring_E_J=float(swing.sum()),ring_E_trapezoidal_J=float(avg.sum()),
                sum_abs_ring_E_J=float(abs(swing).sum()),peak_ring_moment_Nm=float(abs(torque).max()),
                before_N=float(ledger[t]['min_stop']),during_range_N=[float(ledger[i]['min_stop']),float(ledger[i]['max_stop'])],
                open_range_N=[float(op['min_stop']),float(op['max_stop'])],open_thread_min_N=float(op['min_thread']),
                open_hand_steps=int(op['hand_contact_steps']),open_depth_mm=float(op['depth1'])))
    x=dict(tag=tag,version=v,code=sha(Path(__file__)),source=sha(doc),manifest=traj,streams=src,
        definition='Wrist work is recomputed from the received filtered moment and encoder differences. Ring work integrates three contact moments against the relative hinge displacement over the same interval. These are not measurements of a single energy channel.',
        scope='diagnostic only, no control or score changes',probes=result,skipped_active=omitted,
        sensitivity_scope='One residual torque code after zeroing, wrist-work component only, not a prediction of the closed loop or of an assembled connector.',
        tare_source=sha(src_carry),moment_step_Nm=code_Nm,work_flips=[b['probe']for b in result if
            any(r['work_test']!=b['work_pass']for r in b['one_count_sensitivity'])])
    write(report/v/'地面/复探做功'/(tag+'.json'),x)
    for r in result:
        print(tag,r['probe'],*[round(r[k],7)for k in ('wrist_E_J','ring_E_J','sum_abs_ring_E_J','ring_body_range_deg')],r['work_pass'],r['open_range_N'][0])
    if not result:print(tag,'no valid active probes')
if __name__=='__main__':
    assert __debug__
    for tag in sys.argv[3:]:summarize(Path(sys.argv[1]).resolve(),sys.argv[2],tag)
