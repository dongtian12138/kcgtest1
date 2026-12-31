"""Independent checks on reserve and torque margins. The off-line stop
and thread channels are joined *after* the measurement-only calculations.
A fixed-trajectory bias test cannot stand in for a new closed-loop run."""
from 支点 import *
from 指令与驱动 import raw
from 回读测功 import observe
import math,numpy as np

def crest(values):
    if len(values)<12:return 0.,None,None
    x=np.cumsum(np.r_[0.,values]);s=(x[12:]-x[:-12])/12.
    k=int(s.argmax())
    return float(s[k]),k,k+12

def diagnostic(p,name,paper,model):
    base=lambda k:p/(name+'.'+k)
    probed=observe(p,paper,name)
    reservation=table(base('reserve'))
    eligibility={int(x['turn']):x for x in table(base('qualification'))}
    lock={int(x['index']):x for x in table(base('lock'))}
    openings={int(x['turn']):x for x in table(base('preload'))}
    events=table(base('events'))
    allg=raw(base('guard'),78);alloc=raw(base('allocation'),24);allx=raw(base('sensing'),14)
    assert np.array_equal(allg[:,:2],alloc[:,:2])and np.array_equal(allx[:,:2],alloc[:,:2])
    assert np.array_equal(allg[:,16:19],alloc[:,7:10])
    # Conversions in GripReserve::balanced and tripod::mu/radius. Verify
    # the adapter is being applied to the intended simulated hand.
    assert 'mu=.45,radius=23.6,'in (model/'control/wrench.hpp').read_text()
    assert 'tripod::min3(mean)-band)/.120' in (model/'finish/continuous.cpp').read_text()
    assert 'move_s=2.25,duration=move_s+.25' in (model/'finish/transmission.hpp').read_text()
    output=[]
    def group(arr,j):return arr[arr[:,1]==j]
    for row in probed['data']:
        j=row['turn'];q=eligibility[j];b=openings[j];j0=row['opening']
        # Independent pre-probe readout at the same 240 Hz. Never use
        # modelled contact, estimated capacity, or the result as a signal.
        # GripReserve is one ring buffer. The final scheduled pause is
        # 60 ms rather than 250 ms. Its first rows may still be from the
        # immediately preceding active grip. Preserve their exact order.
        seg=(allg[:,1]==j)&(allg[:,2]==6.)
        still=(allg[:,1]==j+1)&(allg[:,2]==0.)
        before=allg[seg|still][-24:];at_open=group(alloc,j0)
        assert len(before)==24 and before[-1,1]==j+1 and np.all(np.diff(before[:,0])==32.)
        assert np.all(np.diff(before[:,1])>=0.)
        assert not before[:,70].any()
        assert len(at_open)>0 and abs(float(b['bridge_band_Nm'])-at_open[-1,19])<1.e-8
        band=float(at_open[-1,19]);three=before[:,16:19].mean(0)
        Nm=3*.45*.0236/.12
        weak=Nm*max(float(three.min())-band,0.)
        total=Nm*max(float(three.mean())-band,0.)
        assert abs(weak-float(q['balanced_capacity']))<1.e-8 and abs(total-float(q['total_capacity']))<1.e-8
        force=lock[j];zero=float(force['open_Nm']);sig=float(force['sigma_Nm'])
        approach=group(allx,j);phase=group(allg,j)
        use=phase[:,3]>row['preload_until_s']
        n=int(q['approach_n']);k=int(q['challenge_n'])
        assert k==600 and np.count_nonzero(use)==n,(j,n,np.count_nonzero(use))
        ahead=approach[use];pulse=group(allx,j+2)[:k];wait=group(allx,j+2)[:k+24*int(q['settle_blocks'])]
        result=[]
        for digest,a in zip(row['measured_peaks'],(ahead,pulse),strict=True):
            val,i,h=crest(a[:,3]-zero)
            assert abs(val-digest)<1.e-8
            result.append(dict(start=i,end_exclusive=h,peak_Nm=val,
                  first_step=int(a[i,0])if i is not None else None,last_step=int(a[h-1,0])if h is not None else None))
        top=int(result[1]['peak_Nm']>=result[0]['peak_Nm'])
        selected=result[top]
        when='approach'if not top else ('probe_motion'if selected['end_exclusive']<=540 else
                    'probe_settle' if selected['start']>=540 else 'probe_boundary')
        # A common tare shift subtracts the same torque from all load
        # estimates and changes the line integral by shift * signed travel.
        angle=math.radians(float(wait[0,5]-wait[-1,5]))
        delta=row['margin']
        tolerance=min(delta['preload'],delta['moving'],delta['work']/angle if angle>0 else math.inf)
        variants=[]
        for s in (-3,-2,-1,0,1,2,3):
            bias=s*sig
            ok=bool(min(delta['preload']-bias,delta['moving']-bias,delta['work']-bias*angle)>0)
            variants.append(dict(sigma=s,bias_Nm=bias,three_torque_terms=ok))
        assert all((int(q['eligible'])==int(weak>=.55),bool(int(q['above_work']))==(min(delta['work'],delta['moving'])>0),
                    bool(int(q['beyond_detent']))==(delta['preload']>0)))
        output.append(dict(turn=j,opening=j0,verified_samples=[n,k],pre_probe_from_turn=int(np.sum(before[:,1]==j)),
            pre_probe_from_pause=int(np.sum(before[:,1]==j+1)),mean_bridge_F123_Nm=three[::-1].tolist(),
            sigma_Nm=sig,band_Nm=band,weak_capacity_Nm=weak,mean_capacity_Nm=total,
            earliest_window=when,peaks=result,torque_terms=delta,constant_tare_headroom_Nm=tolerance,
            perturbations=variants,views=row['actual_views'],decision=row['actual_permit'],
            pre_camera=row['proposed_before_camera'],observed_open_min_stop_N=row['stop_N'],
            observed_open_min_thread_N=row['thread_N']))
    # No partial or alarmed proof may result in departure.
    for r in table(base('regrasp')):
        if int(r['release']):
            verified,=[a for a in output if a['turn']==int(r['turn'])]
            assert verified['views']==1 and verified['decision']and verified['pre_camera']
    alarm=[]
    for r in events:
        if int(r['event'])<=0:continue
        k=int(r['step']);after=allg[allg[:,0]>=k]
        assert len(after) and after[0,71]>0
        reset=after[after[:,71]<0]
        end=int(reset[0,0])if len(reset) else None
        fresh=after[(after[:,0]>k)&(after[:,2]==6.)&(after[:,1]>int(r['index']))]
        alarm.append(dict(trigger=k,stage=int(r['index']),reset=end,quiet_before_reset=int(after[after[:,0]<end][-1,72])if end else None,
                    resumed_at_turn=int(fresh[0,1])if len(fresh)else None,
                    resumed_with_alarm=bool(len(fresh)and fresh[0,70]>0.)))
    return dict(source=sha(paper),code=sha(Path(__file__)),sensor_hashes={k:sha(base(k))for k in
            ('allocation','guard','sensing','lock','qualification','preload','regrasp','reserve','events')},
            observed=output,alarms=alarm,probe_attempts=len([a for a in reservation if int(a['active'])]),evaluated=len(output),
            note='Only complete unalarmed measurable probes. Tare offsets affect three torque tests at fixed recorded motion. No new mechanical observations and no score changed.')
def main(u,v,t):
    area=u/v/'新策略/联试整程';d=BASE.parent/v/'地面'
    rec=d/'整程'/(t+'.json')
    p=area/'整程'/t
    assert read(rec)['receipt']['trial_manifest']==sha(p/'manifest.json')
    check=read(p/'manifest.json')
    with tempfile.TemporaryDirectory()as path:
        stage=Path(path)
        for key in ('allocation','guard','sensing','lock','qualification','preload','regrasp','reserve','events','forces'):
            target=stage/('trajectory.csv.'+key);source=p/'finish'/target.name
            if source.is_file():target.symlink_to(source)
            else:
                sys.path.insert(0,str(W/'管理'))
                from 统一结果封存 import unpack
                record=read(u/v/'冷存'/t/'索引.json')['主试/finish/'+target.name]
                with target.open('xb')as io0:unpack(record,io0)
            assert sha(target)==check['finish/'+target.name]
        out=diagnostic(stage,'trajectory.csv',rec,area/'A/模型')
    assert all(check['finish/trajectory.csv.'+k]==h for k,h in out['sensor_hashes'].items())
    out['manifest']=sha(p/'manifest.json')
    write(d/'放行边界'/rec.name,out)
    print(t,out['evaluated'],[round(x['constant_tare_headroom_Nm']*1000,2)for x in out['observed']if x['decision']])
def pilots(u,v):
    p=u/'统一闭环/实验'/v
    for k in sorted((OUT/'短段核对'/v).glob('A_L*.json')):
        c=diagnostic(p/k.stem/'记录','trace.csv',k,p/'模型')
        print(k.stem,c['evaluated'],[(x['turn'],x['earliest_window'],round(1000*x['constant_tare_headroom_Nm'],3),x['decision'])for x in c['observed']])
        write(OUT/'短段余量'/v/k.name,c)
if __name__=='__main__':
    assert __debug__
    u=Path(sys.argv[1]).resolve()
    if len(sys.argv)==3:pilots(u,sys.argv[2])
    else:main(u,*sys.argv[2:4])
