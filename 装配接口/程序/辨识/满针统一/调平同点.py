"""Independent evaluation of force, plate clearance and transfer under
the contact-plane correction. Each trajectory stays distinct."""
from 进度 import *
from 接触扇区 import get
from 控制身份 import identity,registered
from 起点与独立整程 import diff
from 临界复算 import sources
from 分支复查 import audit
from 抵肩不复压 import orient
from 压力版本 import check as numerical
from 受力全窗 import worst
def phase():
    old,new='P67','P68';v='P60';t='C_L09'
    x,y=spec(old),spec(new);assert numerical(x)==numerical(y)=='balance_after_limit'
    driver='finish/continuous.cpp'
    assert set(k for k in x['assembly']if y['assembly'][k]!=x['assembly'][k])<={driver,'finish/overlap.o'}
    assert x['pressure_solver']==y['pressure_solver'] and x['settings']==y['settings']
    assert orient((cmodel(old)/driver).read_text())==(cmodel(new)/driver).read_text()
    f=O/new/'相对P67.diff'
    f.write_text(''.join(difflib.unified_diff((cmodel(old)/driver).read_text().splitlines(True),
        (cmodel(new)/driver).read_text().splitlines(True),fromfile='P67/'+driver,tofile='P68/'+driver,n=3)))
    body='同抓/phase_grid+sector_load/{}/C_L09_209_{}'
    p=body.format('rebound_lift',213);q=body.format('pivot_rim',211)
    r=O/v/(p+'.json');s=O/v/(q+'.json');a=read(r);b=read(s)
    assert a['entry']['signals']==b['entry']['signals']
    u,w=[D/v/k/'记录' for k in (p,q)]
    upto=lines(w/'trace.csv.forces')[0];before=int(upto['steps'])
    assert upto==lines(u/'trace.csv.forces')[0]
    exact={}
    for file,width,stride in sources:
        i=diff(get(v,u/file,width),get(v,w/file,width))
        assert i>=before//stride-1
        exact[file]=dict(equal=i,hop=stride)
    source=paths('P65',t)[0]/'finish/trajectory.csv.datum'
    # The last high-grip touch is also in the independent tray record.
    tap=next(k for k in lines(source) if int(k['index'])==205)
    compare=read(O/v/'同抓/phase_grid/sector_load/C_L09_208_213.json')['entry']['signals']['finish/trajectory.csv.at_208']
    assert compare==sha(source.parent/'trajectory.csv.at_208')
    phase=next(k for k in read(O/'视觉落指/触测符号.json')['rows']if k['t']==t and k['index']==205)
    assert phase['recorder']==sha(source) and phase['min_moment_Nm']<=.005
    g=get(v,D/'P60/同抓/phase_grid/rim_exchange/C_L09_194_213/记录/trace.csv.guard',78)
    pos=np.searchsorted(g[:,0],phase['step'])
    frame=g[pos-59:pos+1];assert np.all(frame[:,1]==205)and frame[-1,0]==phase['step']
    assert abs(frame[:,16:19].min(1).mean()-float(tap['minB_Nm']))<1.e-8
    calibration=np.array([19.82,19.26,18.85,18.51,18.23,17.98,17.77,17.58,17.44,17.30,17.17])
    gain=np.array([.000858086,.000860927,.000858085]);stiff=np.array([1840.58246,1062.66549,1840.53945])
    flex=137.5*np.maximum(0.,frame[:,16:19])/(162.8*1000.*gain*stiff)
    height=np.interp(1000.*(frame[:,10:13]+[0.,.0982,0.]-flex-.659),np.arange(11),calibration)
    assert abs((frame[:,27]+height.mean(1)).mean()-float(tap['observed']))<1.e-7
    assert abs(np.ptp(height,axis=1).mean()-float(tap['spread_mm']))<1.e-8
    slope=height.mean(0)-height.mean()
    tangent=np.array([[.5,.5,-1.],[math.sqrt(.75),-math.sqrt(.75),0.]])
    rotation=-2./(3.*23.6)*tangent@slope;deg=np.degrees(np.linalg.norm(rotation))
    data=[]
    for tag,trace,reg,doc,chain in [(p,r,a,u,old),(q,s,b,w,new)]:
        assert not reg['scored'] and reg['entry']==read(doc.parent/'登记.json')
        assert sha(doc/'receipt.json')==reg['receipt']and sha(doc.parent/'登记.json')==read(doc/'receipt.json')['registration']
        assert identity(v,reg['entry']['program'])==registered(chain)
        record=lines(doc/'trace.csv.forces');n0=int(record[0]['steps']);n=int(record[1]['steps'])
        assert n0==before and record[1]['index']=='210'
        pulse=lines(doc/'trace.csv.reserve')[0];tr=lines(doc/'trace.csv.transfer_state')[0]
        evidence=next(k for k in lines(u/'trace.csv.qualification')if k['turn']=='208')
        threshold=(float(pulse['arm_roll_deg'])+.20)*np.pi/180*float(evidence['reference_Nm'])
        active=float(pulse['net_work_J'])
        assert pulse['active']=='1' and tr['new_ready']=='1'and pulse['valid']=='1'and active>threshold
        y=get(v,doc/'2.f64',22);f1=y[n0:n0+n][:,[19,13,7]];z=audit(v,doc,y,reg)
        assert not z['veto']and not z['alerts_count']
        geometry=O/v/'分段余量'/('-'.join(tag.split('/'))+'.json')
        geo=read(geometry);assert geo['trace']==sha(trace)
        # Compare the same motion only, not the retraction of the longer arm.
        snap=O/v/'松力轨迹'/('-'.join(tag.split('/'))+'_210_有限面.json')
        skin=read(snap);assert skin['pilot']==sha(trace)
        data.append(dict(role=chain,command=registered(chain),archived=tag,source=sha(trace),samples=n,
          active_mJ=1000*active,required_mJ=1000*threshold,motion_deg=float(pulse['arm_roll_deg']),
          peak_N=f1.max(0).tolist(),max100_N=[worst(x,100)[0] for x in f1.T],
          support=tr,fixture_count=z['fixture_steps'],hand_cable=z['wire_rows'],warning_count=z['alerts_count'],
          gap_mm=min(skin['signed_mm']),bounded_mm=geo['lower_mm'],surface=sha(snap),cad=sha(geometry)))
    print('tilt',deg,'initial rows',before)
    for r in data:print(r['role'],np.round(r['peak_N'],3),round(r['active_mJ'],3),round(r['required_mJ'],3),r['gap_mm'],r['bounded_mm'])
    write(O/'P68/调平同点.json',dict(v=v,datum=tap,time=phase['step'],trial=t,step=210,diagnostic=True,
        numerical_model='unmodified S5-C reference pilot',new_numerics_in_pilot=False,first_same=exact,
        sensor_audit=sha(O/'视觉落指/触测符号.json'),evidence=phase,height_difference_F123_mm=slope[::-1].tolist(),
        local_deg=np.degrees(rotation).tolist(),peak_deg=min(1.,deg),results=data,source=sha(Path(__file__)),diff=sha(f)))
if __name__=='__main__':assert __debug__;phase()
