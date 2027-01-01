"""Offline replay of pressure-selection inputs, in the same packet order.
Measure the previous credited motion as the change of the engagement
odometer on consecutive forward grips. Keep the independent bound from
the recorded feed forecast. Do not interpret a residual as slip or use
a pressure mode as evidence of successful assembly.
"""
from 进度 import *
from 接触扇区 import get
from 封存 import sample
from 控制身份 import registered
def demand(packets,j):
    # Invert the 90 ms causal filter only on consecutive valid, loaded
    # forward packets. Ignore safety intervention, entry and any proof.
    x=packets[(packets[:,1]==j)&(packets[:,2]==6)]
    if len(x)<2:return {}
    active=(x[:,70]==0)&(x[:,73]>0)&(x[:,9]==0)&(x[:,6]==0)
    valid=active[1:]&active[:-1]&(np.diff(x[:,0])==32)
    u=(x[1:,77]+.09*240*np.diff(x[:,77]))[valid]
    if not len(u):return {}
    return dict(active_packets=len(u),min_N=float(u.min()),max_N=float(u.max()),
              below_fixed_packets=int((u<19.6-1.e-6).sum()))
def replay(v,t,seq=None):
    p,g,o=paths(v,t)
    if seq is None:
        proof=o/'整程.json';f=p/'finish/trajectory.csv'
        obs=sample(v,t,'主试/finish/trajectory.csv.sensing',14)
        assert read(proof)['record']==sha(p/'result.json')
    else:
        proof=O/v/(seq+'.json');f=D/v/seq/'记录/trace.csv'
        reg=read(f.parents[1]/'登记.json');assert not reg['scored'] and reg['case']==t
        obs=get(v,Path(str(f)+'.sensing'),14)
    row=lambda k:lines(Path(str(f)+'.'+k))
    credited={int(x['index']):x for x in row('engagement')}
    ledge={int(x['measure'])+3:x for x in row('shoulder')}
    proposed=v=='P65' and seq is None
    if seq:proposed=reg.get('candidate') in ('sector_load','ready_load')
    if proposed:
        packets=(get(v,Path(str(f)+'.guard'),78) if seq else sample(v,t,'主试/finish/trajectory.csv.guard',78))
        assert np.array_equal(obs[:,:2],packets[:,:2])
    old=[a for a in row('policy') if a['record']=='turn']
    marks={int(a['index']):a for a in row('datum')}
    q=float(read(p/'start/start.json')['case']['quant'])
    rows=[]
    for left,right in zip(old,old[1:]):
        j=int(right['index']);i=int(left['index'])
        if j-3 not in marks:continue
        r=marks[j-3]
        if r['success']!='1' or int(r['attempt'])<2 or int(r['reject']):continue
        settled=float(r['reference'])-float(r['observed'])
        prior=settled-float(r['delta'])
        if min(settled,prior)<14.605-7.85-.5:continue
        if float(left['command_deg'])<0 or float(right['command_deg'])<0:continue
        # The stored sample count excludes any separate test pulse.
        n=int(left['turn_samples']);arm=obs[obs[:,1]==i][:n,5]
        if len(arm)<n or n<24:continue
        assert abs(arm[0]-arm[-1]-float(left['wrist_deg']))<1.e-7
        seen=max(0.,float(arm[0]-arm.min()))
        # The credit cannot exceed this grip's forward estimate.
        # Flow::begin preserves accepted. The next observed engagement
        # starts at the previous credit + its newly accepted increment.
        if i not in credited or j not in credited:continue
        running=lambda index:float(credited[index]['qualified_mm'])
        earned=(running(j)-running(i))*360./7.62
        assert -1.e-8<=earned<=max(0.,float(left['est_turn_deg']))+1.e-7
        observed=seen-max(0.,earned)
        enabled=int(credited[j]['near'])==1 and j in ledge and int(r['near'])==1
        if j in ledge:
            assert abs(float(ledge[j]['advance'])-float(r['advance']))<1.e-8
            assert abs(float(ledge[j]['increment'])-float(r['delta']))<1.e-8
        lo=seen-max(0.,float(left['est_turn_deg']));hi=seen
        angular=360./(3.*8.)+.20
        axial=14.605-7.85+q
        gate=min(settled,prior)>=axial and observed>=angular
        pressure='普通' if enabled else '非末段承载'
        if enabled and gate:pressure='按槽面调压'
        if enabled and abs(observed-angular)<=1.e-8:pressure='量化边界待查'
        achieved=demand(packets,j)if enabled and proposed else {}
        if achieved and pressure!='量化边界待查':
            h=math.radians(1.84*.5)
            beta=math.atan2(.355-24.*(1-math.cos(h)),24.*math.sin(h))
            entry=27.6*math.cos(beta+math.atan(.45))
            assert achieved['min_N']>=(entry if gate else 19.6)-1.e-6,(v,t,j,pressure,achieved)
            assert achieved['max_N']<=19.6+1.e-6,(v,t,j,pressure,achieved)
        rows.append(dict(filtered_command_check=achieved,source=seq or '整程',v=v,t=t,prior=i,j=j,seen_deg=seen,lower_deg=lo,upper_deg=hi,
            load_mode=enabled,projected_gate=bool(gate),accounted_deg=earned,unconfirmed_deg=observed,
            sector_cut_deg=angular,previous_mm=prior,new_mm=settled,threshold_mm=axial,decision=pressure,
            reference=sha(proof),actual_policy=proposed))
    return rows
def audit():
    cells=[('P62','C_L01',None),('P62','C_L03',None),('P62','C_L13',None),
        ('P55','C_L05','同抓/seal_mode/phase_grid/C_L05_179_213'),
        ('P60','C_L09','试段/phase_grid/C_L09_178_228'),
        ('P59','C_L17','同抓/seal_mode/full_sector/C_L17_179_213'),
        ('P59','C_L17','同抓/confirmed_seal/sector_load/C_L17_208_228')]
    for d in sorted((O/'P65/记录').glob('*/整程.json')):cells.append(('P65',d.parent.name,None))
    rows=[]
    for v,t,seq in cells:
        if seq and not (O/v/(seq+'.json')).exists():continue
        rows.extend(replay(v,t,seq))
    print([(x['v'],x['t'],x['j'],round(x['unconfirmed_deg'],1),x['decision'])for x in rows])
    result=O/'P65/角程复算'
    write(result.with_suffix('.json'),dict(control=registered('P65'),analysis=sha(Path(__file__)),rows=rows))
    with result.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('版本 工况 前抓 本抓 记录类型 编码角程_deg 已确认角程_deg 未确认角程_deg 下界_deg 上界_deg 前触测_mm 当前触测_mm 计划压力 生效包 反推径向参考最小_N 反推径向参考最大_N 低于原参考的包数 文件'.split())
        for x in rows:
            w.writerow([x['v'],x['t'],x['prior'],x['j'],('整程回读' if x['source']=='整程' else '短段回读') if x['actual_policy'] else '历史数据筛查',
              *(round(x[k],6)for k in ('seen_deg','accounted_deg','unconfirmed_deg','lower_deg','upper_deg','previous_mm','new_mm')),x['decision'],
              *(x['filtered_command_check'].get(k,'') for k in ['active_packets','min_N','max_N','below_fixed_packets']),x['reference']])
if __name__=='__main__':assert __debug__;audit()
