"""Offline replay of pressure-selection inputs, in the same packet order.
Report a range if positive previous feed is *not* directly identifiable
from the compact ledger. A wrist residual is never credited as slip or
travel of the collar, and never used to score a result.
"""
from 进度 import *
from 接触扇区 import get
from 封存 import sample
from 控制身份 import registered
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
        # Flow::finish can credit no more than the forward estimate.
        # If even this interval straddles the selection threshold, keep
        # the record explicitly unresolved. Never flip a motion decision.
        lo=seen-max(0.,float(left['est_turn_deg']));hi=seen
        angular=360./(3.*8.)+.20
        axial=14.605-7.85+q
        pressure='普通'
        if min(settled,prior)>=axial:
            if lo>=angular:pressure='按槽面调压'
            elif hi>=angular:pressure='仅凭汇总无法区分'
        rows.append(dict(source=seq or '整程',v=v,t=t,prior=i,j=j,seen_deg=seen,lower_deg=lo,upper_deg=hi,
            sector_cut_deg=angular,previous_mm=prior,new_mm=settled,threshold_mm=axial,decision=pressure,
            reference=sha(proof),actual_policy=(v=='P65' and seq is None)))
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
    print([(x['v'],x['t'],x['j'],round(x['lower_deg'],1),x['decision'])for x in rows])
    result=O/'P65/角程复算'
    write(result.with_suffix('.json'),dict(control=registered('P65'),analysis=sha(Path(__file__)),rows=rows))
    with result.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('版本 工况 前抓 本抓 记录类型 编码角程_deg 未确认下界_deg 未确认上界_deg 前触测_mm 当前触测_mm 投影决策 文件'.split())
        for x in rows:
            w.writerow([x['v'],x['t'],x['prior'],x['j'],'实际控制回读' if x['actual_policy'] else '历史数据筛查',
              *(round(x[k],6)for k in ('seen_deg','lower_deg','upper_deg','previous_mm','new_mm')),x['decision'],x['reference']])
if __name__=='__main__':assert __debug__;audit()
