"""Cross-check fixed-trajectory wrist tare offsets. Apply each offset to
all three torque criteria. Only then join the withheld mechanical readout.
No modified sensor is supplied to the original simulation."""
from 支点 import *
def scan(v,t):
    k=t+'.json';folder=BASE.parent/v/'地面';a=read(folder/'放行边界'/k)
    trace=read(folder/'整程'/k);openings={int(x['turn']):x for x in trace['regrasp']}
    truth={x['turn']:x for x in read(folder/'测功复算'/k)['windows']['data']}
    assert len(a['observed'])==len(truth)
    rows=[]
    for obs in a['observed']:
        j=obs['turn'];entry=openings[j]
        pred=[]
        for pos,x in enumerate(obs['perturbations']):
            assert x['sigma']==pos-3
            assert x['bias_Nm']==x['sigma']*obs['sigma_Nm']
            if entry['valid']==entry['balanced']=='1' and x['three_torque_terms']:pred.append(x['sigma'])
        assert (0 in pred)==obs['pre_camera']
        q=truth[j]
        assert obs['decision']==q['actual_permit']and obs['pre_camera']==q['proposed_before_camera']
        assert q['opening']==int(entry['open'])
        held=q['stop_N']>0 and q['thread_N']>0 and q['hand_steps']==0
        rows.append(dict(turn=j,sigma_Nm=obs['sigma_Nm'],sensor_precheck=pred,supported=held,permit=q['actual_permit']))
    exposures=[]
    for h in range(-3,4):
        exposure=[r['turn']for r in rows if h in r['sensor_precheck']]
        invalid=[r['turn']for r in rows if h in r['sensor_precheck']and not r['supported']]
        lost=[r['turn']for r in rows if h not in r['sensor_precheck']and r['permit']]
        exposures.append(dict(sigma=h,candidates=exposure,candidates_without_support=invalid,lost_previous=lost))
    return dict(tag=t,probes=rows,tare_scenarios=exposures,dossier=sha(folder/'放行边界'/k),
        eligibility=sha(folder/'整程'/k),support=sha(folder/'测功复算'/k))
def report(v):
    top=BASE.parent/v;plan=top/'统一登记.json'
    tests=[scan(v,r['tag'])for r in read(plan)['cases']]
    doc=dict(registration=sha(plan),method=sha(Path(__file__)),cases=tests,scored=False,
            scope='All complete usable probes on the recorded paths, individual offsets in measured noise units. No new camera, controller, motion, or physical score.')
    return doc
def rows(v):
    doc=report(v);top=BASE.parent/v
    write(top/'去皮偏差.json',doc)
    values=[q for t in doc['cases']for q in t['probes']];count=len(values)
    missing=sum(not q['supported']for q in values)
    sig=set(q['sigma_Nm']for q in values);band=max(sig)*3000.
    text=['','### 对腕部零点误差的敏感性','',
          f"固定正式轨迹，对 {count} 次可复算试探的空载扭矩基准逐次加入 −3 到 +3 倍本次噪声尺度的整数偏差，最大幅值 {band:.1f} mN·m。峰值、正向反应和做功三项同步重算，三指承载条件保留。原开手记录中有 {missing} 次没有同时满足止口、工作牙和手指脱离。",'',
          '| 工况 | 可复算试探 | −3 倍时进入视觉检查的主旋动作 | 原值 | +3 倍时 | 任一偏差下误入检查的未承载动作数 |',
          '|---|---:|---|---|---|---:|']
    for t in doc['cases']:
        z=t['tare_scenarios'];names=lambda i:'、'.join(map(str,z[i]['candidates']))or'—'
        bad={j for r in z for j in r['candidates_without_support']}
        text.append('| '+' | '.join([t['tag'],str(len(t['probes'])),names(0),names(3),names(6),str(len(bad))])+' |')
    text+=['','[七档固定轨迹记录](去皮偏差.json) 只检验力觉筛选。动作可能提前或延后，后续反馈和相机判断也可能变化，因此不能据此计算新闭环成功率。']
    return text
if __name__=='__main__':
    assert __debug__;print(*rows(sys.argv[1]),sep='\n')
