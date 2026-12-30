"""How much of a simulated torque-vs-angle trace survives a lower sample rate?
No physical data. Only postprocessing. The controller cannot read sleeve angle.
"""
from pathlib import Path
import numpy as np,csv,sys,json,hashlib
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root.parent/'J599-R2/模型/实测'))
from 角度阶次 import estimate
def analyze(folder):
    checks=[];traces=[]
    for file in sorted(folder.glob('*切向弹性_*.csv')):
        key=file.name.split('_')[0];side=file.stem.split('_')[-1]
        data=np.loadtxt(file,skiprows=1,delimiter=',')
        t0=.04+1.8*np.pi/34/1.55;t1=.04+9.8*np.pi/34/1.55
        w=data[(data[:,0]>=t0)&(data[:,0]<t1)]
        assert max(abs(np.diff(w[:,0])-1./1920))<1.e-8
        target=90 if key=='TE'else 68
        # actual sleeve-relative rotation, not commanded handle progress
        x=np.degrees(w[:,-1]);y=w[:,5]
        analysis=estimate(x,y)
        peak=analysis['leading_orders'][0]
        traces.append(dict(model=key,direction=side,assumed_order=target,trace_sha=hashlib.sha256(file.read_bytes()).hexdigest(),sample_rate_Hz=1920,result=analysis))
        for hz in (100,240,480,960,1920):
            # 16 evenly spaced sampling offsets. Pair the two channels, even
            # though an actual robot wrist alone supplies neither of them.
            limits=[];maxg=[];n_pass=0;ranked=0;unreadable=0
            for q in range(16):
                t=np.arange(t0+q/(hz*16.),t1,1./hz)
                idx=np.rint((t-w[0,0])*1920.).astype(int)
                idx=np.unique(idx[(idx>=0)&(idx<len(w))])
                d=np.diff(np.unique(x[idx])).max()
                ceiling=int(min(200,90./d))
                limits.append(ceiling);maxg.append(d)
                if ceiling<target:continue
                n_pass+=1
                try:
                    fit=estimate(x[idx],y[idx])
                    ranked+=int(fit['leading_orders'][0]['repeats_per_rev']==target)
                except (ValueError,IndexError):unreadable+=1
            checks.append(dict(model=key,side=side,assumed_order=target,nominal_Hz=hz,offsets=16,
                sufficient_density=n_pass,largest_explanation_at_assumed_order=ranked,
                unresolved_after_density_test=unreadable,ceiling_min=min(limits),ceiling_max=max(limits),
                largest_gap_min_deg=min(maxg),largest_gap_max_deg=max(maxg)))
        print(key,side,'max',peak['repeats_per_rev'],'adequate / 16',[q['sufficient_density']for q in checks[-5:]],
              'top at input order',[q['largest_explanation_at_assumed_order']for q in checks[-5:]])
    assert len(traces)==8
    (folder/'重复阶次.json').write_text(json.dumps(traces,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    with (folder/'抽样相位.csv').open('w',encoding='utf-8-sig')as f:
        u=csv.DictWriter(f,fieldnames=list(checks[0]),lineterminator='\n');u.writeheader();u.writerows(checks)
if __name__=='__main__':analyze(root/'验证/静摩擦/三维旋转')
