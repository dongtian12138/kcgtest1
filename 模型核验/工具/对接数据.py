"""Analyze both directions over the SAME measured depth band. No outcome pooling."""
from 运行概览 import readseries
from 对接台 import *
from 双向核验 import dump
def harmonic(s,m):
    # Unweighted samples in physical time. Fit intercept, drift and sin/cos
    # at the old detent spacing plus two harmonics. Only first pair reported.
    a=2*np.pi*s/3.75
    X=np.stack([np.ones(len(s)),(s-s.mean())/max(1.,np.ptp(s))]+
               [f(i*a) for i in (1,2,3) for f in (np.sin,np.cos)],axis=1)
    w=np.linalg.lstsq(X,m,rcond=None)[0]
    return float(np.hypot(*w[2:4]))
def accepted(folder,tag):
    j=folder/(tag+'.json')
    if not j.is_file():return None
    config=json.loads(j.read_bytes())
    if config['code']!=0:return None
    f=folder/(tag+'.f64')
    assert sha(f)==config['raw']
    v=readseries(f)
    assert len(v)==config['count'] and np.isfinite(v.view('d')).all() and v['wrench_err'].max()<1e-7
    n,l=(folder/(tag+'.log')).read_text().count('WARNING'),(folder/(tag+'.log')).read_text()
    if n or 'balance ' not in l:return None
    steps,it,loops,ef,et=[float(i)for i in l.split('balance ')[1].splitlines()[0].split()]
    assert ef<1.001e-6 and et<1.001e-8 and int(steps)==len(v)
    mask,rate,F,phase,K,c,cap,pull=config['settings']
    if mask==9:assert not v['Nclip'].any() and not v['Nbore'].any()
    if mask==15:assert v['Nclip'].max()>0
    assert mask in (9,15)
    valid=v['phase']<=3
    assert np.allclose(np.diff(v['time']),1/config['hz'],rtol=1e-9,atol=1.e-11)
    b=v[v['phase']==3];a=v[v['phase']==1]
    meta=dict(方式=folder.name,试验=tag,有效针对=128 if mask==15 else 0,行程性质=('牙中段往返' if folder.name in ('牙中段','近牙') else '末端试验'),
             频率Hz=config['hz'],转速给定=rate,初相度=phase,正向轴压N=F,反向拉力N=pull,扭簧Nm每rad=K,
             步数=len(v),最大轴力方程残差N=ef,自由转角矩平衡残差Nm=et if folder.name!='等速' else None,主轴反力矩闭合误差Nm=v['wrench_err'].max(),
             实转进度数=a['spin'][-1]-a['spin'][0],实退回度数=b['spin'][0]-b['spin'][-1],到止挡步数=int((v['Nstop']>0).sum()),
             最深mm=v['depth'].max(),最小间隙mm=v['min_gap'].min(),最小游隙位置mm=v['play'].min(),最大游隙位置mm=v['play'].max(),
             已退到7点35前=bool(b['depth'][-1]<7.35),止口瞬时峰N=v['Nstop'].max(),反向最小旋角度=b['spin'].min(),
             接触夹簧峰N=v['Nclip'].max(),接触孔口峰N=v['Nbore'].max(),密封接触峰N=v['Nseal'].max(),屏蔽簧接触峰N=v['Nband'].max(),
             最大转速绝对值=float(np.max(abs(v['speed']))),力矩绝对峰Nm=float(np.max(abs(v['torque']))),
             原始流摘要=config['raw'],检具摘要=config['compiled'],接触代码摘要=config['contact'])
    rows=[];profiles=[]
    for lo,hi in [(10.,11.2),(11.6,12.8)]:
        for ph,side,sign in ((1,'旋紧',1),(3,'旋松',-1)):
            w=v[(v['phase']==ph)&(v['depth']>=lo)&(v['depth']<hi)]
            if len(w)<150 or np.ptp(w['depth'])<(hi-lo)-.04 or np.ptp(w['spin'])<30:continue
            f=w['torque']*sign;u=w['spin'];s=w['target']
            p5,p95=np.percentile(f,[5,95])
            grid=s%3.75
            inds=np.floor(grid*60/3.75).astype(int).clip(0,59)
            means=np.bincount(inds,weights=f,minlength=60)/np.bincount(inds,minlength=60)
            assert np.isfinite(means).all()
            common=dict(方式=folder.name,试验=tag,针对=meta['有效针对'],转速=rate,初相=phase,频率=config['hz'],区间mm=f'{lo:.1f}–{hi:.1f}',方向=side)
            rows.append(dict(**common,步数=len(f),秒=len(f)/config['hz'],角程度=sign*(u[-1]-u[0]),均值Nm=f.mean(),
              中位Nm=np.median(f),P05Nm=p5,P95Nm=p95,稳健波幅Nm=p95-p5,去均值标准差Nm=f.std(),
              驱动端每圈96次基波幅值Nm=harmonic(s,f),环端每圈96次基波幅值Nm=harmonic(u,f),
              模型防松项均值Nm=sign*w['pawl'].mean(),牙面矩均值Nm=sign*w['thread'].mean(),止推矩均值Nm=sign*w['thrust'].mean(),
              夹簧法向合计均值N=w['Nclip'].mean(),夹簧轴向阻力均值N=sign*w['Zclip'].mean(),止口力最大N=w['Nstop'].max(),
              牙面承载占比=(w['Nthread']>0).mean()))
            for j,y in enumerate(means):profiles.append(dict(**common,相位度=(j+.5)*3.75/60,均值Nm=y))
    return meta,rows,profiles
def main():
    allmeta=[];allrows=[];allpatterns=[]
    for stage in ('牙中段','等速','独立平衡','近牙'):
        folder=TEMP/stage
        for j in sorted(folder.glob('*.json')):
            result=accepted(folder,j.stem)
            if not result:continue
            meta,rows,patterns=result;allmeta.append(meta);allrows.extend(rows);allpatterns.extend(patterns)
            print(stage,j.stem,round(meta['最深mm'],4),round(meta['实退回度数'],2),'mated end?',meta['到止挡步数']>0,'n',len(rows))
            for r in rows[:2]:print(r['方向'],*[round(r[k],5)for k in ('均值Nm','稳健波幅Nm','驱动端每圈96次基波幅值Nm','环端每圈96次基波幅值Nm','模型防松项均值Nm')])
    if allrows:
        dump(DATA/'对接窗口.csv',allrows);dump(DATA/'对接试验.csv',allmeta);dump(DATA/'对接分相位.csv',allpatterns)
if __name__=='__main__':main()
