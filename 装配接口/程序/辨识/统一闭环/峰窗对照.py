"""Compare local refined windows within each of the two versions.
The peak time can differ. Keep the two trajectories and windows distinct."""
from 支点 import *
def old(t):
    d=BASE/'地面';p=t+'.json';original=d/'整程'/p
    f,=[x/p for x in (d/'峰窗回读',d/'中止段峰窗')if (x/p).exists()]
    z=read(f);assert z['source']==sha(original)
    if 'results'in z:
        assert not z['scored']and z['end']-z['first']==93
        levels=[i['factor']for i in z['results']]
        instant=[max(i['peak_N'])for i in z['results']]
    else:
        assert z['scores_unchanged']
        w,=z['windows'].values()
        assert w['type']=='peak' and w['case']==t
        levels=z['factors'];instant=w['instants']
    assert levels==[1,2,4,8,16,32,64]and len(instant)==7
    assert abs(instant[0]-max(read(original)['forces']['峰N']))<2.e-5
    return dict(path=f.relative_to(BASE.parent).as_posix(),evidence=sha(f),levels=levels,instant=instant)
def current(v,t):
    path=BASE.parent/v/'地面/步长细化'/t
    short=read(path/'0.json');long=read(path/'100.json')
    baseline=old(t)
    assert short['levels']==baseline['levels']and long['levels']==baseline['levels'][:-1]
    for x in (short,long):assert x['grade_preserved']and not x['full_score']and x['case']==t
    instant=[max(r['window_N']['0'])for r in short['sequence']]
    slow=[max(r['window_N']['100'])for r in long['sequence']]
    return dict(tag=t,baseline=baseline,instant=instant,rolling=slow,steps_short=short['levels'],steps_long=long['levels'],
        short=sha(path/'0.json'),long=sha(path/'100.json'),crosscheck=sha(Path(__file__)))
def lines(v):
    x=[current(v,c['tag'])for c in read(BASE.parent/v/'统一登记.json')['cases']]
    summary=['','### 旧版和当前版本的局部步长敏感性','',
        '每版分别定位自己的峰值时刻。表内为原记录和相应时段细分时间步后得到的最大单指力。细分前先恢复原运动，窗内沿用原电机目标。短窗只回答原尖峰对步长是否敏感，全程其他位置仍可能有更大的峰。','',
        '| 工况 | V10 原值 N | V10 局部 ×64 N | 当前原值 N | 当前局部 ×64 N | 当前 100 ms 原值 N | 当前 100 ms 局部 ×32 N |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a in x:
        oldpk=a['baseline']['instant'];new=a['instant'];smooth=a['rolling']
        values=(oldpk[0],oldpk[-1],new[0],new[-1],smooth[0],smooth[-1])
        summary.append('| '+a['tag']+' | '+' | '.join(f'{u:.3f}'for u in values)+' |')
    slow=max(x,key=lambda r:abs(r['rolling'][-1]-r['rolling'][0]))
    extreme=max(x,key=lambda r:abs(r['instant'][-1]-r['instant'][0]))
    summary+=['',f"瞬时峰对步长的最大变化量为 {abs(extreme['instant'][-1]-extreme['instant'][0]):.2f} N，出现在 {extreme['tag']}。100 ms 峰对应的最大变化量为 {abs(slow['rolling'][-1]-slow['rolling'][0]):.2f} N，出现在 {slow['tag']}。两个窗口独立选取，不能把其中一项的变化套到另一项上。名义值只用于同一积分设置下的仿真比较。"]
    return summary
if __name__=='__main__':
    assert __debug__
    for k in read(BASE/'统一登记.json')['cases']:
        p=old(k['tag'])['instant'];print(k['tag'],p[0],p[-1])
