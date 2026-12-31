"""Offline, non-actuating review of all published ground evidence.
Uses only the Python standard library. Does not run a simulator, write
to a test, issue controller commands or change the accepted grade.
"""
import collections,hashlib,json,math,subprocess as sp,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
P=BASE/'程序/辨识/复握';V=BASE/'验证/换抓'
def data(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check_baseline():
    d=data(V/'原控制收尾.json')
    assert d['closed_idle_dispatcher']and not d['active']
    assert len(d['results'])==27 and len(d['pending'])==41 and not set(d['results'])&set(d['pending'])
    for name,r in d['results'].items():
        x=BASE/'验证/L定版/整程'/(name+'.json')
        assert sha(x)==r['record']and data(x)['grade']==r['grade']
        assert sha(BASE/'验证/L定版/显示回读'/x.name)==r['replay']
    print('原控制',dict(collections.Counter(t['grade']for t in d['results'].values())),len(d['pending']),'例未启动')
def check_discrimination():
    for f in sorted((V/'复探前').glob('*.json')):
        d=data(f);assert not d['scored'] and d['program']==sha(P/'复探前读数.py')
        assert all(s['same']and s['matched']==s['old_rows']==s['new_rows'] for s in d['trajectory']['common'].values())
        for q in d['pairs']:
            k=q['turn']
            if k not in d['proposed']:continue
            row=d['proposed'][k]
            assert abs(float(q['stationary'])-row['rest'])<1.e-9 and abs(float(q['moving'])-row['moving'])<1.e-8
            assert row['eligible']==(row['rest']>=.55)
            for prefix,key in [('moving','moving'),('rest','rest')]:
                expected=3*.45*.0236*max(0.,min(row[prefix+'_bridge_Nm'])-row['band_Nm'])/.120
                assert abs(row[key]-expected)<1.e-9
                assert row[prefix+'_last_step']-row[prefix+'_first_step']==23*32
        q=d['pairs'][-1]
        assert q['opposite']==q['prior_work']==q['ok']==q['work']=='1'
        assert d['issued']==(q['permission']=='1')
        if d['issued']:
            assert d['departed']and d['hold']['observation']and d['gates'][-1]['views']=='1'
        else:assert not d['departed']and d['gates'][-1]['views']=='0'
        print('短段',f.stem,d['trajectory']['original'],'步对照，撤手',d['issued'])
def check_all():
    check_baseline()
    for f in [P.parent/'并行/核对记录.py',P/'核对终检.py',P/'核对整程.py',P/'复核力峰与换向.py',P/'换向边界.py',P/'开手光学.py',P/'前后读数回查.py',P/'起松复核.py',P/'新增证据.py',P/'加验记录.py',P/'复证票据.py',P/'复证审查.py',P/'随环审查.py',P/'传矩复审.py',P/'峰段审查.py']:
        sp.run([sys.executable,'-B',str(f)],check=True,cwd=BASE,stdout=sp.DEVNULL)
    sp.run([sys.executable,'-B',str(P/'机械结果.py'),'--check'],check=True,cwd=BASE)
    check_discrimination()
    for folder,policy in [('','复握'),('提前验证','提前换抓'),('静置验证','探测前复核'),('投影验证','试提投影'),('定心验证','合指前定位'),('联试验证','余隙复证')]:
        for f in sorted((V/folder/'地面/整程').glob('*.json')):
            u=data(f)
            print(policy,u['case'],u['grade'],'独立机械观察',u['mechanical_observation'],
                  '单指最高 %.3f N'%max(u['forces']['峰N']),'超 30 N 累计 %.4f s'%u['forces']['任一超30秒'])
    print('摘要与原判核对完成。高频轨迹和三维回放需本地资料。')
if __name__=='__main__':
    if not __debug__:raise SystemExit('请不要关闭断言')
    check_all()
