"""Verify published diagnostics with only the Python standard library.
No nominal case, force observation or qualification is overwritten."""
from pathlib import Path
import hashlib,math,json
here=Path(__file__).resolve().parent;v=here.parents[2]/'验证/换抓/联试验证/地面';folder=v/'峰段核查'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    summary=read(folder/'汇总.json');plan=read(folder/'范围.json')
    a=read(v/'整程/A_L09.json');q=read(v/'瞬时失载/A_L09.json')
    assert summary['source']==plan['source']==sha(here/'全峰段.py') and not(plan['scored'] or summary['scored'])
    assert plan['capture']==sha(here/'复证峰窗.py') and plan['runner']==sha(here/'单抓多窗.py')
    assert plan['trial']==sha(v/'整程/A_L09.json') and plan['manifest']==a['receipt']['trial_manifest']
    assert plan['complete_steps']==a['steps'] and plan['monitor']==q['digest']['2.f64']
    assert summary['plan']==sha(folder/'范围.json')
    width=plan['pad'];end=0;data=[];groups={}
    for w in plan['windows']:
        assert end<=w['begin']<w['stop']and w['above30_first']==w['begin']+width and w['above30_last']==w['stop']-width-1
        end=w['stop'];k=w['entry']
        f=folder/('区间%d.json'%w['begin']);assert summary['intervals'][f.name]==sha(f)
        m=read(f);assert all(m[key]==y for key,y in w.items())and m['return_branch']in range(129)
        root=folder/('动作%d.json'%k);s=read(root)
        assert s['plan']==summary['plan']and m['records']==sha(root)
        assert s['step']==w['origin'] and s['common']==s['stop'] and end-w['origin']<=s['common']
        assert s['request_support']==(k==238) and s['verification']==(k==253)
        assert [y['factor']for y in m['levels']]==plan['levels']==[1,4,16,64]
        for t in m['levels']:
            assert t['rate']==t['factor']*plan['original_rate']
            assert t['samples']==(w['stop']-w['begin'])*t['factor']
            assert math.isclose(t['over30_s'],t['over30_steps']/t['rate'])
            assert 0<=t['over30_steps']<=t['samples']
            assert (max(t['peak'])>30)==bool(t['over30_steps'])
            assert all(a+1.e-7>=max(b,c) for a,b,c in zip(t['peak'],t['peak1'],t['peak10'],strict=True))
        assert m['levels'][0]['over30_steps']==w['count']
        groups[w['action']]=groups.get(w['action'],0)+w['count']
        data.append(m)
    assert groups=={238:5,253:100,255:583}and sum(groups.values())==plan['selected']==688
    assert len(data)==len(summary['intervals'])==14
    for i,z in enumerate(summary['levels']):
        L=[q['levels'][i]for q in data];assert z['factor']==plan['levels'][i]
        assert sum(x['samples']for x in L)==z['steps'] and sum(x['zero_steps']for x in L)==z['zero_steps']
        assert math.isclose(z['over30_s'],sum(x['over30_steps']for x in L)/L[0]['rate'])
        assert z['windows_over30']==sum(bool(x['over30_steps'])for x in L)
        for k in ['peak','peak1','peak10']:
            assert z[k]==[max(q[k][b]for q in L)for b in range(3)]
            assert z[k+'_stage']==[data[max(range(len(L)),key=lambda q:L[q][k][b])]['action']for b in range(3)]
    assert math.isclose(summary['levels'][0]['over30_s'],a['forces']['任一超30秒'])
    assert all(abs(k-t)<1.e-5 for k,t in zip(a['forces']['峰N'],summary['levels'][0]['peak'],strict=True))
    print('原始超限样本',plan['selected'],'合并窗口',len(data),'全部细化倍率',plan['levels'])
def boundaries():
    d=read(folder/'起点诊断.json')
    assert not d['scored'] and d['post_hoc']and d['original_preserved']
    assert d['summary']==sha(folder/'汇总.json')and d['source']==sha(here/'步长边界.py')
    for r in d['levels']:
        items=r['items'];assert len(items)==14
        assert sum(x['first_step']for x in items)==r['peaks_at_boundary']
        assert math.isclose(r['no_first_ms'],sum(x['no_first_ms']for x in items))
        for k,t in [('after_one','after_one'),('in_cluster','burst')]:
            assert r[k]==[max(x[t][a]for x in items)for a in range(3)]
    a=read(folder/'敏感峰.json');assert a['script']==sha(here/'极值复核.py') and a['post_hoc']and not a['scored']
    assert a['selection']==sha(folder/'汇总.json')and a['original']==sha(folder/a['episode'])
    assert [x['factor']for x in a['levels']]==[1,4,16,64,128,256]
    for x in a['levels']:
        assert x['ring_only']and x['samples']==x['factor']*(a['stop']-a['begin'])
        if x['factor']>=16:assert x['peak_at_us'][2]<1e6/7680.
    ref=read(folder/a['episode'])
    for i in (0,1):
        n=folder/('提前切换%d.json'%i)
        assert n.is_file()
        y=read(n);assert y['test']==sha(here/'切换起点.py') and y['base']==sha(folder/'敏感峰.json')and not y['scored']
        assert y['target']==a['original']and y['common_target_instructions']==ref['actions']
        assert math.isclose(y['earlier_s'],(a['begin']-y['start'])/7680.)
        assert math.isclose(y['end_clock']-y['start_clock'],(a['stop']-a['begin'])/7680.,abs_tol=1.e-8)
        nominal,fine=y['records']
        assert nominal['aligned']==ref['levels'][0]['force']
        assert nominal['factor']==1 and fine['factor']==64 and nominal['samples']*64==fine['samples']
        assert all(q+1e-8>=b for q,b in zip(fine['peak'],fine['actual_cluster'],strict=True))
if __name__=='__main__':
    assert __debug__
    check()
    boundaries()
