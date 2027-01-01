"""Common diagnostic for seven independent *local* energy interventions.
Compare the pulse, not a whole run; require actual retreat and 3 s contact.
Never replace the separate from-tray result, or merge branches into it."""
from 进度 import *
from 接触扇区 import get
from 临界复算 import sources
from 起点与独立整程 import diff
from 试段 import control
from 测功随载 import budget
from 控制身份 import identity
def row(v,t,drive,earlier=None,mode='work_after_lead'):
    first=drive+(1 if earlier else 0);last=drive+5
    prefix=f'同抓/{earlier}/{mode}' if earlier else f'试段/{mode}'
    rel=f'{prefix}/{t}_{first}_{last}';doc=O/v/(rel+'.json');unit=D/v/rel
    d=unit/'记录';z=read(doc);receipt=read(d/'receipt.json')
    assert receipt['registration']==sha(unit/'登记.json') and not receipt['scored']
    assert not read(d/'run.json')['warnings']
    p=z['entry']if earlier else z['plan']
    assert p==read(unit/'登记.json')and not p['scored'] and p['case']==t
    assert p['program']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    assert control(v,mode)==budget(control(v,earlier)if earlier=='support_effort'else control('P72','exact'))
    path=O/v/'分段余量'/('-'.join(rel.split('/'))+'.json')
    margin=read(path);assert not margin['formal']and margin['trace']==sha(doc)and margin['eligible_distal_screen']
    surface=O/v/'松力轨迹'/('-'.join(rel.split('/'))+f'_{drive+2}_有限面.json')
    bound=surface.with_name(surface.name.replace('_有限面','_步间'));step=read(bound)
    assert read(surface)['pilot']==sha(doc)and step['finite']==sha(surface)and step['bounds']['within_sample_box_clear']
    sample=next(w for w in lines(d/'trace.csv.qualification')if int(w['turn'])==drive)
    approved=[w for w in lines(d/'trace.csv.regrasp') if int(w['release'])]
    assert len(approved)==1 and int(approved[0]['turn'])==drive
    assert int(approved[0]['views'])==int(sample['current'])==1
    assert not (d/'cable_hand.f64').stat().st_size and not z['alerts']
    f=get(v,d/'2.f64',22);h=get(v,d/'thread.f64',18)
    assert len(f)==len(h)==margin['samples'] and not f[:,[21,15,9]].any()
    assert not f[-23040:,[16,10,4]].any() and (h[-23040:,13]==128).all()and(h[-23040:,[9,10,14]]>0).all()
    if earlier:
        assert not z['scored']and z['held3']and z['open']
        base=O/v/('剩余做功-'+t+'.json');src=read(base)
        compare=f'{prefix}/{t}_{first}_{first+2}'
        old=read(O/v/(compare+'.json'));reg=old['entry']
        assert src['new_source']==sha(O/v/(compare+'.json'))
        for key in ['signals','program','locked','reversed_before']:assert p[key]==reg[key]
        shared={}
        for name,width,hop in sources:
            arr=get(v,D/v/compare/'记录'/name,width);end=get(v,d/name,width)
            assert len(arr)>0 and len(end)>len(arr) and diff(arr,end)==len(arr)
            shared[name]=len(arr)
        ref=src['original'];alt=src['alternative']
        assert alt['passed_local']and ref['passed_local']
        peak0,peak1=ref['peak_N'],alt['peak_N'];mean0,mean1=ref['peak100_N'],alt['peak100_N']
        work0=ref['margin_mJ'];work1=alt['margin_mJ']
    else:
        assert not z['score']and z['clear3']
        base=O/v/('测功至离手-'+t+'.json');src=read(base)
        assert src['test']==sha(doc)and src['physical_completion']
        u,w=src['base'][1],src['proposal'][1]
        assert u['index']==w['index']==drive+2
        peak0,peak1=u['finger_N'],w['finger_N'];mean0,mean1=u['mean100_N'],w['mean100_N']
        work0=src['load']['work_mJ']-src['load']['required_mJ']
        work1=src['trial']['work_mJ']-src['trial']['required_mJ'];shared={}
    assert abs(work1-1000*(float(sample['actual_work_J'])-float(sample['required_J'])))<1.e-8 and min(work0,work1)>0.
    env=read(O/v/'记录'/t/'登记.json')
    return dict(v=v,t=t,action=drive+2,condition=env['quality'],scene=env['lab'],supply=env['case'],release=int(approved[0]['open']),
       ref=base.relative_to(O).as_posix(),receipt=sha(base),alt=rel,branch=sha(doc),driver=identity(v,p['program']),
       prefix=shared,geometry=sha(path),bounded=sha(bound),gap_mm=margin['lower_mm'],seat_min_N=float(h[-23040:,10].min()),
       peak0=peak0,peak1=peak1,mean0=mean0,mean1=mean1,spare0=work0,spare1=work1)
def audit():
    records=[row('P69','C_L01',193,'support_effort','work_after_support'),row('P69','C_L05',208),row('P70','C_L09',208),
             row('P69','C_L13',268),row('P69','C_L17',223),row('P70','C_L03',193),row('P70','C_L19',208,'lead_guard')]
    home=O/'P72';alt=[max(z['peak1'])for z in records];old=[max(z['peak0'])for z in records]
    prior=[max(z['mean0'])for z in records];current=[max(z['mean1'])for z in records]
    stats=dict(tests=len(records),peak_envelope_N=[max(old),max(alt)],mean100_envelope_N=[max(prior),max(current)],
       lowest_spare_mJ=min(x['spare1']for x in records),lowest_clearance_mm=min(x['gap_mm']for x in records))
    write(home/'测功七组.json',dict(scored=False,from_tray=False,reader=sha(Path(__file__)),records=records,review=stats))
    text=['# 七组测功与撤手短段','','各组从自己的受载状态开始。表中只比较测功动作内三根手指各自合力的最大值和连续 100 ms 均值的最大值。每组使用同一物理起点比较原控制与按剩余做功调压的控制。每条替代轨迹都执行到撤离和 3 秒保持。五种地面来料、两种轨道来料均参与了开发。','','|环境|来料|动作|瞬时峰 N|100 ms 均值峰 N|做功余量 mJ|局部净空下界 mm|3 秒最低止口力 N|','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        dual=lambda a,b:f'{max(r[a]):.2f} → {max(r[b]):.2f}'
        text.append(f"|{r['scene']}|[{r['supply']}](../{r['ref']})|{r['action']}|{dual('peak0','peak1')}|{dual('mean0','mean1')}|{r['spare0']:.2f} → {r['spare1']:.2f}|{r['gap_mm']:.4f}|{r['seat_min_N']:.2f}|")
    text+=['','每条替代轨迹的末 23,040 步均未接触手指，128 对同时接合且止口、螺纹和密封持续承载。所有短段均经过原分辨率下的局部指节净空筛查和卸力时的步间位移复核。表中下界按原 0.32 mm 位移预算扣减。它对分组起点敏感，不能证明整程通过或满足实际加工公差。','',
       '两条从停转状态开始的试验回放了先前的测功短段，逐步核对六路记录。其余试验从前一次正旋开始，已核对进入测功前的力学和控制记录。试验目录保留起点所属版本。第一行使用 P70 控制历史，其他行使用含轴向随动的测功程序。该表不计入同版整程。','',
       '低于原峰值的同时，做功裕量也在缩小。地面 1693 和 1864 不足 1 mJ，需要注意测量条件变化。某些来料在旋进阶段已有更高的峰，不能把测功阶段的下降量直接套到整次抓取。','',
       '[核对记录及逐指结果](测功七组.json) · [握压计算](剩余做功对照.md) · [检查程序](../../../程序/辨识/满针统一/测功七组.py)']
    (home/'测功七组.md').write_text('\n'.join(text)+'\n');print(stats)
if __name__=='__main__':assert __debug__;audit()
