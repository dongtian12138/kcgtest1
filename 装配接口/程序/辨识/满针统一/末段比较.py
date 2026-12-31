"""Turn-level comparisons using the real ring behaviour, including the
following fixed qualification stroke. Separate summaries of unrelated
origins. Never add feeds from different starts. No inferred seating."""
from 载荷 import *
def row(method,origin,control,turns,j):
    section=[q for q in turns if j<=q['index']<=j+2]
    if not section:return
    x=section[0]
    if x['index']!=j:return
    best=max(section,key=lambda a:a['torque100_Nm'])
    result=dict(origin=origin,control=control,method=method,turn=j,
        start=x['depth_mm']-x['advance_mm'],end=section[-1]['depth_mm'],
        feed=sum(r['advance_mm']for r in section),spin=sum(r['relative_deg']for r in section),
        peak=np.max([r['hand_peak_N']for r in section],axis=0).tolist(),
        avg100=np.max([r['hand_100ms_N']for r in section],axis=0).tolist(),
        stop=max(y['max_stop']for y in section),pairs=min(r['min_pins']for r in section),
        moment=best['torque100_Nm'],M=best['per'],normal=best['normal'],sliding=best['friction'],
        grip_indices=[q['index']for q in section])
    return result
def compare(v='P02',t='C_L01'):
    path,g,o=paths(v,t);doc=read(O/v/'定版.json')
    if (o/'接触分解.json').exists():nominal=read(o/'接触分解.json')['records']
    else:nominal=blocks(path,g)
    z=[];source={};a=O/v
    def profile(x):
        return canonical(dict(continuous=x['program'],regulator=x.get('regulator',doc['assembly']['control/load_guard.hpp'])))
    for ev in sorted(list((a/'试段').glob('*/'+t+'_*.json'))+list((a/'同抓').glob('*/*/'+t+'_*.json'))):
        d=read(ev);name=ev.parent.name;tag=ev.relative_to(a).as_posix()
        if 'streams'in d:
            assert not d['score']
            ref=d['plan'];turns=d['turns']
            origin=f'{v}/{ev.stem.rsplit("_",2)[1]}'
        else:
            assert not d['scored']
            ref=d['entry'];turns=d['grips']
            origin=ref['source_mode']+'/'+str(ref['start'])
        source[tag]=sha(ev)
        for q in turns:
            i=q['index']
            if q['mode']==6:z.append(row(name,origin,profile(ref['program']),turns,i))
    for j in sorted(set(b['turn']for b in z)):
        base=row('原控制',v+'/'+str(j),profile(dict(program=doc['assembly']['finish/continuous.cpp'])),nominal,j)
        if base:z.append(base)
    z.sort(key=lambda u:(u['turn'],u['method']!='原控制',u['origin'],u['method']))
    fields=['起点','策略','正旋段','起深_mm','末深_mm','本抓进给_mm','实转_deg','最大瞬时_N','最高100毫秒_N','峰值窗传矩_Nm','几何贡献_Nm','摩擦贡献_Nm','止口峰_N','最少针组','计入阶段']
    with (a/'单抓比较.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(fields)
        for b in z:
            data=[b['start'],b['end'],b['feed'],b['spin'],max(b['peak']),max(b['avg100']),b['moment'],sum(b['normal']),sum(b['sliding']),b['stop']]
            w.writerow([b['origin'],b['method'],b['turn'],*[f'{float(x):.7f}'for x in data],b['pairs'],'+'.join(map(str,b['grip_indices']))])
    write(a/'单抓比较.json',dict(comparison=z,origin=source,scored=False,version=v,experiment=t,control=doc['root'],
      reader=sha(Path(__file__)),method=sha(HERE/'载荷.py'),raw=sha(path/'finish/request.json'),
      note='Each row includes only its own powered turn and its own probe. The in-between dwell is not treated as commanded feed. The force maximum over the entire trial is a separate result.'))
    print('records',len(z),'drawn from',len(source),'short experiments')
if __name__=='__main__':assert __debug__;compare(*sys.argv[1:])
