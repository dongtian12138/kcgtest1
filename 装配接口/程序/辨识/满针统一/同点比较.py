"""Compare single powered strokes only. 'same' requires the same
pregrasp snapshot, not a similar depth, trial name or action number."""
from 末段比较 import *
def run(v,t):
    p,g,o=paths(v,t);a=O/v
    m=spec(v)['assembly'];guard=m['control/load_guard.hpp']
    def signature(src):return canonical([src['program'],src.get('regulator',guard)])
    stock=signature(dict(program=m['finish/continuous.cpp']))
    base=read(o/'接触分解.json')['records']
    rows=[];used={}
    def add(station,parent,method,controller,j,z,label):
        x=row(method,parent,controller,[q for q in z if q['index']==j],j)
        if x:
            assert x['grip_indices']==[j]
            rows.append(dict(x,station=sha(station),trace=label))
    for e in sorted(list((a/'试段').glob('*/'+t+'_*.json'))+list((a/'同抓').glob('*/*/'+t+'_*.json'))+list((a/'后继').glob('*/'+t+'_*.json'))):
        q=read(e);tag=e.relative_to(a);name=e.parent.name;used[tag.as_posix()]=sha(e)
        if 'plan'in q:
            assert not q['score']
            info=q['plan'];prof=signature(info['program']);s=q['turns'];orig=info['start'];src=v
        elif 'entry'in q:
            assert not q['scored']
            info=q['entry'];prof=signature(info['program']);s=q['grips'];orig=info['start'];src=info['source_mode']
        else:
            assert q['tag']=='unscored'
            info=read((D/v/tag.with_suffix(''))/'登记.json')
            assert all(r['trusted']>0 for r in q['streams'].values())
            prof=signature(info['profile']);s=q['segments'];orig=-1;src=name
        trace=D/v/tag.with_suffix('')/'记录'
        for x in s:
            if x['mode']!=6:continue
            j=x['index']
            if j==orig:
                path=trace.parent/t/'finish'/('trajectory.csv.at_'+str(j))
                if src==v:path=p/'finish'/path.name
                assert sha(path)==(info['inputs']if src==v else info['signals'])['finish/'+path.name]
                parent=src
            else:
                path=trace/('trace.csv.at_'+str(j))
                parent=name
            add(path,parent,name,prof,j,s,tag.as_posix())
    for j in sorted(set(b['turn']for b in rows)):
        path=p/'finish'/('trajectory.csv.at_'+str(j))
        if path.exists():add(path,v,'原控制',stock,j,base,'记录/'+t)
    rows.sort(key=lambda x:(x['turn'],x['station'],x['method']!=x['origin']and x['method']!='原控制',x['method']))
    groups={}
    for r in rows:
        first=groups.setdefault(r['station'],r)
        assert abs(r['start']-first['start'])<1.e-7
    file=a/(t+'-正旋同点.csv')
    with file.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['同起点摘要','来源','指令','正旋动作','起深_mm','进给_mm','环实转_deg','窗传矩_Nm','法向_Nm','摩擦_Nm','止口峰_N','单指瞬时最高_N','最高100ms_N','最少针组'])
        for b in rows:
            data=[b['start'],b['feed'],b['spin'],b['moment'],sum(b['normal']),sum(b['sliding']),b['stop'],max(b['peak']),max(b['avg100'])]
            w.writerow([b['station'][:12],b['origin'],b['method'],b['turn'],*[f'{x:.7f}'for x in data],b['pairs']])
    write(file.with_suffix('.json'),dict(rows=rows,inputs=used,groups=len(groups),code=sha(Path(__file__)),csv=sha(file),formal=False))
    print(len(groups),'initial states',len(rows),'strokes')
if __name__=='__main__':assert __debug__;run(*sys.argv[1:])
