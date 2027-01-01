"""Offline seam check only. Compare a continuous rollout with each of the
original records separately. No saved state or command enters main.py."""
from 进度 import *
from 接触扇区 import get
from 试段 import points
from 起点与独立整程 import diff,controller_difference
from 临界复算 import sources
from 封存 import reference_rows
from 控制身份 import registered,identity
from 回握对照 import run
from 分支复查 import audit

def short(v,t,prior,j,mode):
    data=run(prior,t,mode,j,j+5)
    assert data['control']==registered(v)and data['held3']and not data['collision_rows']and not data['alarms']
    doc=O/data['continuation']['path']
    assert doc.parent==O/prior/'接续试段'/mode and doc.stem.startswith(f'{t}_{j+1}_')
    record=read(doc)
    x,q,initial=points(prior,t,j,j+5,mode);u=D/doc.relative_to(O).with_suffix('')/'记录'
    assert record['retained'] and not record['scored'] and sha(doc)==data['continuation']['digest']
    assert not controller_difference(spec(v),spec(prior)['assembly'],read(initial)['plan']['program'])
    driver=read(initial)['plan']['program']['program']
    assert driver==spec(v)['assembly']['finish/continuous.cpp']
    assert not any((d/'cable_hand.f64').stat().st_size for d in [q,u])
    votes=[row for row in lines(u/'trace.csv.regrasp')if int(row['release'])]
    assert len(votes)==1 and int(votes[0]['views'])==1
    permit=votes[0];g=int(permit['turn'])
    c,=[r for r in lines(u/'trace.csv.qualification')if int(r['turn'])==g]
    assert float(c['actual_work_J'])>float(c['required_J'])and int(permit['balanced'])and int(permit['work'])
    dep=lines(u/'trace.csv.departure')[-1];assert dep['observed']=='CLEAR'and int(dep['packets'])==720
    lens=next(i for i in map(json.loads,(u/'camera/optics.jsonl').read_text().splitlines())if int(i['read'])==int(permit['open']))
    assert lens['compatible']
    reports=[]
    for origin,ref in [(q,initial),(u,doc)]:
        label='-'.join(origin.parent.relative_to(D/prior).parts)
        d=O/prior/'分段余量'/(label+'.json');info=read(d)
        assert info['eligible_distal_screen'] and info['trace']==sha(ref)
        reports.append(dict(screen=sha(d),bound_mm=info['lower_mm'],measured_mm=info['minimum_sample_mm']))
    finite=O/prior/'松力轨迹'/(label+'_'+str(g+2)+'_步间.json')
    assert read(finite)['bounds']['within_sample_box_clear']
    brief=dict(version=v,source=prior,case=t,signature=registered(v),control=driver,program=spec(v)['root'],
      reader=sha(Path(__file__)),pilot=True,formal=False,start=j,grip=g,release=permit,departure=dep,
      qualification=c,compatible=bool(lens['compatible']),optics_status=lens['evidence']['status'],
      first=sha(initial),continuation=sha(doc),seam=data,margin=reports,interval=sha(finite))
    write(O/v/f'连续末段-{t}.json',brief)
    print('unscored',v,t,'pre-check',data['steps'],data['min_stop3_N'],reports[1]['bound_mm'],data['contact'])
    return x,q,initial,u,doc,brief

def reproduction(v,t,prior,j,mode):
    x,q,initial,u,doc,brief=short(v,t,prior,j,mode)
    p,g,o=paths(v,t);a,m,ref=paths(prior,t)
    config=read(o/'登记.json');base=read(ref/'登记.json')
    assert config['from_tray'] and config['program']==brief['program']
    for k in ('quality','case','motion','scene','task','original','harness','contact','assessment','rig','guard','recipe'):
        assert config[k]==base[k]
    request=read(p/'input.json')
    assert request['scene']==config['scene'] and not any(request[k]for k in ('from_grasp','reuse','parent','branch','entry_only','pickup_only'))
    assert read(o/'整程.json')['record']==sha(p/'result.json')
    first=read(initial);last=read(doc);pre=first['plan']['pre_steps']
    n=int(lines(q/'trace.csv.forces')[0]['steps']);full=read(o/'整程.json')['steps_7680']
    compared={}
    for name,width,hop in sources:
        key='m2_steps.f64'if name=='thread.f64'else name.replace('trace','trajectory')
        f1=m/key if name=='2.f64'else a/'finish'/key
        f2=g/key if name=='2.f64'else p/'finish'/key
        before=pre//hop;cut=(pre+n)//hop
        src=reference_rows(prior,t,f1,width,0,before)
        test=reference_rows(v,t,f2,width,0,full//hop)
        one=get(prior,q/name,width);two=get(prior,u/name,width)
        assert len(test)==full//hop and len(src)==before
        assert hashlib.sha256(one).hexdigest()==first['streams'][name]['sha']
        assert hashlib.sha256(two).hexdigest()==last['streams'][name]['sha']
        d0=diff(src,test);d1=diff(one,test[before:]);d2=diff(two,test[cut:])
        compared[name]=dict(pre=before,first=len(one),last=len(two),common_before=d0,
            common_first=d1,common_last=d2,continuous=(d0==before and d1==len(one) and d2==len(two)==len(test)-cut),
            SHA256=hashlib.sha256(test).hexdigest())
        del src,test,one,two
    outcome=dict(version=v,case=t,reader=sha(Path(__file__)),original=sha(o/'登记.json'),fresh=sha(o/'整程.json'),
         prediction=sha(O/v/f'连续末段-{t}.json'),steps=full,start=pre,after=full-pre,per_channel=compared,
         physics_bytes_equal=all(r['continuous']for r in compared.values()),score=False)
    write(o/'末段同点实跑核对.json',outcome)
    print(v,t,full,pre,full-pre,outcome['physics_bytes_equal'])
if __name__=='__main__':
    assert __debug__
    assert sys.argv[1]in ('short','reproduction')
    globals()[sys.argv[1]](*sys.argv[2:5],int(sys.argv[5]),sys.argv[6])
