"""Audit the isolated connector ring through drive, unload and reversal.
This is a component test. No finger measurement or robot success is inferred."""
from pathlib import Path
import csv,json,math,sys,os,argparse
import numpy as np
from 整程 import base,read,sha

def one(folder,evidence,src,expected,corrected):
    file=evidence/'装配台架'/src.name
    meta=read(file);v=meta['model'];rate=meta['hz'];name=f'{v}_{rate}'
    n=meta['steps'];f=folder/(src.stem+'.npy')
    assert meta['isolated']and meta['source_nq']==30
    assert meta['source_sha']==read(evidence/'环境比对.json')['models'][v]['model_sha']
    assert all(meta[k]==expected[k]for k in ['input_sha256','mesh_sha','hz','model','law_sha'])
    a=np.load(f,mmap_mode='r',allow_pickle=False)
    assert a.shape==(n,40)and np.isfinite(a).all()
    h=__import__('hashlib').sha256()
    for i in range(0,n,2048):h.update(a[i:i+2048].tobytes())
    assert h.hexdigest()==meta['record_sha']
    assert np.max(abs(a[:,0]-np.arange(1,n+1)/rate))<2.e-7
    gap=.5-abs(.5-a[:,2])
    normal=a[:,12];calc=80000*np.maximum(-gap,0.);err=np.abs(normal-calc)
    loaded=(gap>1.e-7)&(normal>1.e-5)
    path=folder/(name+'-bearing.f64')
    stream=None
    if corrected:
        raw=np.memmap(path,'<f8','r').reshape(-1,9)
        assert len(raw)==n and np.isfinite(raw).all()
        assert max(abs(raw[:,0]-a[:,0]))<1.e-8
        assert max(abs(raw[:,1]-1./rate))<1.e-12
        assert max(abs(raw[:,2]-normal))<1.e-7
        assert max(abs(raw[:,3]-calc))<1.e-7
        assert np.all(raw[:,4]+1.e-7>=err)
        assert np.array_equal(loaded,raw[:,6]>1.e-5)
        stream=dict(sha=sha(path),peak_abs_error_N=raw[:,4].max(),peak_extra_N=raw[:,6].max(),
          max_friction_over_N=raw[:,7].max(),first_touching_unopposed_N=raw[:,8].max())
        assert raw[:,8].max()==0.
    def part(select):
        if not np.any(select):return None
        index=np.flatnonzero(select)[err[select].argmax()]
        return dict(steps=int(np.sum(select)),max_error_N=err[index],time_s=a[index,0],
            worst_gap_um=1000*gap[index],reaction_N=normal[index],reference_N=calc[index],
            mean_error_N=err[select].mean(),peak_N=normal[select].max(),
            gap_steps=int((select&loaded).sum()),max_air_N=normal[select&loaded].max(initial=0.),
            contactless_gap_um=1000*gap[select&loaded].max(initial=0.))
    t=a[:,0];back=meta['reverse_start_s'];seat=meta.get('first_shoulder_s',back)or back
    return dict(sample_sha=meta['record_sha'],source=sha(file),model_sha=meta['source_sha'],direct=stream,
       all=part(t>0),tighten=part(t<seat),shoulder_to_reverse=part((t>=seat)&(t<back)),release=part(t>=back),
       mid_tighten=meta.get('tighten',{}).get('in_travel'),mid_loosen=meta.get('loosen',{}).get('n'),passed_fixture=meta['cycle_ok'])
def inspect(old,new,records,strict):
    dest=records/'L定版/检具止推';dest.mkdir(exist_ok=True,parents=True)
    rows=[];models={}
    for f in sorted((records/'L定版/装配台架').glob('*_free_*.json')):
        data=read(f);k=data['model'];rate=data['hz']
        expected=read(records/'平衡/装配台架'/f.name)
        new_case=one(new,records/'L定版',f,expected,True)
        ref=(records/'L整程/装配台架'/f.name)
        old_case=one(old,records/'L整程',f,expected,False) if ref.exists() else None
        if strict:assert old_case is not None
        obj=dict(variant=k,hz=rate,original=old_case,corrected=new_case,source=sha(Path(__file__)),
          input=expected['input_sha256'],mesh=expected['mesh_sha'],scope='Independent connector fixture, no arm or cable')
        (dest/f.name).write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
        for j,q in [('原止推',old_case),('修正',new_case)]:
            if not q:continue
            c=q['all'];rows.append([k,rate,j,c['steps'],c['max_error_N'],c['gap_steps'],c['max_air_N'],
                 q['mid_tighten'],q['mid_loosen'],q['passed_fixture']])
        print(k,rate,'old',None if not old_case else round(old_case['all']['max_error_N'],4),
          'new',new_case['all']['max_error_N'],new_case['all']['gap_steps'],new_case['mid_tighten'],new_case['mid_loosen'])
        models.setdefault(k,set()).add(rate)
    if strict:assert models=={v:{7680,15360,30720}for v in ['A','B','C','TE']}
    if rows:
        with (dest/'核对.csv').open('w',newline='',encoding='utf-8-sig')as fp:
            w=csv.writer(fp,lineterminator='\n')
            w.writerow(['配置','频率Hz','接触版本','总步数','法向和最大误差N','开隙带压步','开隙压力峰N','旋紧途中近停','旋松途中近停','完成整圈检具'])
            w.writerows(rows)
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires checks')
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('old',type=Path);a.add_argument('new',type=Path)
    a.add_argument('--records',type=Path,default=base/'验证');a.add_argument('--strict',action='store_true')
    d=a.parse_args();inspect(d.old.resolve(),d.new.resolve(),d.records.resolve(),d.strict)
