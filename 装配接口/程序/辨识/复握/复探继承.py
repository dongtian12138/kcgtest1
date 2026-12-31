"""Restore a pending axial load selection based solely on the already
recorded 118 decision. Compare the unmodified policy to the continuous
two-grasp episode first. The paired pilots stay ungraded and unstitched.
"""
from pathlib import Path
import os,sys,hashlib,datetime,json,ctypes,shutil
import numpy as np
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,read,sha,once,table
from 合力换算 import legacy
from 合力核验 import evaluate,pair,series,records
from 回握复核 import exposures
def history(d):
    q=d/'随环复位/C/C_L01'
    row=table(q/'trace.csv.qualification')[0];frame=table(q/'trace.csv.pair')[0]
    assert row['turn']==frame['turn']=='118'and frame['step']==row['step']
    assert row['request_support']=='1' and all(row[k]=='0'for k in ['retry','stop','reverse_count','ambiguous','pressure_test','reduce_support'])
    assert frame['work']=='1'and frame['permission']==frame['ok']=='0'
    return dict(qualification=row,transfer=frame,shift=table(q/'trace.csv.clock')[0],
       initial=sha(q/'trace.csv.at_133'),start=sha(q/'receipt.json'))
def make(d,v,mode):
    doc=history(d);folder=d/'复探继承'/mode;path=folder/'模型'
    case='C_L01';key='finish/continuous.cpp';ref=d/'随环复位/C'
    raw={'original':ref,'project':d/'合力输入/project/C','follow':d/'随环驱动/C'}[mode]
    src=raw/'模型';a=read(raw/'build.json')
    assert all(sha(src/k)==x for k,x in a['source'].items())
    prev=ref/case;trial=d/'合力输入/来源'/case
    assert doc['initial']==sha(trial/'finish/trajectory.csv.at_133')
    if mode=='original':
        source,code=legacy(d,v,prev,d/'终检版/静置/C/来源'/case)
        assert source==trial
    else:
        primary=v/'合力/继承_original.json'
        assert read(primary)['all_shared']and read(primary)['prior']==doc
        code=(src/key).read_text()
    flag='true'if doc['qualification']['request_support']=='1'else 'false'
    patch=once(code,'        previous_work=at-15;','        previous_work=at-15;\n        next_supported_test='+flag+';')
    if not path.exists():
        shutil.copytree(src,path,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
        (path/key).write_text(patch)
        a['changes'][key]=a['source'][key]=sha(path/key)
        a.update(prior_command=doc,previous=sha(raw/'build.json'),audit=sha(Path(__file__)),diagnostic=True,branch=mode)
        (folder/'build.json').write_text(json.dumps(a,ensure_ascii=False,indent=1)+'\n')
    version=read(folder/'build.json')
    assert version['audit']==sha(Path(__file__))and version['prior_command']==doc
    assert all(sha(path/k)==s for k,s in version['source'].items()) and (path/key).read_text()==patch
    assert [x for x,u in read(raw/'build.json')['source'].items()if version['source'][x]!=u]==[key]
    o=v/'合力'/('继承_'+mode+'_登记.json')
    declaration=dict(scored=False,from_tray=False,mode=mode,program=sha(Path(__file__)),prior=doc,source=sha(raw/'build.json'),
          changed_only=key,compare_replay=sha(raw/case/'receipt.json'),code=sha(folder/'build.json'),first=133,last=138,
          expected='all eight streams for original, projected profiles identical to active test command or longer',
          registered=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if not o.exists():o.write_text(json.dumps(declaration,indent=1,allow_nan=False)+'\n')
    else:assert read(o)==dict(declaration,registered=read(o)['registered'])
    return path,trial,folder/case,raw/case,o
def measure(d,v,mode,info):
    m,trial,actual,ref,file=info
    assert sha(actual/'trace.csv.at_133')==history(d)['initial'] and read(actual/'receipt.json')['source']==sha(trial/'manifest.json')
    count=records(ref,133)
    k,summary,_=pair(ref,actual,133,dict(unchanged_min_seconds=1.3,method='audit'))
    assert k==count
    identical=True
    for name,a in summary.items():
        x=series(ref,name,a['width'])[a['source_offset']:]
        y=series(actual,name,a['width'])
        a['old_count']=len(x);a['new_count']=len(y)
        a['same']=a['common']==len(y)==len(x)
        identical &=a['same']
    targets=table(actual/'trace.csv.reserve');c=table(actual/'trace.csv.qualification')
    assert len(c)==len(targets)==1 and c[0]['turn']=='133'
    assert targets[0]['active']==c[0]['reduce_support']
    old=next(g for g in table(ref/'trace.csv.reserve') if g['turn']=='133')
    base_vote=next(g for g in table(ref/'trace.csv.qualification')if g['turn']=='133')
    raw=exposures(m,trial,actual);camera={}
    for f in sorted((actual/'camera').glob('*.npz')):
        orig=ref/'camera'/f.name;ok=False
        if orig.is_file():
            with np.load(orig)as x,np.load(f)as y:ok=set(x.files)==set(y.files)and all(x[u].tobytes()==y[u].tobytes()for u in x.files)
        camera[f.name]=dict(same=ok,new=sha(f),earlier=sha(orig)if orig.is_file()else None)
    if mode=='original':assert identical and old==targets[0] and base_vote==c[0] and all(i['same']for i in camera.values())
    before=evaluate(ref,133);after=evaluate(actual,133)
    if identical:assert before['retained_mm']==after['retained_mm']and before['gate']==after['gate']
    n=records(ref,135)-records(ref,133)
    assert all(x['common']>=n for x in summary.values()if x['width']not in (78,14))
    res=dict(source=sha(file),method=mode,observer=sha(Path(__file__)),reader=sha(here/'合力核验.py'),prior=history(d),
        registered=sha(actual/'receipt.json'),old=sha(ref/'receipt.json'),first=133,last=138,scored=False,primary_steps=n,
        start_match=count,all_shared=identical,streams=summary,images=camera,images_checked=len(raw),old_probe=old,new_probe=targets[0],
        old_vote=base_vote,new_vote=c[0],before=before,after=after)
    (v/'合力'/('继承_'+mode+'.json')).write_text(json.dumps(res,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(mode,identical,'common',summary['2.f64']['common'],'pulse',targets[0]['active'],targets[0]['force_target_N'],
       'retained',after['retained_mm'],'peak',after['during']['peak_finger_F123_N'],'stop',after['during']['peak_stop_N'],after['gate'],flush=True)
def main(d,v,mode):
    info=make(d,v,mode);m,trial,dst,_,_=info
    if not dst.exists():
        os.chdir(m);run(m,trial,dst,133)
        f=ctypes.CDLL(None).fflush;f.argtypes=[ctypes.c_void_p];f.restype=ctypes.c_int
        if f(None):raise OSError('flush')
    measure(d,v,mode,info)
if __name__=='__main__':assert __debug__;main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
