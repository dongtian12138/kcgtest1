"""Reproduce the local paths in a bounded number of independent processes.
The case plan is fixed in 参考/试验组.json before assessing any held-out force.
"""
import json,time,sys,os,subprocess as sp
from pathlib import Path
base=Path(__file__).resolve().parents[1]
job=base/'程序/平衡回程.py'
plan=base/'参考/试验组.json'
result=base/'记录';build=base/'计算';build.mkdir(exist_ok=True)
def main():
    active={};pending=json.loads(plan.read_text());missed=[]
    def resume_first(item):
        v,m,k=item
        seq=json.loads((base/('参考/L10_'+v+'.json')).read_text())
        raw=next(r for r in seq if r['target_mm']==m)
        code='%s_i%03d_'%(v,raw['index'])+('half' if k==.5 else 'k%d'%k)
        return not (build/(code+'_partial.npz')).exists()
    pending.sort(key=resume_first)
    slots=int(os.environ.get('LIP_WORKERS','1'))
    if slots<1:raise ValueError(slots)
    if not pending:raise ValueError('Missing case plan')
    if not (base/'反肩圆角/圆角对照.json').is_file():pending.insert(0,None)
    while active or pending:
        for p in list(active):
            if p.poll() is None:continue
            key,record=active.pop(p)
            record.close()
            if p.returncode:missed.append(key)
            print('closed',key,'exit',p.returncode,flush=True)
        while pending and len(active)<slots:
            item=pending.pop(0)
            if item is None:
                log=(build/'A_R010.log').open('a')
                p=sp.Popen([sys.executable,'-Bu',str(job.with_name('反肩小圆角.py'))],stdout=log,stderr=sp.STDOUT)
                active[p]=('A_R010',log)
                print('begin A_R010',p.pid,flush=True)
                continue
            v,m,k=item
            cfg=json.loads((base/('参考/L10_'+v+'.json')).read_text())
            r=next(r for r in cfg if r['target_mm']==m)
            name='%s_i%03d_'%(v,r['index'])+('half'if k==.5 else 'k%d'%k)
            if (result/(name+'.json')).exists() and (base/'样本'/(name+'.npz')).exists():continue
            log=(build/(name+'.log')).open('a')
            args=[str(job.with_name('加密检查.py')),v,str(m)] if k==.5 else [str(job),v,str(k),str(m)]
            p=sp.Popen([sys.executable,'-Bu',*args],stdout=log,stderr=sp.STDOUT)
            active[p]=(name,log)
            print('begin',name,'turn',m,'pid',p.pid,flush=True)
        if active or pending:time.sleep(2.)
    if missed:raise RuntimeError(['failed cases',*missed])
if __name__=='__main__':main()
