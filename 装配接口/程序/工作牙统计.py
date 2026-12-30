"""Summarize original mesh diagnostics without modifying solver state or motion."""
from pathlib import Path
import math,csv,os,sys,hashlib,numpy as np
def inspect(name,path,steps=None,hz=7680):
    y=np.memmap(path,dtype='<f8',mode='r').reshape(-1,18)
    assert steps is None or len(y)==steps
    assert np.array_equal(y[:,0],y[:,1]) and np.array_equal(y[:,0],y[:,2])
    events=y[:,5]>0;i=int(y[:,9].argmax());nz=int(np.count_nonzero(events))
    n=round(.005*hz);p=np.r_[0.,np.cumsum(y[:,9])]
    with open(path,'rb')as fp:h=hashlib.file_digest(fp,'sha256').hexdigest()
    return dict(run=name,hz=hz,steps=len(y),touch_steps=int(sum(y[:,9]>0.)),triangle_intersection_steps=int(sum(y[:,0]>0.)),
        fill_steps=nz,added_contacts=int(y[:,5].sum()),first_fill_step=int(events.argmax())if nz else None,peak_step=i,
        Nmax=float(y[i,9]),mean_5ms_N=float(max(p[n:]-p[:-n])/n),peak_count=int(y[i,4]),
        peak_filled=int(y[i,5]),maximum_intersection_um=float(-min(y[:,17].min(),0.)*1000),thread_sha=h)
def write(dest,items):
    values=list(items)
    with dest.open('w',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=list(values[0]),lineterminator='\n');w.writeheader();w.writerows(values)
if __name__=='__main__':
    import json,argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True)
    u=p.parse_args();items=[]
    for run in u.runs:
        x=run.with_name(run.name+'-meter')
        data=json.loads((x/'summary.json').read_text())
        if 'finish' not in data['stages']:continue
        d=data['stages']['finish']
        items.append(inspect(run.name,x/'m2_steps.f64',d['steps'],d['Hz']))
    write(u.out,items)
