"""Check controller outputs, forces, and the loaded meshes against the run
compiled with dynamic bounds instrumentation. Nonidentical streams are reported.
"""
from pathlib import Path
import json,argparse,csv,hashlib
import numpy as np
root=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def equal(a,b,width):
    x,y=[np.memmap(p,dtype='<f8',mode='r').reshape(-1,width)for p in [a,b]]
    first=None;peak=0.
    for j in range(0,min(len(x),len(y)),32768):
        k=min(len(x),len(y),j+32768);u=x[j:k];v=y[j:k]
        assert np.isfinite(u).all()and np.isfinite(v).all()
        if first is None and not np.array_equal(u,v):first=int(j+np.where((u!=v).any(1))[0][0])
        peak=max(peak,float(np.max(abs(u-v))))
    return dict(reference_steps=len(x),bounds_steps=len(y),reference_sha=sha(a),bounds_sha=sha(b),
        first_differing_row=first,max_abs_difference=peak,identical=sha(a)==sha(b))
def pair(dirs,v):
    tag=v+'_2042_local';before=dirs[0]/tag;check=dirs[1]/tag
    logs=[(p/(tag+'.log')).read_text(errors='replace')for p in dirs]
    audit=['runtime error:','Sanitizer','Assertion failed','Segmentation fault','Traceback','terminate called']
    assert not any(k in s for k in audit for s in logs)
    command=(dirs[1]/(v+'.cmd')).read_text()
    for stage in ['transit.cpp','insert.cpp','continuous.cpp']:assert stage in command
    wrapper=(dirs[1]/'checked-g++').read_text()
    for arg in ['-D_GLIBCXX_ASSERTIONS','-fsanitize=bounds-strict','-fno-sanitize-recover=all']:assert arg in wrapper
    assert read(before/'input.json')==read(check/'input.json')
    assert sha(before/'start/carry.npz')==sha(check/'start/carry.npz')
    info=[read(x/'result.json')for x in [before,check]]
    streams={}
    for k,n in [('0.f64',22),('1.f64',22),('2.f64',22),('m2_steps.f64',18),('pressure.f64',12),('separation.f64',33)]:
        a,b=[x/(tag+'-meter')/k for x in dirs]
        if not a.exists()and not b.exists():continue
        streams[k]=equal(a,b,n)
    records=[read(p/(tag+'-meter')/'summary.json')for p in dirs]
    status=[x['outcome']for x in info]
    r=dict(model=v,trial=tag,initial_input=sha(before/'input.json'),results=[sha(x/'result.json')for x in (before,check)],
          controller_outcomes=status,peaks=[x['maxima_N']for x in records],phase_steps=[x['measured_steps']for x in records],
          stages_compiled=['pickup','entry','finish'],instrumentation=wrapper.split('exec /usr/bin/g++ ',1)[1].split(' "$@"')[0],
          sanitizer_reports=0,identical=all(q['identical']for q in streams.values()),streams=streams)
    print(v,status,r['identical'],flush=True);return r
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('checked',type=Path)
    p.add_argument('--models',nargs='+',default=['C','TE']);p.add_argument('--out',type=Path,default=root/'验证/导向/运行检查')
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    for k in a.models:
        x=pair((a.reference,a.checked),k)
        (a.out/(k+'_比对.json')).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
