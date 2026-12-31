"""Offline swept-envelope check across an actual command sequence.
Certify separation against the finite S5 surface, including slots. A
translation bound is a geometric screen, not a changed pressure model."""
from 进度 import *
def aperture(v,t,first,last):
    p,g,o=paths(v,t);f=p/'finish';m=cmodel(v)
    body=raw(f/'trajectory.csv.poses',31);x=raw(g/'2.f64',22)
    rows=lines(f/'trajectory.csv.forces')
    owner=[a for a in rows if int(a['index'])>=0]
    assert any(int(r['index'])==last for r in owner)
    i=sum(int(r['steps'])for r in owner if int(r['index'])<first)
    h=sum(int(r['steps'])for r in owner if int(r['index'])<=last)
    assert h<=min(len(body),len(x))
    sys.path[:0]=[str(m/'finish'),str(m)];os.chdir(m)
    from clear import check_shell,transforms
    cfg=read(p/'pickup/parameters.json')
    labels=('all','closing','drive','exit');records={}
    start=i
    selected=[]
    for w in owner:
        index=int(w['index'])
        if index<first or index>last:continue
        n=int(w['steps'])
        if n<=0:continue
        best=1e6;upper=1e6;pts=0
        for j in range(start,start+n,32768):
            data=body[max(0,j-1):min(j+32768,start+n)];mat=transforms(data)
            coll=check_shell(mat,cfg,data[:,0],scope=(11,13,16),resolution=.10)
            best=min(best,min(k['lower_mm']for k in coll.values()))
            upper=min(upper,min(k['upper_mm']if k['upper_mm']is not None else 1e6 for k in coll.values()))
            pts+=len(data)
            del mat
        force=x[start:start+n,[21,15,9]]
        entry=dict(index=index,steps=n,phase=int(w['act']),min_depth=float(w['min_depth']),lower=best,upper=upper,
                   lower_projected=best-max(0.,15.0114-float(w['min_depth'])),fixture=float(force.max()))
        selected.append(entry)
        print(index,n,round(best,3),round(upper,3),round(entry['lower_projected'],3),entry['fixture'],flush=True)
        start+=n
    assert start==h
    r=dict(version=v,case=t,actions=selected,model=sha(m/'data/surfaces.npz'),source=sha(m/'finish/clear.py'),
        program=sha(Path(__file__)),case_files=sha(p/'input.json'),steps=h-i,poses=hashlib.sha256(memoryview(body[i:h]).cast('B')).hexdigest())
    write(o/('指座间隙-'+str(first)+'-'+str(last)+'.json'),r)
if __name__=='__main__':assert __debug__;aperture(*sys.argv[1:3],*map(int,sys.argv[3:]))
