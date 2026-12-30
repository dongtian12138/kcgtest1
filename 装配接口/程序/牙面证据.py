"""Use exact binary-rational projections to check each failed triangle pair.
A native C++ call separately checks the production interval enclosure. Includes
true intersections, edge contact and grazing cases. Units are mm.
"""
import json,math,itertools,ctypes as c,subprocess as sp,tempfile
from fractions import Fraction as F
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parents[1]
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def cross(a,b):return tuple(a[i]*b[j]-a[j]*b[i]for i,j in [(1,2),(2,0),(0,1)])
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def edges(t):return [sub(v,u)for u,v in zip(t,t[1:]+t[:1])]
def exact(A,B):
    A,B=[[[F(float(x))for x in v]for v in t]for t in (A,B)]
    a,b=edges(A),edges(B);na,nb=[cross(*u[:2])for u in (a,b)]
    axes=[na,nb]+[cross(u,v)for u in a for v in b]+[cross(n,v)for n,l in [(na,a),(nb,b)]for v in l]
    assert dot(na,na)>0 and dot(nb,nb)>0
    for n in axes:
        if not dot(n,n):continue
        p=[dot(u,n) for u in A];q=[dot(v,n) for v in B]
        if min(p)>max(q):L=min(p)-max(q)
        elif min(q)>max(p):L=min(q)-max(p)
        else:continue
        return dict(axis=list(map(float,n)),positive_dot_gap=str(L),separation_mm=float(L)/math.sqrt(float(dot(n,n))))
    return None
def native(td):
    # Include the exact helper from the adapter, not a rewrite of the test.
    head=here.parent/'J599-R2/模型/力学/mesh/surface.hpp'
    text=head.read_text();assert 'struct V {' in text
    file=td/'t.cpp';lib=td/'t.so'
    file.write_text('#include "'+str(head)+'"\nusing namespace threaded;\n'+
      'using Tri=Scene::Tri;\n'+(here/'模型/分离证据.hpp').read_text()+r"""
extern "C" int check(double*q){
 auto face=[&](int i){
    Tri t;for(auto&p:t.p){p={q[i],q[i+1],q[i+2]};i+=3;}
    t.n=t.edge(0).cross(t.edge(1)).unit();return t;
 };
 return certified_disjoint(face(0),face(9));
}
""")
    sp.run(['g++','-std=c++17','-fPIC','-O3','-ffp-contract=off','-shared',str(file),'-o',str(lib)],check=True)
    f=c.CDLL(str(lib)).check;f.argtypes=[c.c_void_p];f.restype=c.c_int
    def result(a,b):
        t=np.ascontiguousarray([a,b],dtype=np.float64)
        assert t.shape==(2,3,3)
        return bool(f(t.ctypes.data))
    return result
def main():
    folder=here/'验证/三维旋转';d=json.loads((folder/'历史/C_15360交点.json').read_text())
    with tempfile.TemporaryDirectory() as path:
        rule=native(Path(path));answer=[]
        for e in d['records']:
            A,B=e['A'],e['B'];ref=exact(A,B)
            assert ref and rule(A,B)and rule(B,A)
            answer.append(dict(triangles=e['index'],interval_test=True,exact=ref))
        examples=[]
        base=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]])
        for kind,b in [('coplanar',base),('shared vertex',base+[2.,0.,0.]),('shared edge',base*[1.,-1.,1.]),('coplanar gap',base+[2.+1e-10,0.,0.]),
              ('line',np.array([[.2,.5,-1.],[1.,.2,1.],[1.,.4,1.]])),('very close',base+[0.,0.,1.e-12])]:
            ok=rule(base,b);assert ok==bool(exact(base,b));examples.append(dict(kind=kind,disjoint=ok))
        rng=np.random.default_rng(599)
        intersect=separated=unclear=0
        for _ in range(800):
            a,b=rng.standard_normal((2,3,3))+[16.,-12.,-10.]
            if _%4==0:b[0]=a[2]
            if _%4==1:b[0]=a[2]+rng.normal(size=3)*1.e-9
            ref=exact(a,b);out=rule(a,b)
            assert not out or ref
            if not ref:intersect+=1
            else:separated+=1;unclear+=int(not out)
        assert intersect>100 and separated>100
        payload=dict(records=answer,known=examples,random_total=intersect+separated,intersections=intersect,
                      strict_separations=separated,uncertified=unclear,wrong_clearances=0)
        (folder/'分离证据.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
        print('bounds',*[x['exact']['separation_mm']for x in answer],intersect,separated,unclear)
if __name__=='__main__':main()
