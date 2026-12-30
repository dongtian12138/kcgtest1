"""Generate device tests from L's independent audit and the active connector.
Use the original host tests for any witness needing a contact decision.
Retain exact arithmetic order, double precision, pair order and scalar fallback.
No controller, thresholds, integration frequency or geometry changes here.
"""
from pathlib import Path
import subprocess as sp,os,json,re,hashlib,sys,shutil
here=Path(__file__).resolve().parent
def once(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
def part(s,start,stop):
    i=s.index(start)
    return s[i:s.index(stop,i)]
def prepare(model,q):
    q.mkdir(parents=True,exist_ok=True)
    src=model/'finish'
    s=(src/'surface.hpp').read_text()
    t=(src/'crossing.hpp').read_text()
    a=(src/'check.hpp').read_text()
    code=''.join([part(s,'struct V {','struct Box {'),part(s,'struct Near {','inline bool inside('),
                  part(t,'struct Pair {','struct PairSet {'),part(t,'struct Tri {','inline V vertex('),
                  part(t,'static inline bool edge_out','inline bool cull('),part(t,'static inline bool signs','// Failure-path'),
                  part(a,'constexpr double eps','// Distance traveled'),part(a,'inline bool split','struct Id {')])
    # The geometric predicates contain no host state. Lambdas inherit the
    # execution space of the enclosing device routine.
    code=re.sub(r'^([ \t]*)(?=(?:static |inline |static inline )?(?:bool|double|V|Point) (?:operator|[a-zA-Z_]\w*\())',r'\1__device__ ',code,flags=re.M)
    (q/'functions.inc').write_text(code)
    shutil.copyfile(here/'并行接口.hpp',q/'parallel.hpp')
    shutil.copyfile(here/'相交.cu',q/'overlap.cu')
    # Resolve all quoted includes via the experimental directory before
    # exposing unmodified original headers. No files in model are edited.
    (q/'surface.hpp').write_text(once(s,'#pragma once','#pragma once\n#include "parallel.hpp"'))
    for path in ['plant.hpp','station.hpp']:shutil.copyfile(src/path,q/path)
    t=once(t,'std::vector<Island> islands;','''std::vector<Island> islands;
j35parallel::Query device_check;
std::vector<Pair> retry;std::vector<int> ticket;''')
    t=once(t,'    for(Pair h:pairs){','''    const bool many=pairs.size()>=512;
    if(many){
       double z[36];for(int j=0;j<36;j++)z[j]=contacts[j].d<=0.?contacts[j].p.z:1.e30;
       device_check.scan(0,A,B,frame,pairs,z);
       retry.clear();ticket.clear();
       int first=0;
       for(const auto& b:device_check.blocks){
           cross.active+=b.count;cross.covered+=b.count;cross.projected+=b.count;
           cross.grazing+=b.extra;cross.depth=max(cross.depth,b.value);
           for(auto mask:b.mask){
               while(mask){int j=first+__builtin_ctz(mask);retry.push_back(pairs[j]);ticket.push_back(j);mask&=mask-1;}
               first+=32;
           }
       }
    }
    int sequence=0;
    for(Pair h:(many?retry:pairs)){''')
    t=once(t,part(t,"       if(h.a!=prev){prev=h.a;a=worldA(prev);}\n       Tri b=worldB(h.b);\n       if(!intersect","       if(q.d>1e-8"),"""       const auto* z0=many?&device_check.candidates[ticket[sequence++]]:nullptr;
       Point q{};int direction=-1;Tri b{};
       if(z0&&z0->usable){
           q=Point{z0->d,{z0->x,z0->y,z0->z},{z0->nx,z0->ny,z0->nz},{h.a,h.b,3}};
           direction=z0->bin;
       }else{
           if(h.a!=prev){prev=h.a;a=worldA(prev);}
           b=worldB(h.b);
           if(!intersect(a,b))continue;
           q=sheet(a,b,h);
       }
       cross.active++;
""")
    t=once(t,'       const int k=slot(q)%12;','       const int k=direction<0?slot(q)%12:direction;')
    (q/'crossing.hpp').write_text(t)
    a=once(a,'    Mesh A,B;','    Mesh A,B;\\n    j35parallel::Query other_check;'.replace('\\n','\n'))
    a=once(a,'        for(auto u:layers[3].ids) {','''        const auto& candidates=layers[3].ids;
        if(candidates.size()>=512){
            other_check.scan(1,A,B,f,candidates,nullptr);
            for(const auto& b:other_check.blocks){
                out.pairs+=b.count;out.proper+=b.extra;
                if(b.value>out.length){
                    auto u=candidates[b.idx];out.length=b.value;out.ia=u.i;out.ib=u.j;
                }
            }
            return out;
        }
        for(auto u:layers[3].ids) {''')
    (q/'check.hpp').write_text(a)
    nvcc=shutil.which('nvcc');assert nvcc
    cmd=[nvcc,'-arch=sm_86','-std=c++17','--expt-relaxed-constexpr','--fmad=false','--ftz=false',
         '--prec-div=true','--prec-sqrt=true','-O3','-Xcompiler','-fPIC,-ffp-contract=off','-c','overlap.cu','-o','overlap.o']
    sp.run(cmd,cwd=q,check=True)
    return q/'overlap.o'
def flags(q):
    root=Path(shutil.which('nvcc')).resolve().parents[1]/'lib64'
    return [str(q/'overlap.o'),'-L'+str(root),'-Wl,-rpath,'+str(root),'-lcudart']
if __name__=='__main__':prepare(Path(sys.argv[1]),Path(sys.argv[2]))
