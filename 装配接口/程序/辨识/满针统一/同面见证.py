"""Isolated one-normal contact-witness resolver. It only runs when
the original support has already failed its distance check. All
feasibility, search, contact, material and scoring tolerances remain.
Multiple distinct candidate positions are deliberately left unresolved.
"""
import hashlib
key='finish/plant.hpp'
source_id='f6535f543adee05e3f54d6e706924d3da2acb0a8b4cc2ca6ddb726eca2d968e2'
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def revision(s):
    assert digest(s)==source_id
    search='            V r=position(s,*axis[i]);'
    assert s.count(search)==1
    addition="""
            // A branch of the union can select a plane of an already
            // separated triangle pair. Only on the original point test
            // failure, find the same supporting plane among incident
            // pairs. Neither 'best' nor its length or normal is changed.
            if(used==1 && p_error>1.e-6){
                const Axis* witness=nullptr;
                V location{};double distance=0.;
                const double failed=p_error;
                bool ambiguous=false;
                for(const auto& cell:zones){
                    double gap=1.e9;
                    for(int k=0;k<cell.m;k++){
                        const auto& f=cell.plane[k];
                        gap=min(gap,f.h-f.n.dot(best));
                    }
                    if(std::abs(gap)>2.e-11)continue;
                    for(int k=0;k<cell.m;k++){
                        const auto& f=cell.plane[k];
                        if(std::abs(f.h-f.n.dot(best))>2.e-11 ||
                            (f.n-n).norm2()>1.e-24 ||
                            (f.n-axis[0]->n).norm2()>1.e-24)continue;
                        p_error=0.;
                        const V point=position(s,f);
                        if(!(p_error<=1.e-6) || !std::isfinite(point.norm2()))continue;
                        if(!witness){witness=&f;location=point;}
                        else if((point-location).norm2()>1.e-18)ambiguous=true;
                        distance=max(distance,p_error);
                    }
                }
                p_error=failed;
                if(witness && !ambiguous){
                    axis[0]=witness;r=location;p_error=distance;
                }
            }"""
    x=s.replace(search,search+addition)
    assert x.count('if(p_error>1.e-6)throw')==1
    return x
