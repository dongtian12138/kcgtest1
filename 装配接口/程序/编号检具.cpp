// Exercise the two lookup tables in the same model as the contact path.
// The enumerated identifiers are not additional physics or scored inputs.
#include "plant.hpp"
#include "bars.hpp"
#include <iostream>
#include <memory>
#include <cassert>
#include <cstring>
int main(int argc,char**argv){
    if(argc!=2)return 2;
    char error[2048]{};
    auto m=mj_loadXML(argv[1],nullptr,error,sizeof(error));if(!m){std::cerr<<error;return 3;}
    auto d=mj_makeData(m);
    mj_forward(m,d);
    held::Topology top(m);held::Bars bars(m);
    assert(int(top.tip.size())==m->ngeom&&int(bars.kind.size())==m->ngeom);
    int keys=0,jaws=0,highest_key=-1,peak=-1,mask=0,nwalls=0;
    for(int i=0;i<m->ngeom;i++){
        auto label=mj_id2name(m,mjOBJ_GEOM,i);assert(label);
        bool key=std::strncmp(label,"key",3)==0;
        if(key){
            int u=std::stoi(label+3);assert(u>=0&&u<5&&bars.kind.at(i)==2+u);
            keys++;mask|=1<<u;highest_key=i;
        }else assert(bars.kind.at(i)==(std::strncmp(label,"wallstop",8)==0?1:0));
        int who=label[0]=='f'&&label[1]>='1'&&label[1]<='3'?label[1]-'1':-1;
        assert(top.tip.at(i)==who);
        if(who>=0){jaws++;peak=i;}
        if(!std::strncmp(label,"wall",4))nwalls++;
    }
    assert(keys==5&&mask==31&&jaws>0&&highest_key>=0);
    bars.add(m,d,0.);
    held::Contact actual(m,d,top);
    const int first=d->ncon;
    // Exercise the exact passive recorder on all legal geometry IDs, for both orders.
    // Added probes are never sent through a physics step.
    d->ncon=0;
    for(int i=0;i<m->ngeom;i++){
        mjContact c{};c.geom[0]=i;c.geom[1]=m->ngeom-1-i;
        c.geom1=c.geom[0];c.geom2=c.geom[1];c.efc_address=-1;c.dim=1;
        assert(!mj_addContact(m,d,&c));
        bars.add(m,d,.0);
        d->ncon=0;
    }
    std::cout<<m->ngeom<<" "<<m->nmesh<<" "<<bars.kind.size()<<" "<<top.tip.size()
        <<" "<<nwalls<<" "<<jaws<<" "<<peak<<" "<<keys<<" "<<highest_key<<" "<<first<<std::endl;
    mj_deleteData(d);mj_deleteModel(m);return 0;
}
