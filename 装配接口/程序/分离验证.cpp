// Pure translation-space oracle. No MuJoCo state or controller.
#include "局部分离.hpp"
#include <iostream>
#include <iomanip>
using namespace envelope;
int main(int argc,char**argv){
    if(argc!=4)return 2;
    Scene s;s.init(argv[1]);
    Search oracle;
    Xform t;
    const int ka=std::stoi(argv[2]),kb=std::stoi(argv[3]);
    if(ka<0||ka>=3||kb<0||kb>=3)return 3;
    std::cout<<std::setprecision(17);
    while(std::cin.read(reinterpret_cast<char*>(&t),sizeof(t))){
        s.scan(t);
        if(!oracle.solve(s,ka,kb))throw std::runtime_error("no local exit");
        auto c=oracle.response(s);
        std::cout<<(c.d<0.?-c.d:0.)<<" "<<c.n.x<<" "<<c.n.y<<" "<<c.n.z<<" "
            <<c.p.x<<" "<<c.p.y<<" "<<c.p.z<<" "<<oracle.used<<" "<<oracle.p_error<<" "
            <<oracle.twist_residual<<" "<<oracle.width<<" "<<oracle.zspan<<" "
            <<oracle.intersecting<<" "<<oracle.count<<" "<<oracle.deepest<<" "<<oracle.signed_arm<<"\n";
    }
    return std::cin.eof()?0:3;
}
