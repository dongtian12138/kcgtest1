// Failure-path certificate only. A separating direction need not be exact.
// Compare closed intervals enclosing the projections of the represented
// vertices. A zero-width or numerically uncertain gap does not pass.
// Every product and sum is enclosed separately (no fast-math).
static bool certified_disjoint(const Tri& a,const Tri& b) {
    auto side=[](const Tri& t,V dir,bool upper){
        long double result=upper ? -HUGE_VALL : HUGE_VALL;
        const long double toward=upper ? HUGE_VALL : -HUGE_VALL;
        for(const auto& p:t.p){
            long double u=0.;
            for(int i=0;i<3;i++){
                const long double prod=static_cast<long double>(dir[i])*p[i];
                u=std::nextafter(u+std::nextafter(prod,toward),toward);
            }
            if(!std::isfinite(u))return toward;
            result=upper?std::max(result,u):std::min(result,u);
        }
        return result;
    };
    auto separated=[&](V v){
        if(!(v.norm2()>0.))return false;
        return side(a,v,true)<side(b,v,false)||side(b,v,true)<side(a,v,false);
    };
    if(separated(a.n)||separated(b.n))return true;
    for(int j=0;j<3;j++){
        if(separated(a.edge(j).cross(a.n))||separated(b.edge(j).cross(b.n)))return true;
        for(int k=0;k<3;k++)if(separated(a.edge(j).cross(b.edge(k))))return true;
    }
    return false;
}
