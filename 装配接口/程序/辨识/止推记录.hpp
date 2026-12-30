// Project normal pressure at the *actual* post-step play. This has no
// influence on the state or controls. The output directory is optional.
struct AxialCheck {
    std::FILE* sink=nullptr;
    bool init=false;
    ~AxialCheck(){if(sink)std::fclose(sink);}
    void sample(const mjModel* m,const mjData* d,int first,int end){
        if(!init){
            init=true;
            const char* path=std::getenv("J35_BEARING_LOG");
            if(!path)return;
            sink=std::fopen(path,"ab");
            if(!sink)throw std::runtime_error("bearing check output");
        }
        if(!sink||first==end)return;
        if(end-first!=4||m->nq!=30)throw std::runtime_error("bearing layout changed");
        double force=0.,elastic=0.,error=0.,air=0.,opening=0.,excess=0.,touchdown=0.;
        for(int i=first;i<end;i++){
            const auto& z=d->contact[i];const int j=z.efc_address;
            if(j<0)throw std::runtime_error("bearing contact unavailable");
            const double sg=i-first<2?-1.:1.;
            const double gap=article::half-sg*d->qpos[28];
            const double N=d->efc_force[j]*.001;
            const double target=40000.*std::max(0.,-gap);
            force+=N;elastic+=target;error+=std::abs(target-N);
            if(gap>0.)air+=N;
            if(gap>1.e-7&&N>1.e-5)opening+=N;
            if(z.dim==3)excess=std::max(excess,.001*std::hypot(d->efc_force[j+1],d->efc_force[j+2])-z.friction[0]*N);
            if(z.dim==1&&gap<0.)touchdown+=N;
        }
        const double frame[]={d->time,m->opt.timestep,force,elastic,error,air,opening,excess,touchdown};
        if(std::fwrite(frame,sizeof(frame),1,sink)!=1)throw std::runtime_error("bearing check output");
    }
};
inline void record_bearing(const mjModel* m,const mjData* d,int first,int end){
    static thread_local AxialCheck tap;tap.sample(m,d,first,end);
}
