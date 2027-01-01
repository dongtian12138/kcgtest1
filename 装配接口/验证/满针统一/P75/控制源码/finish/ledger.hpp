// Every integration step, independently of the lower-rate pose log.
// Only diagnostics: this unit must not return a control command.
#pragma once
#include <fstream>
#include <iomanip>
#include <limits>
namespace mating {
struct Ledger {
    std::ofstream log,dense,feedback;
    bool save_all;
    struct Interval {
        long n=0,nf=0,loose=0,two=0,reverse=0,empty=0,extra=0,blocked=0;
        double t0=0.,t1=0.,depth0=0.,depth1=0.,z_low=1e6,z_high=-1e6,
                rad0=0.,rad1=0.,rad_min=1e6,rad_max=-1e6,play=0.,speed=0.,w_speed=0.,
                jaws=0.,body=0.,dist=0.,socket=0.,thread_low=1e6,thread_peak=0.,
                stop_low=1e6,stop_peak=0.,guide=0.,spring=0.,clip=0.,pin=0.,seal=0.,
                source_force=0.,source_torque=0.,pawl=0.,axial=0.,torsion=0.,tau=0.,effort=0.,
                loss=0.,couple=0.,clear=1e6,ms=0.;
        int contacts=0,clips=128,first=0,peaks=0;
        int outside_old=0,current_old=0,longest_old=0;
        double first_old=-1.,last_old=-1.,old_peak_N=0.;
        // At the beginning of each integration step. A zero normal
        // does not rule out support by the cylindrical guide.
        long both_loaded=0,neither_loaded=0,first_bare=-1,last_holding=-1;
        long hazard_run=0,longest_run=0;
        double last_hold_z=0.,first_bare_z=0.;
        void update(const Plant& p,const Vec& f){
            auto& row=p.row;
            auto* d=p.d;
            const double z=-(p.socket_inv*p.body).p[2];
            // Forces and site poses come from the start of the integration step.
            // qpos in the dense stream and nut angle here are after the step.
            if(!n){t0=d->time-p.sys.dt;depth0=z;rad0=d->qpos[29];}
            t1=d->time;depth1=z;rad1=d->qpos[29];n++;
            z_low=min(z_low,z);z_high=max(z_high,z);
            rad_min=min(rad_min,rad1);rad_max=max(rad_max,rad1);
            play=max(play,std::abs(d->qpos[28]));
            // Floating joint starts after 21 hinge positions. No modal speed veto.
            speed=max(speed,mju_norm3(d->qvel+21));
            w_speed=max(w_speed,std::abs(d->qvel[28]));
            int engaged=0;
            for(int k=0;k<3;k++){
                engaged+=row.ring[k]>0.;
                effort=max(effort,std::abs(d->actuator_force[8+k])*.000001);
            }
            empty+=!engaged;two+=engaged<2;loose+=engaged<3;
            nf+=(row[ITEM].normal+row[NUT].normal)>0.;
            extra+=row[OTHER].n>0;
            const bool held=row[ITEM].normal>0.;
            const bool toothed=row[THREAD].normal>0.;
            first+=toothed;
            if(held){last_holding=n-1;last_hold_z=z;}
            else if(first_bare<0){first_bare=n-1;first_bare_z=z;}
            both_loaded+=held&&toothed;
            if(!held&&!toothed){
                neither_loaded++;longest_run=max(longest_run,++hazard_run);
            }else hazard_run=0;
            contacts=max(contacts,d->ncon);
            clips=min(clips,p.loaded);peaks=max(peaks,p.loaded);
            jaws=max(jaws,row[NUT].normal);body=max(body,row[ITEM].normal);
            dist=min({dist,row[NUT].gap,row[ITEM].gap});
            socket=min(socket,row[GUIDE].gap);
            thread_low=min(thread_low,row[THREAD].normal);
            thread_peak=max(thread_peak,row[THREAD].normal);
            clear=min(clear,p.mesh.min_d);
            if(p.mesh.min_d < -p.mesh.legacy_depth) {
                if(!outside_old)first_old=d->time;
                outside_old++;
                longest_old=max(longest_old,++current_old);
                last_old=d->time;
                old_peak_N=max(old_peak_N,row[THREAD].normal);
            } else current_old=0;
            stop_low=min(stop_low,row[STOP].normal);
            stop_peak=max(stop_peak,row[STOP].normal);
            guide=max(guide,row[GUIDE].normal);
            spring=max(spring,row[BAND].normal);clip=max(clip,row[CLIP].normal);
            pin=max(pin,row[BORE].normal);seal=max(seal,row[SEAL].normal);
            source_force=max(source_force,mju_norm3(d->sensordata)*.001);
            source_torque=max(source_torque,mju_norm3(d->sensordata+3)*1.e-6);
            pawl=max(pawl,p.pawl_error);
            axial=max(axial,std::abs(f[2]));torsion=max(torsion,std::abs(f[5]));
            tau=max(tau,std::abs(row[PAWL].moment[2]));
            double dl=0.,dc=0.;
            for(auto& g:p.pack.stats){dl+=g.loss;dc+=g.couple;}
            loss=max(loss,dl);couple=max(couple,dc);
        }
        void output(int id,int mode,std::ofstream& stream)const{
            stream<<id<<','<<mode<<','<<n<<','<<t0<<','<<t1<<','<<depth0<<','<<depth1<<','<<z_low<<','<<z_high<<','
              <<rad0<<','<<rad1<<','<<rad_min<<','<<rad_max<<','<<play<<','<<speed<<','<<w_speed<<','
              <<nf<<','<<loose<<','<<two<<','<<empty<<','<<extra<<','<<contacts<<','<<clips<<','<<peaks<<','
              <<jaws<<','<<body<<','<<dist<<','<<socket<<','<<thread_low<<','<<thread_peak<<','<<clear<<','<<first<<','
              <<stop_low<<','<<stop_peak<<','<<guide<<','<<spring<<','<<clip<<','<<pin<<','<<seal<<','
              <<source_force<<','<<source_torque<<','<<pawl<<','<<axial<<','<<torsion<<','<<tau<<','<<effort<<','
              <<loss<<','<<couple<<','<<outside_old<<','<<longest_old<<','
              <<first_old<<','<<last_old<<','<<old_peak_N<<','
              <<both_loaded<<','<<neither_loaded<<','<<longest_run<<','<<first_bare<<','<<last_holding<<','
              <<last_hold_z<<','<<first_bare_z<<'\n';
            if(!stream)throw std::runtime_error("cannot record physical audit");
        }
    };
    Interval phase,end;
    Ledger(const char* name,bool all):save_all(all){
        auto path=std::string(name);
        log.open(path+".forces");
        log<<"index,act,steps,t0,t1,depth0,depth1,min_depth,max_depth,spin0,spin1,min_spin,max_spin,max_play,max_speed,max_spin_rate,"
              "hand_contact_steps,under_three,under_two,no_ring,extra_steps,peak_count,min_pins,max_pins,"
              "max_jaws,max_body,min_jaw_gap,min_guide_gap,min_thread,max_thread,min_gap,thread_steps,"
              "min_stop,max_stop,max_guide,max_band,max_leaf,max_bore,max_seal,"
              "max_sensor_N,max_sensor_Nm,pawl_error_N,max_filter_N,max_filter_Nmm,max_pawl_Nmm,max_drive_Nm,"
              "sum_loss_N,sum_couple_Nmm,over_20um,streak_20um,first_20um,last_20um,over_peak_N,"
              "load_overlap,load_gap,longest_load_gap,first_released,last_held,last_held_z,first_released_z\n"<<std::setprecision(14);
        if(all)dense.open(path+".poses",std::ios::binary);
        feedback.open(path+".ticks",std::ios::binary);
        if(!log||!feedback||(all&&!dense))throw std::runtime_error("output unavailable");
    }
    void observe(const Plant& p,const Vec& f,bool last){
        phase.update(p,f);if(last)end.update(p,f);
        if(save_all){
            dense.write((const char*)&p.d->time,8);
            dense.write((const char*)p.d->qpos,8*30);
            if(!dense)throw std::runtime_error("pose log");
        }
    }
    void tick(int index,double t,const Vec& q,const Vec& m,const Vec& f,const Vec& goal,const V3& fingers){
        double v[]={double(index),t};
        feedback.write((const char*)v,sizeof(v));
        for(const Vec* x:{&q,&m,&f,&goal})feedback.write((const char*)x->data(),sizeof(double)*6);
        feedback.write((const char*)fingers.data(),sizeof(double)*3);
        if(!feedback)throw std::runtime_error("feedback log");
    }
};
}
