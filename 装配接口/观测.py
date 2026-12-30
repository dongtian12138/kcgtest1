"""Instrument only the observation side, directly after the corresponding completed physics step."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
def meter(dst):
    shutil.copyfile(root/'模型/逐指.hpp',dst/'physics/digit_meter.hpp')
    for stage,filename,after,obj in [
        (0,'physics/transit.cpp','        const Contact c(m, d, sys);','sys'),
        (1,'physics/insert.cpp','        Contact c(m, d, bodies);','bodies'),
        (2,'finish/plant.hpp','        readout();','sys')]:
        if stage==1:
            tail=dst/'physics/tail.hpp'
            text=tail.read_text()
            anchor='            Contact c(m, d, bodies);'
            assert text.count(anchor)==1
            tail.write_text('#include "digit_meter.hpp"\n'+text.replace(anchor,anchor+'\n            j35meter::sample(m,d,bodies.tip,bodies.tool,bodies.ring,bodies.shell,1);'))
        p=dst/filename;s=p.read_text();assert s.count(after)==1,(filename,after)
        line=f'j35meter::sample(m,d,{obj}.tip,{obj}.tool,{obj}.ring,{obj}.shell,{stage});'
        s='#include "digit_meter.hpp"\n'+s.replace(after,after+'\n        '+line)
        if stage==2:
            mark='        readout();'
            # Expose range checks that never enter the policies or effector measurements.
            s=s.replace(mark,mark+'''
        if(const char* v=std::getenv("J35_LOG")){
            if(interface.outside_leaf || interface.outside_shield || interface.wrong_hole){
                if(!range_log.is_open()){
                    range_log.open(std::string(v)+"/range.csv");
                    if(!range_log)throw std::runtime_error("measurement report unavailable");
                    range_log<<"t,leaf_outside,shield_outside,pairing_mismatch\\n";
                }
                range_log<<d->time<<","<<interface.outside_leaf<<","<<interface.outside_shield<<","<<interface.wrong_hole<<"\\n";
                interface.outside_leaf=interface.outside_shield=interface.wrong_hole=0;
            }
        }''')
            s=s.replace('std::ofstream m2log;','std::ofstream m2log,range_log;')
            if '#define J35_RESOLVE_METAL' in s:
                sig='    void readout(){'
                assert s.count(sig)==1
                s=s.replace(sig,(root/'模型/压力记录.hpp').read_text()+sig)
                s=s.replace(mark,mark+'\n        if(const char* meter_path=std::getenv("J35_LOG"))audit_metal(meter_path);')
        p.write_text(s)
