"""Physical counterfactuals for sample A in the full free-body rig.
One new process per condition. No trial variants are used to grade the arm.
"""
from pathlib import Path
import tempfile,subprocess as sp,shutil,json,math,sys,os,argparse,re
from 整圈转动 import read,sha,home,run,dump
def trial(original,mode,hz,dest,raw):
    info=read(original/'model_provenance.json')
    assert info['target']=='A' and 'force_balance'in info
    assert 'observed_turn'in info and info['metal_pairs']==0
    assert sha(home/'模型/步末平衡.hpp')==info['force_balance']['source']
    if shutil.disk_usage(original).free<307*2**30:raise RuntimeError('reserve')
    sub=dest/mode
    if (sub/f'A_free_{hz}.json').exists():raise FileExistsError(sub)
    if raw:os.environ['J35_RIG_ARRAYS']=str(raw/mode)
    else:os.environ.pop('J35_RIG_ARRAYS',None)
    with tempfile.TemporaryDirectory()as tmp:
        test=Path(tmp)/'sample'
        shutil.copytree(original,test,ignore=shutil.ignore_patterns('bin','*.so','*.log','__pycache__','*.pyc'))
        for key in ('physics/coupling.hpp','physics/mate_tables.hpp'):
            f=test/key
            assert sha(f)==info['diff'][key]['output']
        case=test/'physics/coupling.hpp';mat=test/'physics/mate_tables.hpp'
        c=case.read_text();s=mat.read_text()
        ratio=re.search(r'inline constexpr double ramp = ([0-9.]+);',s)
        r0=float(ratio[1]);assert .98<r0<1. and 'cam_height = 0.25;'in s
        r=r0;fixed=None;phi=0.
        if mode=='flat':
            # Same mean lift in one revolution, zero derivative everywhere.
            # At constant height there is no secondary valley constraint.
            fixed=.125
            for before,after in [('double dh=cam_height/(u<ramp?ramp*base_per_radian:-(1.-ramp)*base_per_radian);','double dh=0.;'),
               ('double h=cam_height*std::min(u/ramp,(1.-u)/(1.-ramp));','double h=.5*cam_height;'),
               ('valley.begin(m,d,u,F,cap_Nmm);','/* smooth pressure plate */')]:
                assert c.count(before)==1
                c=c.replace(before,after)
        elif mode=='mirror':r=1.-r0
        elif mode=='symmetric':r=.5
        elif mode=='shift':
            # A phase shift changes the cam and no world-frame coordinates.
            # Irrational fraction of one effective period, not a lookup table.
            phi=math.radians(120.)*(math.sqrt(2.)-1)/2.
            token='const double u=phi/base_per_radian-std::floor(phi/base_per_radian);'
            assert c.count(token)==1
            c=c.replace(token,f'const double effective=phi+{phi:.17g}; const double u=effective/base_per_radian-std::floor(effective/base_per_radian);')
        else:raise ValueError(mode)
        if r!=r0:
            s=s[:ratio.start(1)]+format(r,'.17g')+s[ratio.end(1):]
        case.write_text(c);mat.write_text(s)
        changes=[]
        for key in ['physics/coupling.hpp','physics/mate_tables.hpp']:
            current=sha(test/key)
            if current!=info['diff'][key]['output']:
                info['diff'][key]['output']=current;changes.append(key)
        assert len(changes)==1
        for k in ['finish/socket.bin','finish/plant.hpp','data/grasp.xml']:assert sha(test/k)==sha(original/k)
        item=dict(hypothesis=mode,from_provenance=sha(original/'model_provenance.json'),updated=changes[0],
                 output_sha=sha(test/changes[0]),phase_rad=phi,base_ratio=r0,profile_ratio=r,constant_height_mm=fixed)
        info['rig_counterfactual']=item
        dump(test/'model_provenance.json',info)
        run(test,[hz],sub)
        out=sub/f'A_free_{hz}.json';d=read(out)
        d['counterfactual']=item;dump(out,d)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('mode',choices=['flat','symmetric','shift','mirror']);p.add_argument('--hz',type=int,choices=[7680,15360,30720],default=7680)
    p.add_argument('--out',type=Path,default=home/'验证/平衡/面形对照');p.add_argument('--arrays',type=Path)
    x=p.parse_args();trial(x.source.resolve(),x.mode,x.hz,x.out,x.arrays)
