"""Create an isolated model variant of a local B4 or L source checkout.
No historical run or controller policy is rewritten, and no observations are supplied.
"""
from pathlib import Path
from 接口几何 import Model,root,sha,read
from 力表 import table
import argparse,json,shutil,tempfile,sys,os
import numpy as np
def swap(f,a,b,count=1):
    t=f.read_text()
    if t.count(a)!=count:raise ValueError((str(f),a,t.count(a),count))
    f.write_text(t.replace(a,b))
def section(f,a,b,repl):
    t=f.read_text();i=t.index(a);j=t.index(b,i+len(a))
    f.write_text(t[:i]+repl+t[j:])
def prepare(src,dest,variant='TE',step=.5,properties=None,both=False,fine=False,elastic=None,local_support=False,sample=None,foundation=False,forecast_um=None,incident=False,slip=None,legacy=False):
    if sample is None:sample=variant!='TE' and not (both or fine)
    explicit=local_support or foundation or forecast_um is not None or incident or slip is not None
    if legacy and explicit:raise ValueError('choose either the historical or a specified metal law')
    if not explicit and not legacy and not (both or fine) and elastic is not False:
        slip=64
    if slip is not None:
        if slip not in (0,1,2,4,8,16,32,64):raise ValueError('sliding correction iterations')
        incident=True
    if incident:
        if foundation or local_support or forecast_um is not None:raise ValueError('choose a single contact method')
        foundation=True;local_support=True;forecast_um=20
    if elastic is None:elastic=not (both or fine)
    src=Path(src).resolve(strict=True);dest=Path(dest).resolve()
    if dest.exists()or dest.is_relative_to(src):raise ValueError('choose a new destination outside the original program')
    dest.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(dest.parent).free<305*2**30:raise RuntimeError('retaining 300 GiB free space')
    material=Model(variant,sample)
    if not (src/'physics/coupling.hpp').is_file()or sha(src/'finish/insert_load.hpp')!='7afba12996c8befc5c51137c37fedf06203b8ad3af6f4377c195c07d1828e12a':
        raise ValueError('unsupported insert source')
    if not (src/'finish/socket.bin').is_file()or sha(src/'finish/socket.bin')!='a32949f1e69be52bb66bc18832a05fee65a1e5bc82bba04f2178826316c0a1af':
        raise ValueError('unsupported input geometry')
    def sources(d):
        return {str(f.relative_to(d)):sha(f)for f in sorted(d.rglob('*'))if f.is_file()and f.suffix not in ('.so','.pyc','.log')and f.parts[len(d.parts)]not in ('bin','.git','.venv','build','__pycache__') }
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.m3-')as staging:
        d=Path(staging)/'assembly'
        # Only local program sources and small tables. No old runs, executables, or link to their venv.
        d.mkdir()
        for sub in ['physics','finish','data','twin','control','branch','challenge','replay']:
            if (src/sub).is_dir():shutil.copytree(src/sub,d/sub,ignore=shutil.ignore_patterns('__pycache__','*.so','*.pyc','*.mjb','*.log','*.tmp','.venv','bin'))
        for f in src.iterdir():
            if f.is_file()and f.suffix in ('.py','.sh','.toml','.txt'):shutil.copy2(f,d/f.name)
        (d/'bin').mkdir()
        inp=sources(d)
        from mujoco import MjModel
        front=d/'data/grasp.xml';base=MjModel.from_xml_path(str(front))
        if base.nq not in (24,30)or base.joint('play').qposadr[0]!=base.nq-2 or base.joint('spin').qposadr[0]!=base.nq-1:raise ValueError('joint layout')
        V=dict(version=material.spec['version'],target=variant,metal_pairs=material.npairs,source_nq=base.nq,
         definition_sha256=sha(material.model/'parts.json'),glb_sha256=sha(material.glb))
        if sample:
            V['observed_turn']={'equivalent_order':material.L['count'],'supplier_confirmed':False,
              'calibration':sha(material.model.parent/'样件记录.json'),'hardware_state':variant}
        V['grip_parts']=material.scene(front,front)
        from 导向 import audit
        audit(d,material.keys,material.S)
        V['guide_and_flange']=material.face_stats
        # A fixed path of unit gradient is a second generalized-force row.
        # It adds neither a body nor an actuator. No external sensor reads it.
        both=(both or fine or elastic) and not material.te
        if fine and elastic:raise ValueError('pick one law for static friction')
        if both:
            swap(front,'</tendon>','  <fixed name="j599_face_phase"><joint joint="spin" coef="1"/></fixed>\n  </tendon>')
            V['valley']='implicit two-flank'
            if elastic:
                if base.nuserdata!=0:raise ValueError('user state is occupied')
                swap(front,'<option ','<size nuserdata="5"/>\n  <option ')
                V['valley']='two-flank with tangential compliance'
        if material.te and elastic:
            if base.nuserdata!=0:raise ValueError('user state is occupied')
            swap(front,'<option ','<size nuserdata="16"/>\n  <option ')
            V['blade_history']='two components per tip and four thrust surfaces'
        fresh=MjModel.from_xml_path(str(front))
        assert fresh.nq==base.nq and fresh.nv==base.nv
        assert all(np.allclose(fresh.body(k).mass,[v['mass_g']*.001])for k,v in [('instrumented_tool',material.core),('ring',material.ring)])
        assert fresh.ngeom>0 and fresh.nmesh+1==fresh.ngeom
        V['solver']=dict(nq=fresh.nq,ngeom=fresh.ngeom,nmesh=fresh.nmesh,plug_g=material.core['mass_g'],sleeve_g=material.ring['mass_g'])
        V['visual_surfaces']=material.surface_archive(d)
        V['thread']=material.thread(d/'finish/socket.bin',step)
        V['law']=table(material,d/'physics/mate_tables.hpp',properties)
        # Derive mass, joint alignment and rolling traction from the replacement body.
        fn=d/'physics/coupling.hpp'
        swap(fn,'#include "robot.hpp"','#include "robot.hpp"\n#include "mate_tables.hpp"')
        swap(fn,'z.dist=gap;z.dim=3;','z.dist=gap;z.dim=mu>0.?3:1;')
        gear=(root/'模型/止退.hpp').read_text().replace('m->nq!=24',f'm->nq!={base.nq}').replace('d->qpos[22]','d->qpos[m->nq-2]').replace('d->qpos[23]','d->qpos[m->nq-1]')
        if both:
            gear=(root/'模型/齿谷.hpp').read_text()+gear
            def edit(a,b):
                nonlocal gear
                if gear.count(a)!=1:raise ValueError(a)
                gear=gear.replace(a,b)
            if fine:
                edit('            const double R=1.e-5;', '            const double R=1.e-8;')
                edit('const double Rt=.001;', 'const double Rt=.0001;')
                V['valley']='two-flank low drift'
            edit('struct Inside {','struct Inside {\n    Valley valley;')
            edit('return loss<0?0.:.001*d->efc_force[loss];','return loss<0?0.:.001*d->efc_force[loss]+valley.moment(d);')
            edit('dh=dh*(1.+','valley.begin(m,d,u,F,cap_Nmm);\n            dh=dh*(1.+')
            edit('if(cap_Nmm>0.){','valley.tune(m,d);\n        if(cap_Nmm>0.){')
            if elastic:
                gear='#define J599_PREFLEX\n'+gear+'#undef J599_PREFLEX\n'
            save='save_stretch(m,d);' if elastic else ''
            swap(fn,'mj_step2(m,d);','mj_step2(m,d);valley.restore(m,d);'+save)
            swap(d/'finish/plant.hpp','mj_step2(m,d);','mj_step2(m,d);inside.valley.restore(m,d);'+('inside.'+save if save else ''))
        if material.te and elastic:
            gear='#define TE_PREFLEX\n'+gear+'#undef TE_PREFLEX\n'
            swap(fn,'mj_step2(m,d);','mj_step2(m,d);save_stretch(m,d);')
            swap(d/'finish/plant.hpp','mj_step2(m,d);','mj_step2(m,d);inside.save_stretch(m,d);')
        section(fn,'struct Inside {','    void solve(',gear)
        fn=d/'physics/empty.hpp'
        if 'model->ngeom != 190' in fn.read_text():
            swap(fn,'model->ngeom != 190 || model->nmesh != 189',f'model->ngeom != {fresh.ngeom} || model->nmesh != {fresh.nmesh}')
        fn=d/'physics/contact.hpp'
        if 'tip[224]' in fn.read_text():
            swap(fn,'tip[224]','tip[1024]');swap(fn,'m->ngeom >= 224','m->ngeom >= 1024')
            swap(fn,'                digits[finger] += .001 * w[0];','                if(u==b.shell || v==b.shell){unexpected++;continue;}\n                digits[finger] += .001 * w[0];')
        # Shift cable exit where defined by the original plug tail.
        for file in ['physics/contact.hpp','twin/tray.py','finish/path.py','twin/clearance.py']:
            f=d/file
            f.write_text(f.read_text().replace('31.0134',str(material.S['plug_length'])))
        if not material.te:
            # Move the TE tail verification strip past the larger J599 cap.
            # Same 3.8 mm inspection span, same accepted radii and evidence thresholds.
            lo=round(material.L['retainer_top']+material.half,5);hi=round(lo+3.8,5)
            assert hi<material.S['plug_length']-material.S['rear_land']
            swap(d/'twin/tray.py','band(23.0, 26.8)',f'band({lo}, {hi})')
            V['tray_profile_interval_mm']=[lo,hi]
        fn=d/'twin/dynamics.py'
        swap(fn,'if name in {"seat", "end", "thread_bound", "nut_bound"}','if name in {"seat", "end", "thread_bound", "nut_bound", "m3_cap"} or name.startswith("m3_grip_")')
        swap(fn,'        m.geom("nut_bound").friction[0] = .45','        for i in range(m.ngeom):\n            if m.geom(i).name.startswith(("nut_bound","m3_grip_")):m.geom(i).friction[0]=.45')
        if base.nq==24:
            swap(fn,'name, (1, 0) if name.startswith("wall") else (0, 1)','name, (1, 0) if name.startswith("wall") else (0, 2) if name.startswith("guard_plate_") else (0, 1)')
            swap(fn,'if m.geom_contype[g] in [8, 16]:','if m.geom_contype[g] in [8, 16] or m.geom(g).name.startswith("guard_plate_"):')
        fn=d/'twin/sequence.py'
        swap(fn,'    t.m.geom("nut_bound").friction[0] = cell[\'ring_grip_mu\']','    for i in range(t.m.ngeom):\n        if t.m.geom(i).name.startswith(("nut_bound","m3_grip_")):t.m.geom(i).friction[0]=cell["ring_grip_mu"]')
        if (d/'inspection.py').exists():
            f=d/'inspection.py';f.write_text(f.read_text().replace("model.geom('nut_bound').friction[0]==mu",'all(model.geom(k).friction[0]==mu for k in range(model.ngeom) if model.geom(k).name.startswith(("nut_bound","m3_grip_")))'))
        # Verify a purported thread crossing only when the original projected
        # witness failed. Negative clearance checks are unchanged.
        cross=d/'finish/crossing.hpp'
        if sha(cross)!='e7e963b7be0ce57cdeec779e7d674b2d5890443d944bf21df4344cda3c777e5e':
            raise ValueError('unrecognized thread intersection code')
        swap(cross,'void monitor(double motion){',(root/'模型/分离证据.hpp').read_text()+'\nvoid monitor(double motion){')
        swap(cross,'           cross.orphan++;continue;',
                   '           if(certified_disjoint(a,b)){--cross.active;continue;}\n           cross.orphan++;continue;')
        V['crossing_recheck']='strict separated projection intervals only'
        if local_support:
            from 程序.局部牙侧 import install
            install(d/'finish',d/'finish',incident)
            if incident:V['incident_support']=sha(root/'模型/跨界牙侧.hpp')
            V['thread_witness']='sector and half-pitch span, support-cone priority'
        fn=d/'finish/insert_load.hpp'
        prefix=fn.read_text().split('struct Profile {')[0].replace('#include "points.hpp"','#include "points.hpp"\n#include "mate_tables.hpp"')
        fn.write_text(prefix+(root/'模型/插芯.hpp').read_text())
        fn=d/'finish/plant.hpp'
        swap(fn,'c.dim=3;c.efc_address','c.dim=friction>0.?3:1;c.efc_address')
        swap(fn,'d->efc_type[j]!=mjCNSTR_CONTACT_ELLIPTIC','d->efc_type[j]!=(z.dim==1?mjCNSTR_CONTACT_FRICTIONLESS:mjCNSTR_CONTACT_ELLIPTIC)')
        swap(fn,'for(int l=0;l<3;l++){','for(int l=0;l<z.dim;l++){')
        swap(fn,'double mu=.45;', 'double mu=article::thread_mu;')
        swap(fn,'add(type,plug_id,sock.apply(p),map3(sock.r,n),gap,.45);','''const double friction=type==BAND?article::band_mu:type==CLIP?article::shaft_mu:type==SEAL?0.:.24;
            add(type,plug_id,sock.apply(p),map3(sock.r,n),gap,friction);''')
        section(fn,'                // Quadrature weight','                const double rn=', '''                // Per-point spring rate in N/m. Grouped pressures preserve their load and centre.
                double weight=1.;
                if(kind[k]==CLIP)weight=std::max(1.,spring[k]/(1000.*article::jaw_k));
                if(kind[k]==SEAL)weight=std::max(1.,spring[k]/10000.);
''')
        swap(fn,'double want=std::max(0.,-50807.3828125*c.dist-d->efc_vel[c.efc_address]);','double want=inside.target(d,k);')
        swap(fn,'// Stop face origins from the 32 opposed metal boxes on the 17.5 mm circle.','// 32 equal stations on the /26 metal shoulder, facing the /20 metal rim.')
        swap(fn,'auto p=rel.apply({17.5*std::cos(a),17.5*std::sin(a),0.});','auto p=rel.apply({19.335*std::cos(a),19.335*std::sin(a),article::shoulder});')
        swap(fn,'auto g=p[2]+14.60499966;', 'auto g=p[2];')
        swap(fn,'g,.26,0.);','g,.26,0.,.0006);')
        if forecast_um is not None and (not foundation or forecast_um not in (2,20,80)):
            raise ValueError('a predictive candidate horizon requires the compliant normal law')
        if foundation:
            if not local_support:raise ValueError('use --local-support for the metal compliance model')
            law=root/'模型/金属接触.hpp'
            swap(fn,'    void solve(){',law.read_text()+'    void solve(){')
            swap(fn,'mj_makeConstraint(m,d); inside.tune(m,d);','mj_makeConstraint(m,d); inside.tune(m,d); metal_rows();')
            swap(fn,'g,.26,0.,.0006);','g,.26,mesh.skin,.0006);')
            if forecast_um is not None:
                swap(d/'finish/surface.hpp','radius=.16,skin=.002;',f'radius=.16,skin={forecast_um*.001:.6f};')
            if slip is not None:
                mfile=root/'模型/滑动修正.hpp'
                head=mfile.read_text().replace('J35_SLIP_COUNT',str(slip))
                swap(fn,'    void solve(){',head+'    void solve(){')
                swap(fn,'        mj_step2(m,d);','        metal_slip();mj_step2(m,d);')
                V['metal_sliding']=dict(sha=sha(mfile),corrector_iterations=slip)
            V['metal_law']=dict(source=sha(law),forecast_um=forecast_um or 2,thread_N_per_mm_per_turn=80000.,seat_N_per_mm=150000.,damping_ratio=.35)
        if base.nq==24:
            swap(fn,'            else if(f>=0){','            else if(f>=0&&(x==sys.shell||y==sys.shell)){type=OTHER;row.unknown++;}\n            else if(f>=0){')
        swap(fn,'        loaded=__builtin_popcountll(ids[0])+__builtin_popcountll(ids[1]);','''        // Pure reporting. The spin joint is clockwise in the original ring frame.
        const V3 arot=map3(socket_inv.r,map3(ring.r,{0.,0.,1.}));
        row.group[PAWL].moment=plus(row.group[PAWL].moment,scale(inside.face_sliding_moment(d),arot));
        loaded=__builtin_popcountll(ids[0])+__builtin_popcountll(ids[1]);''')
        fn=d/'finish/early.cpp'
        swap(fn,'body.apply({17.5*std::cos(a),17.5*std::sin(a),0.})[2]+14.60499966','body.apply({19.335*std::cos(a),19.335*std::sin(a),article::shoulder})[2]')
        # The archive renderer consumes a second set of visual meshes. It must never
        # quietly render the old M2 nut or its 14.605-mm contact proxy.
        if (d/'replay/real.npz').is_file():
            with np.load(d/'data/surfaces.npz',allow_pickle=False)as u:
                p={a+b:u[a+'_'+b]for a in ('core','nut','socket','band')for b in ('v','f')}
            np.savez_compressed(d/'replay/real.npz',**p)
        # Keep the full-pair pass/fail checks. An unpinned assembly gets a
        # distinct mechanical-only report and can never qualify as electrical.
        if not material.npairs:
            f=d/'finish/evaluate.py'
            swap(f,'last.min_pins==128','last.min_pins==0')
            swap(f,'pins_and_threads_retained=secured','unpinned_mechanical_retention=secured')
            if (d/'summary.py').exists():
                note=d/'summary.py'
                text=note.read_text()
                if 'ans=[f"# {LABEL[code]}",' in text:
                    text=text.replace('    if \'hold\' in r:', '    ans.insert(1,"**此项仅评机械保持。插头无针，带线载荷是对照用的外部等效牵引。**")\n    if \'hold\' in r:',1)
                    note.write_text(text)
            V['result_scope']='mechanical-only (no plug pins), original full-assembly score inapplicable'
        else:V['result_scope']='full 128-pair controller evaluation'
        from 观测 import meter
        meter(d)
        if base.nq==24:
            from 几何编号 import install as install_geometry_indices
            install_geometry_indices(d)
            V['geometry_indices']=dict(slots='loaded model ngeom',source=sha(root/'几何编号.py'))
        outputs=sources(d)
        V['diff']={k:dict(source=inp.get(k),output=v)for k,v in outputs.items() if inp.get(k)!=v}
        V['control_unchanged']=all(outputs[k]==v for k,v in inp.items()if k.startswith(('control/','challenge/','branch/')))
        assert V['control_unchanged']
        (d/'model_provenance.json').write_text(json.dumps(V,indent=2,ensure_ascii=False))
        d.rename(dest)
    print(variant,json.dumps(V['solver']),'grip',V['grip_parts'],'thread',V['thread']['indexed'],flush=True)
    return V
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--model',choices=['TE','A','B','C'],default='TE')
    p.add_argument('--step',choices=[1.,.5,.25],type=float,default=.5)
    p.add_argument('--materials',type=Path,help='Optional material sensitivities, JSON. Default uses the published reference case.')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--single',action='store_true',help='Reproduce the first interface without tangential history or J599 valley reaction.')
    mode.add_argument('--both',action='store_true',help='Earlier J599 two-flank trial without tangential history.')
    mode.add_argument('--fine',action='store_true',help='J599 only. Two flanks with reduced numerical slip at rest.')
    mode.add_argument('--elastic',action='store_true',help='Default: carry bounded tangential deformation at the retaining mechanism and thrust faces.')
    p.add_argument('--local-support',action='store_true',help='Keep a certified vertex/edge witness for each missing turn where one exists.')
    version=p.add_mutually_exclusive_group()
    version.add_argument('--sample',action='store_true',help='J599 only. Use the S3 sample profile with three equivalent events per turn.')
    version.add_argument('--r2',action='store_true',help='Use the archived J599 68-period hypothesis, only for comparison.')
    p.add_argument('--foundation',action='store_true',help='Use the implicit thread and shoulder spring law with --local-support.')
    p.add_argument('--forecast-um',type=int,choices=[2,20,80],help='Positive-gap candidate distance in micrometres. The force reference stays at zero gap.')
    p.add_argument('--incident',action='store_true',help='Compliant metal contact with adjacent-sector mesh feature checks.')
    p.add_argument('--slip',type=int,choices=[0,1,2,4,8,16,32,64],help='Use incident supports and the De Saxce normal correction. Zero means previous step velocity only.')
    p.add_argument('--legacy-metal',action='store_true',help='Historical numerical-relaxation thread contacts, for comparisons only.')
    opts=p.parse_args()
    if opts.model=='TE' and (opts.sample or opts.r2):p.error('keep the TE-specific retention model')
    profile=opts.model!='TE' and not opts.r2 and (opts.sample or not (opts.both or opts.fine or opts.single))
    print('J599 S3'if profile else 'TE M3.1' if opts.model=='TE' else 'J599 R2 comparison',flush=True)
    if opts.model=='TE' and (opts.both or opts.fine):p.error('TE has two rows of blades. Use --single or --elastic.')
    prepare(opts.source,opts.destination,opts.model,opts.step,read(opts.materials)if opts.materials else None,opts.both,opts.fine,not (opts.both or opts.single or opts.fine),opts.local_support,profile,opts.foundation,opts.forecast_um,opts.incident,opts.slip,opts.legacy_metal)
