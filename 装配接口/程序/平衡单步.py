"""Clone one pre-solve state in the reference solver and retry the same
step with the production projection or with native solver settings only.
Neither this output nor its continuation is an assembly grade.
"""
import argparse,os,csv,json,hashlib,sys,tempfile
from pathlib import Path
import numpy as np,mujoco as mj,subprocess as sp
from 峰段复核 import run,read,digest
from 平衡矩阵 import matrix_test
base=Path(__file__).resolve().parents[1]
witness=base/'程序/对照/平衡单步.hpp'
kernel=base/'模型/步末平衡.hpp'
def compile_step(build,tmp):
    src=build/'finish';text=(src/'plant.hpp').read_text()
    deployed='#define J35_FINAL_BALANCE' in text
    a='    void solve(){'
    b='metal_slip();'+('balanced_step();' if deployed else 'mj_step2(m,d);')
    assert text.count(a)==text.count(b)==1
    if deployed:assert kernel.read_text().strip()in text
    plugin=('' if deployed else kernel.read_text())+witness.read_text()
    (tmp/'plant.hpp').write_text(text.replace(b,'check_projection();'+b).replace(a,plugin+'\n'+a))
    (tmp/'test.cpp').write_text((src/'continuous.cpp').read_text())
    sdk=Path(mj.__file__).resolve().parent;so=tmp/'test.so'
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off',
            '-I'+str(sdk/'include'),*['-I'+str(build/q)for q in ['finish','physics','control']],
            str(tmp/'test.cpp'),str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(so)],check=True)
    return so
def scan(model,trial,index,dest):
    name=trial.name;f=trial/'finish';v=read(model/'model_provenance.json')
    assert 'guide_envelope'in v
    deployed='force_balance'in v
    assert read(trial/'input.json')['source']['finish/plant.hpp']==digest(model/'finish/plant.hpp')==v['diff']['finish/plant.hpp']['output']
    folder=trial.with_name(name+'-meter')
    def arr(path,n):
        assert path.stat().st_size%(8*n)==0
        return np.memmap(path,'<f8','r').reshape(-1,n)
    raw=arr(folder/'pressure.f64',12);load=arr(folder/'2.f64',22)
    m=read(folder/'summary.json')
    assert len(raw)==len(load)==m['stages']['finish']['steps']
    assert digest(folder/'2.f64')==m['stages']['finish']['file_sha256']
    assert digest(trial/'result.json')==m['evidence_sha']
    if index is None:index=int(raw[:,2].argmax())
    assert 0<=index<len(raw)
    with (f/'trajectory.csv.forces').open()as fp: actions=[x for x in csv.DictReader(fp)if int(x['index'])>=0]
    time=raw[index,0];end=next(int(x['index'])for x in actions if float(x['t1'])+1.e-7>=time)
    key=max([0]+[int(p.name.split('_')[-1])for p in f.glob('trajectory.csv.at_*')if int(p.name.split('_')[-1])<=end])
    print(name,index,time,key,end,flush=True)
    os.environ.update(PROJECT_TIME=str(time),J35_REPLAY_END=str(end));os.environ.pop('J35_WINDOW_THREAD',None)
    with tempfile.TemporaryDirectory()as work:
        tmp=Path(work);lib=compile_step(model,tmp)
        # The digital finger meter uses a process-level stream. Run in its
        # own process so every final partial page is flushed before comparison.
        sp.run([sys.executable,'-Bu',str(base/'程序/短窗复核.py'),'--internal',
                str(model),str(trial),str(tmp),str(key),'4',str(lib)],cwd=model,check=True)
        z=read(tmp/'run.json');assert not z['warnings']
        for g,x in [('2.f64',load),('pressure.f64',raw)]:
            a=arr(tmp/g,x.shape[1]);i=int(np.searchsorted(x[:,0],a[0,0]))
            assert np.array_equal(x[i:i+len(a)],a) and i<=index<i+len(a)
        mats={k:np.fromfile(tmp/(k+'.bin'),dtype='<f8')for k in ('before','after')}
        payload=(tmp/'compare.csv').read_bytes()
        with (tmp/'compare.csv').open()as fp: data=list(csv.DictReader(fp))
    summary=[];expected=None
    for polish in (0,1):
        for method in range(9):
            e=[x for x in data if int(x['method'])==method and int(x['polished'])==polish]
            assert e and all(float(x['t_s'])==time for x in e)
            if expected is None:expected=[(x['idx'],x['group'],x['before_mm'],x['pre_speed'])for x in e]
            assert [(x['idx'],x['group'],x['before_mm'],x['pre_speed'])for x in e]==expected
            def vals(k):return np.array([float(x[k])for x in e])
            F=vals('actual_force_N');g=vals('post_gap_um');open_=(g>0.)&(F>1.e-8)
            d=dict(polished=bool(polish),method=method,iterations=int(e[0]['iterations']),tolerance=float(e[0]['tolerance']),
                  warmstart=bool(int(e[0]['warmstart'])),force_N=float(F.sum()),L1_N=float(abs(F-vals('expected_N')).sum()),
                  kernel_change_N=float(vals('vector_error_N').sum()),velocity_L1_mm_s=float(abs(vals('post_speed')-vals('Jqacc_speed')).sum()),
                  largest_gap_um=float(g[open_].max(initial=0)),force_across_gap_N=float(F[open_].sum()),
                  positive_work_J=float(vals('positive_work_J').sum()),cone_excess_N=float(vals('cone_over_N').max(initial=0)))
            if bool(polish)==deployed and not method:
                assert np.allclose([d['force_N'],d['L1_N'],d['force_across_gap_N'],d['largest_gap_um']*.001],
                                   raw[index,1:5],rtol=1.e-12,atol=1.e-10)
            summary.append(d)
    report=dict(trial=name,step=index,clock_Hz=7680,t_s=float(time),model=digest(model/'model_provenance.json'),
        source=digest(kernel),comparison=digest(witness),snap_start=key,through_action=end,reproduced_steps=len(a),
        original_load_sha=digest(folder/'2.f64'),original_pressure_sha=digest(folder/'pressure.f64'),
        checkpoint=digest(f/f'trajectory.csv.at_{key}' if key else trial/'start/carry.npz'),data_sha=hashlib.sha256(payload).hexdigest(),
        original_output_equal=True,configurations=summary)
    if deployed:report['polished_in_original']=True
    dest.mkdir(exist_ok=True,parents=True);label=name+'_'+str(index)
    packed=dest/(label+'.npz')
    np.savez_compressed(packed,**mats)
    report['matrix_sha']=digest(packed)
    # Keep the unverified numeric witness in the requested output if
    # the independent calculation rejects it, with no passing assertion.
    (dest/(label+'.csv')).write_bytes(payload)
    (dest/(label+'.pending')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    report['momentum']=matrix_test(packed,report)
    (dest/(label+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (dest/(label+'.pending')).unlink()
    for h in [summary[0],summary[9]]:print(h['polished'],h['L1_N'],h['force_across_gap_N'])
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference_model',type=Path);p.add_argument('trial',type=Path)
    p.add_argument('--step',type=int);p.add_argument('--out',type=Path,default=base/'验证/平衡/单步')
    o=p.parse_args();scan(o.reference_model.resolve(),o.trial.resolve(),o.step,o.out)
