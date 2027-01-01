"""Check experiment identities and which curves were held out before fitting."""
from 生成接触 import *
def verify():
    plan=json.loads((data/'试验组.json').read_text())
    checked=[];lips={}
    for variant,d,k in plan:
        registry=json.loads((data/('L10_'+variant+'.json')).read_text())
        q=next(i for i in registry if i['target_mm']==d)
        stem='%s_i%03d_'%(variant,q['index'])+('half'if k==.5 else 'k%d'%k)
        info=read(result/(stem+'.json'))
        raw=np.load(samples/(stem+'.npz'))
        x=raw['v'];steps=raw['diag']
        assert len(x)==len(steps)
        assert x[0,0]==q['turn_D_mm'] and abs(x[-1,0]-14.2431)<1.e-10
        assert np.all(np.diff(x[:,0])<0.) and np.isfinite(x).all()
        assert info['role']==q['role'] and info['variant']==variant and info['step_stride']==k
        assert min(x[:,3])>0. and max(x[:,5])<5.e-7 and max(x[:,6])<1.e-5
        assert int(np.sum(steps[:,1]>=0))==info['FE_rows_solved']
        assert -1 not in steps[:info['FE_rows_solved'],1]
        checked.append(dict(case=stem,variant=variant,d=d,role=q['role'],stride=k,solved=info['FE_rows_solved'],
                    common=info['lower_equilibrium_rows_reused'],min_J=info['min_J'],peak_overstep_um=info['max_contact_overstep_um'],
                    max_residual_N=info['max_residual_N'],max_imbalance_N=info['max_imbalance_N']))
    for variant in ('empty','socket'):
        law=Contact.open(variant)
        meta=read(result/('训练节点_'+variant+'.json'))
        loaded=read(data/('L10_'+variant+'.json'))
        knots=np.asarray([q['turn_D_mm']for q in loaded if q['role']!='leave_out'])
        assert np.array_equal(law.M[1:],np.sort(knots))
        held=[q['turn_D_mm']for q in loaded if q['role']=='leave_out']
        assert min(abs(law.M[:,None]-np.asarray(held)).ravel())>1.e-6
        assert len(meta)+1==len(law.M)
        lips[variant]=dict(training_rows=len(meta),full_shoulder_included=True,
            heldout_count=sum(r['role']=='leave_out' and r['variant']==variant and r['stride']==1 for r in checked),
            min_successive_work_change_Nmm=float(min(np.diff([r['table_work_Nmm']for r in meta]))))
    corner=read(root/'反肩圆角/圆角对照.json')
    assert corner['solved_return_rows']==401
    write(result/'试件清单.csv',checked)
    dump(result/'试件清单.json',dict(path_count=len(checked),independent_solved_states=sum(q['solved']for q in checked),
         shared_reversible_states=sum(q['common']for q in checked),variants=lips,corner_case='A_R010',
         corner_solved_states=corner['solved_loading_rows']+corner['solved_return_rows']))
    print('recorded',len(checked),'runs plus the corner control')
def read(f):return json.loads(f.read_text())
if __name__=='__main__':verify()
