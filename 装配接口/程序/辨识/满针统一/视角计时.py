"""Wall time for planning on saved encoder packets. Reproduce all
shadow decisions. The warmup contains no episode observations. Rendering
a simulated depth image is not part of the placement calculation.
"""
from 图像独立回读 import *
def check():
    v='P60';m=cmodel('P64')
    sys.path[:0]=[str(m/'finish'),str(m)]
    from 光学接口 import planner
    from twin import proof
    from twin.camera import robot_arm,digits
    cfg=read(m/'model_provenance.json')
    assert cfg['target']!='TE'
    profile=(30.31,15.0114,19.335,-20.07,True)
    proof.model();robot_arm();digits()
    # Only synthetic encoded home angles before the first exposure.
    p=paths(v,'C_L09')[0];ref=img(p/'pickup/depth.npz','fixture')
    choose=planner(ref,profile);z=proof.encode(proof.model().qpos0[:21])
    mark=time.perf_counter();choose(z,0.);startup=time.perf_counter()-mark
    checked=[]
    for root in sorted((D/v/'同抓').glob('*/*/C_L09_*/记录/camera/view_plan.jsonl')):
        if not (root.parents[1]/'receipt.json').is_file():continue
        for s in root.read_text().splitlines():
            opt=json.loads(s)
            if 'opposite'not in opt:continue
            result=[opt[k]for k in ('selection','stay','mid','opposite')]
            enc=np.asarray(opt['encoded']);angle=opt['change_rad'];cost=[];proc=[]
            for n in range(8):
                t=time.perf_counter();tc=time.process_time()
                a=choose(enc,angle)
                proc.append(time.process_time()-tc);cost.append(time.perf_counter()-t)
                assert json.loads(json.dumps(a))==result and np.array_equal(enc,opt['encoded'])
            print(root.parents[3].name,opt['action'],np.round([opt['cost_s'],np.median(cost),max(cost),max(proc)],4))
            checked.append(dict(pilot=root.relative_to(D).as_posix(),source=sha(root),selection=opt['selection'],views=result[1:],
                action=opt['action'],recorded_s=opt['cost_s'],repeated_elapsed_s=cost,repeated_cpu_s=proc))
    assert checked and all(z['selection'] in (0,1,2)for z in checked)
    write(O/v/'张手观测/选位计算.json',dict(program=sha(m/'finish/光学接口.py'),script=sha(Path(__file__)),
        startup_s=startup,records=checked,budget_s=.25,outside=sum(t>.25 for z in checked for t in z['repeated_elapsed_s']),
        evaluation_only=True,used_future_observations=False))
    print('startup',round(startup,4),'repeats',len(checked)*8)
if __name__=='__main__':assert __debug__;check()
