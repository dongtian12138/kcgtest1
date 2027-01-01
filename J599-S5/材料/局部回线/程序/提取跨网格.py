"""Bundle outer-mesh and larger-increment paths as controls. Never train on these."""
from 材料参数 import *
def store(source):
    import shutil
    for k in ('唇口压力','唇口形变'):
        for v in ('empty','socket'):
            fn='%s_%s.csv'%(k,v)
            shutil.copyfile(source/'验证'/fn,data/fn)
    dump(data/'胶唇反力分解.json',json.loads((source/'验证/胶唇反力分解.json').read_text())[:2])
    bank={};meta=[]
    folder=source/'验证/局部回线'
    for p in sorted(folder.glob('L*.json')):
        q=json.loads(p.read_text())
        t=q['target_mm']
        if t not in (14.83,14.85,14.88,14.90,14.96,14.98,15.0114):continue
        v=q['variant'];level=q['mesh'];step=q['stride']
        up=np.load(source/('输入/局部回线/L%d_%s.npz'%(level,v)))['up']
        x=np.load(p.with_suffix('.npz'))
        row=x['v'][::-1];ids=x['status'][::-1,0].astype(int)
        assert np.allclose(row[:,0],up[ids,0])
        bank[p.stem]=np.c_[row[:,0],up[ids,1],row[:,1],row[:,2]]
        meta.append(dict(key=p.stem,variant=v,target_mm=t,mesh=level,stride=step))
    for v in ['empty','socket']:
        x=np.load(source/('输入/局部回线/L8_'+v+'.npz'))
        up=x['up'];down=x['down'];key='L8_full_'+v
        bank[key]=np.c_[up[:,0],up[:,1],down[:,1],down[:,2]]
        meta.append(dict(key=key,variant=v,target_mm=15.0114,mesh=8,stride=1))
    np.savez_compressed(data/'异网格对照.npz',**bank)
    dump(data/'异网格对照.json',meta)
if __name__=='__main__':store(Path(sys.argv[1]) if len(sys.argv)>1 else root.parent)
