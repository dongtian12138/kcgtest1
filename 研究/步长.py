"""Time discretization audit. No change to the production model or its score."""
from 起点 import *
import numpy as np
from scipy.linalg import expm
def literal(a):
    return '{'+','.join(literal(i) for i in a)+'}' if np.ndim(a) else '%.16g'%a
def maps(hz):
    # Same 4th-order analog network as the K transducer. Units ms.
    A=np.zeros((6,6))
    w=1/(4700*np.sqrt(33e-9*22e-9))/1000
    A[0,0]=-1/(350*10e-9*1000);A[0,4]=-A[0,0]
    A[1,2]=w;A[2,:3]=[w,-w,-2/(4700*33e-9)/1000]
    A[3,1]=100;A[3,3]=-100;A[5,3]=1
    M=np.array([expm(A*k/(25*hz*.001)) for k in range(26)])
    assert np.allclose(M[10]@M[15],M[25])
    assert np.allclose(M[25]@np.array([1,1,0,1,1,0]),[1,1,0,1,1,1000/hz])
    return M
def finer(mult):
    assert mult in (2,4)
    freq=7680*mult
    D=T/'策略'/('加密'+str(mult))
    code=read(W/'结果/参考版本.json')['文件']
    ref=literal(np.array([maps(1920),maps(7680)]))
    assert ref in (SRC/'physics/kit_constants.hpp').read_text()
    M=maps(freq)
    assert np.allclose(np.linalg.matrix_power(M[25],mult),maps(7680)[25],rtol=1e-10,atol=1e-13)
    assert freq%40==0
    def subst(t,a,b):
        if t.count(a)!=1:raise RuntimeError(a)
        return t.replace(a,b)
    bridge='physics/root_bridge.hpp';station='finish/station.hpp'
    r=(SRC/bridge).read_text()
    r=subst(r,'if(hz!=7680 && hz!=1920)',f'if(hz!={freq})')
    r=subst(r,'const auto& P=kit::filter_map[hz==7680][take/40];',
               'static constexpr double refined[26][6][6]='+literal(M)+';\n            const auto& P=refined[take/40];')
    q=(SRC/station).read_text()
    q=subst(q,'expect(action);expect(p.sys.hz);','expect(action);expect(loading?7680:p.sys.hz);')
    q=subst(q,'        stream.close();',f'''        if(loading){{
            if(p.sys.hz!={freq})throw std::runtime_error("audit rate");
            seq.step*={mult};
            daq.phase*={mult};
        }}
        stream.close();''')
    for name,h in code.items():
        src=SRC/name;dst=D/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if name in (bridge,station):
            data=r if name==bridge else q
            if not dst.exists():dst.write_text(data)
            assert dst.read_text()==data
        else:
            if not dst.exists():os.link(src,dst)
            assert sha(dst)==h
    (D/'bin').mkdir(exist_ok=True)
    for b in (SRC/'bin').glob('hand-*.bvh'):
        if not (D/'bin'/b.name).exists():os.link(b,D/'bin'/b.name)
    for name in ['finish/continuous.cpp','control/load_guard.hpp','finish/plant.hpp','finish/evaluate.py']:
        assert sha(D/name)==sha(SRC/name)
    print('采集矩阵与原系数逐项一致。仅加密接续后时步。',freq)
    subprocess.run([sys.executable,'-B',L/'工具/构建.py','continuous',D],check=True)
if __name__=='__main__':
    for i in sys.argv[1:]:finer(int(i))
