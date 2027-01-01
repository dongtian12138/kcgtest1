"""Optional import from an intact J599-R2 tree. The small extracted warm
starts and mesh logs travel with this folder. Re-use those when R2 is absent.
"""
from 材料参数 import *
import sys
def from_tree(source):
    fem=source/'构建/FEM'
    levels=json.loads((source/'验证/力学/密封回线检查.json').read_text())
    dump(root/'输入/胶唇旧网格.json',[i for i in levels if 'unloading'in i])
    for v,j in [('empty',225),('socket',215),('populated',170)]:
        f=fem/('lip_'+v+'10_n400')
        z=np.load(f/'return.npz',allow_pickle=False)
        # A/B unloading fields archived once every five steps. Restart two
        # intervening B steps; always use the recorded pose, never back-fit.
        hist=z['coords']
        stride=400//(len(hist)-1)
        k=j//stride
        seq=json.loads((f/'unload.json').read_text())
        full=np.array([[r['D_mm'],r['force_N'],r['energy_Nmm']]for r in seq])
        np.savez_compressed(root/('输入/唇口_'+v+'.npz'),index=j,x=hist[k],curve=full)
if __name__=='__main__':from_tree(Path(sys.argv[1]))
