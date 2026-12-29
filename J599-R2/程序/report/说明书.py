from 曲线 import *
from 截面 import band,tooth,hole
import sys
def table(rows):
    return ''.join('<tr>'+''.join('<td>'+str(s)+'</td>'for s in r)+'</tr>' for r in rows)
def make(level,clevel=10):
    T=Path(__file__).with_name('版式.html').read_text()
    def put(k,v):
        nonlocal T
        v=str(v);assert '@@'+k+'@@' in T
        T=T.replace('@@'+k+'@@',v)
    li=[f'lip_{q}{level}_n{40*level}'for q in ('empty','socket')]
    main(li);band();tooth()
    for i,k in enumerate(li):hole(k,bool(i))
    mt=base/'验证/力学';out=base/'构建/图表'
    a=[];err=[]
    for i,k in enumerate(li):
        f=base/'构建/FEM'/k
        def force(file):
            d=json.loads(file.read_text())
            return np.array([r['D_mm']for r in d]),np.array([r['force_N']for r in d])
        x,u=force(f/'curve.json');y,v=force(f/'unload.json')
        work=np.trapz(u,x)+np.trapz(v,y)
        prior=f.parent/('lip_'+('socket'if i else 'empty')+str(level-1)+'_n'+str(40*(level-1)))
        _,z=force(prior/'curve.json')
        err.append(abs(u[-1]/z[-1]-1)*100)
        a.append([['A　空孔','B　装孔'][i],*[f'{q:.3f} N' for q in (u.max(),u[-1],v.min())],f'{work:.3f} N·mm'])
    put('SEALTAB',table(a))
    put('SEALNOTE',f'末两级网格的到位反力相对变化约为 A 版 {err[0]:.1f}%、B 版 {err[1]:.1f}%。孔口细节和材料会改变反力。整圈试算按 128 孔对中且同时受压计算，未实测的孔高散差可能使峰值分散。')
    prof=vals('验证/力学/满针力表复核.json')['profile']
    put('PINROW',table([['一对 22D',f"{prof['D_first_leaf_sample_mm']:.3f} mm",f"{prof['max_axial_push_N']:.3f} N",f"{prof['sliding_N']:.3f} N"],
         ['128 对同轴同步','同一插深',f"{prof['max_128_at_equal_pose_N']:.2f} N",f"{prof['sliding_128_N']:.2f} N"]]))
    cr=vals('构建/FEM/lip_populated'+str(clevel)+'_n'+str(40*clevel)+'/curve.json')
    last=cr[-1];peak=max(cr,key=lambda r:r['force_N'])
    put('PINLIP',f"剪切模量按 1 MPa 试算，C 版单个胶唇在 {peak['D_mm']:.3f} mm 处约为 {peak['force_N']:.3f} N，到位时约 {last['force_N']:.3f} N。按几何体积计算，128 根插针令含螺套的插头从 52.14 g 增至 61.41 g。")
    cam=list(csv.DictReader((mt/'方向性/齿形替换.csv').open(encoding='utf-8-sig')))
    rows=[]
    for tag,nm in [('flat','平端面'),('symmetric','对称齿坡'),('default','参考构型'),('reverse','对调齿坡')]:
        x=[row for row in cam if row['case']==tag]
        assert [t['direction']for t in x]==['tighten','loosen']
        if tag=='default':ratio=float(x[1]['p95_p05_Nmm'])/float(x[0]['p95_p05_Nmm'])
        rows.append([nm,*[f"{float(r[k])*.001:.3f}"for k in ['p95_p05_Nmm','max_Nmm']for r in x]])
    put('CAMTAB',table(rows));put('RATIO',f'参考齿形下，旋松波动约为旋紧的 {ratio:.2f} 倍。将缓坡与陡坡调转后，较大的波动出现在旋紧方向。')
    rng=vals('验证/力学/方向性/范围汇总.json')
    put('RANGE',f"改变齿数、预压、摩擦和驱动参数，{rng['pairs']} 对试算中 {rng['larger_reverse_p95_p05']} 对的旋松波动较大，倍率中位数为 {rng['ratio_p95_p05_min_p05_median_p95_max'][2]:.2f}。该范围不代表产品分布。")
    trials=list(csv.DictReader((mt/'整圈/时间加密.csv').open(encoding='utf-8-sig')))
    full=[]
    for v in trials:
        if int(v['Hz'])!=1024000:continue
        full.append([{'empty':'A　空孔','socket':'B　装孔','populated':'C　满针'}[v['version']],f"{float(v['first_shoulder_s']):.3f} s",f"{float(v['held_min_N']):.1f} N",f"{float(v['max_setback_mm']):.3f} mm",f"{float(v['time_s']):.3f} s"])
    put('TRIALTAB',table(full))
    hand=vals('验证/手指/复核.json')
    put('HANDTAB',table([[q['case'].split('_')[0]+(' · 边缘'if '_edge'in q['case']else' · 局部'if '_local'in q['case']else' · 全周'),f"{q['n']:,}",f"{q['deepest_mm']:.3f}",f"{q['min_tip_z_mm']:.3f}"]for q in hand['conditions']]))
    x=vals('模型/力学/washer.json')
    put('WAVE',f"按模型台阶支承初始压紧力约 {x['nominal_preload_N']:.2f} N，预压及材料均未实测。")
    assert '@@'not in T
    (out/'说明书.html').write_text(T)
if __name__=='__main__':make(int(sys.argv[1])if len(sys.argv)>1 else 10,int(sys.argv[2])if len(sys.argv)>2 else 10)
