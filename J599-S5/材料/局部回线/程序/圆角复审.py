"""Verify the isolated rounded-ledge release using the original unaccelerated tangent."""
from 材料参数 import *
import shutil
os.environ['LIP_REFERENCE']='1'
from 轴对称 import Solid,closest
from 反肩小圆角 import round_edge
folder=root/'反肩圆角'
def evaluate():
    target=folder/'最低点节点.npz';source=build/'A_R010_worst.npz'
    if source.exists():shutil.copyfile(source,target)
    f=np.load(target,allow_pickle=False)
    x=f['x'];D=float(f['D'])
    z=Solid('lip',10,kp=12000.,beta=.25,vol_log=True,socket_metal=False)
    round_edge(z)
    e,g,H,stat=z.eval(x,D)
    Y=z.T@x
    dep,n,_=closest(Y,z.cut,z.inside,D)
    normal=z.kp*z.cw*dep
    fz=normal*n[:,1]
    N=B['count'];use=normal>0
    initial=np.load(data/'L10_empty.npz',allow_pickle=False)
    d=initial['up'][:,0]
    q=np.load(folder/'平衡样本.npz',allow_pickle=False)
    up,down=q['up'],q['down']
    assert np.allclose(d,up[:,0])and np.allclose(d,down[:,0])
    i=down[:,1].argmin();o=initial['down'][:,1].argmin()
    assert abs(D-d[i])<1.e-9 and abs(fz.sum()-down[i,1])<1.e-6
    assert min(normal)>=0. and np.max(abs(g[z.free]))<1.e-6
    assert abs(e-down[i,2])<1.e-8
    h=1.e-7
    gradient=(z.eval(x,D+h,False)[0]-z.eval(x,D-h,False)[0])/(2*h)
    pressure_balance=float(abs(gradient-fz.sum())*N)
    np.savetxt(folder/'最低点接触.csv',np.c_[Y[use],dep[use],n[use],normal[use],fz[use]],comments='',delimiter=',',
         header='r_mm,z_mm,radial_or_normal_penetration_mm,nr,nz,normal_one_lip_N,axial_one_lip_N',fmt='%.13g')
    chain=dict(map(tuple,z.boundary));seq=[next(iter(chain))]
    while chain[seq[-1]]!=seq[0]:seq.append(chain[seq[-1]])
    assert len(seq)==len(chain)
    np.savetxt(folder/'最低点形变.csv',np.c_[z.x[seq],x[seq]],header='free_r_mm,free_s_mm,loaded_r_mm,loaded_s_mm',
               comments='',delimiter=',',fmt='%.13g')
    def row(a):
        v=a['up'][:,1];q=a['down'][:,1]
        return dict(loading_peak_N=float(max(v)*N),shoulder_N=float(v[-1]*N),min_return_N=float(min(q)*N),
                    min_return_depth_mm=float(d[q.argmin()]),at_old_min_depth_N=float(q[o]*N),
                    during_approach_D1481548_N=float(v[np.argmin(abs(d-14.81548))]*N),
                    loading_work_Nmm=float(trapz(v,d)*N),signed_unloading_work_Nmm=float(-trapz(q,d)*N),
                    cycle_work_Nmm=float(trapz(v-q,d)*N))
    a,b=row(initial),row(q)
    j=int(np.argmax(abs(up[:,1]-initial['up'][:,1])))
    k=int(np.argmax(abs(down[:,1]-initial['down'][:,1])))
    meta=dict(sharp=a,rounded=b,reference_D_mm=float(d[o]),peak_decomposition_N=dict(
       positive=float(fz[fz>0].sum()*N),negative=float(fz[fz<0].sum()*N),signed=float(fz.sum()*N)),
       reaction_stations_positive=int(sum(fz>1.e-8)),reaction_stations_negative=int(sum(fz< -1.e-8)),
       force_gradient_error_N=pressure_balance,tangent_residual_N=float(max(abs(g[z.free]))),
       min_local_J=float(stat['min_J']),max_local_J=float(stat['max_J']),
       largest_difference_on_loading_N=float(abs(up[j,1]-initial['up'][j,1])*N),loading_difference_D_mm=float(d[j]),
       largest_difference_on_return_N=float(abs(down[k,1]-initial['down'][k,1])*N),return_difference_D_mm=float(d[k]))
    dump(folder/'反力复审.json',meta)
    print(meta)
    def line(label,item,unit):
        return '| '+label+' | %.4f | %.4f | %+.4f | %s |'%(a[item],b[item],b[item]-a[item],unit)
    md=['# 插座前板后缘半径的同起点对照','',
        'A 版，128 个相同空孔单元，G = 1 MPa。对照仅将插座喉孔后缘由尖角改为 0.010 mm 四分之一圆角。沿圆弧用 32 条弦段，最大弦高误差约 0.003 μm。两个几何在同一加载场恢复，之后的力均由接触平衡决定。','',
        '前 269 个加载点共用归档解，变形边界尚未触及新圆角。D = 14.75978175 mm 起在新几何中重新求解，该点与新圆角仍有约 0.028 mm 轴向净空。随后压至 15.0114 mm，沿同一历史逐点退回 14.2431 mm。插深步长 0.00192075 mm，未重跑整机。','',
        '| 量 | 尖角 | 圆角 | 圆角减尖角 | 单位 |','|---|---:|---:|---:|---|',
        line('首次压入峰值','loading_peak_N','N'),line('D≈14.81548 时的加载反力','during_approach_D1481548_N','N'),
        line('抵肩时反力','shoulder_N','N'),line('最低卸载反力','min_return_N','N'),line('最低点所在插深','min_return_depth_mm','mm'),
        line('原最低点 D≈14.57923 的卸载反力','at_old_min_depth_N','N'),line('压入功','loading_work_Nmm','N·mm'),
        line('退出有符号功','signed_unloading_work_Nmm','N·mm'),line('循环净输入功','cycle_work_Nmm','N·mm'),'',
        '两次压入的最大合力差为 %.3f N，出现在 D = %.5f mm。两次退出的最大合力差为 %.3f N，出现在 D = %.5f mm。'%(meta['largest_difference_on_loading_N'],d[j],meta['largest_difference_on_return_N'],d[k]),'',
        '另有定深换形的局部稳定性试验。把尖角模型在 D≈14.57923 mm 的旧卸载形态直接放到新圆角内，重新平衡得到 +37.45 N。上表取连续经过抵肩的退出路径。二者起点和变形历史不同，不应互相代用。','',
        '样件的实际后肩尺寸、过渡圆角和胶料仍未测得。该差异足以要求保留几何敏感性，也说明不宜直接把任一计算峰值当成实物标定输入。继续保留原始主表。','',
        '见 [逐步曲线](尖角与圆角.csv)、[分项力复核](反力复审.json)、[圆角最低点截面](最低点形变.csv) 和 [接触压力](最低点接触.csv)。']
    (folder/'说明.md').write_text(('\n'.join(md)+'\n'))
if __name__=='__main__':evaluate()
