"""Separate interpolation tests, geometric assumptions and increment sensitivity."""
from 材料参数 import *
import csv
def pull(file):
    with (result/file).open() as f:return list(csv.DictReader(f))
def pack(rows):
    def vec(k):return np.asarray([float(x[k])for x in rows])
    n=vec('points')
    pooled=lambda k:math.sqrt(np.average(vec(k)**2,weights=n))
    rms=vec('rms_error_N');old=vec('old_rms_N')
    W=vec('predicted_loop_Nmm')-vec('observed_loop_Nmm')
    return dict(count=len(rows),targets_mm=vec('target_mm').tolist(),matched_sample_count=int(sum(n)),
            RMS_all_samples_N=pooled('rms_error_N'),RMS_old_all_samples_N=pooled('old_rms_N'),
            RMS_min_max_by_curve_N=[float(rms.min()),float(rms.max())],RMS_below_old_count=int(sum(rms<old)),
            worst_absolute_force_N=float(max(vec('max_error_N'))),worst_absolute_at_target_mm=float(vec('target_mm')[vec('max_error_N').argmax()]),
            max_abs_integral_discrepancy_Nmm=float(max(abs(W))),mean_abs_integral_discrepancy_Nmm=float(np.mean(abs(W))),
            worst_minimum_force_error_N=float(np.max(abs(vec('predicted_min_N')-vec('observed_min_N')))))
def summarize():
    a=pull('留出试验.csv');c=pull('卸载增量与网格.csv')
    info={};lines=['# 局部换向复核读数','',
      '所有合力和功按 128 孔同深度、G = 1 MPa 折算。每条留出曲线从该次加载最深点退至离开，统计包含共同的低压段。汇总均方根误差按原始行数加权。这里对照的是有限元计算。','',
      '| 配置 | 留出曲线数 | 原开关 RMS，N | 单段缩放 RMS，N | 两段映射 RMS，N | 两段最坏绝对误差，N | 最坏回线功误差，N·mm |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for v,label in [('empty','A'),('socket','B')]:
        results={}
        for mode in ('registered','uniform'):
            tests=[x for x in a if x['variant']==v and x['scheme']==mode]
            if tests:results[mode]=pack(tests)
        if not results:continue
        info[v]=results
        r=results['registered'];u=results['uniform']
        lines.append('| %s | %d | %.2f | %.2f | %.2f | %.2f | %.2f |'%(label,r['count'],r['RMS_old_all_samples_N'],
            u['RMS_all_samples_N'],r['RMS_all_samples_N'],r['worst_absolute_force_N'],r['max_abs_integral_discrepancy_Nmm']))
    lines+=['','压入越过反肩后，胶唇释放时可能在很短的位移内改变受力方向。插值可接近回线功，却仍可能错过跳脱的准确位置。下表同时给出最强负向变化的位置差，不删除峰区。','',
       '| 配置 | 换向 M，mm | 计算最低，N | 预测最低，N | 计算功，N·mm | 预测功，N·mm | RMS，N | 最大绝对误差，N | 最强负向变化位置差，μm |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in a:
        if x['scheme']!='registered':continue
        lines.append('| %s | %.5f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |'%(
           'A'if x['variant']=='empty'else 'B',*[float(x[k])for k in ('turn_mm','observed_min_N','predicted_min_N','observed_loop_Nmm',
             'predicted_loop_Nmm','rms_error_N','max_error_N','step_location_diff_um')]))
    lines+=['','## 同一 m10 加载态改变卸载增量','',
      '| 配置 | 换向 M，mm | 增量，μm | 最低反力，N | 回线功，N·mm |',
      '|---|---:|---:|---:|---:|']
    for x in c:
        if x['mesh']!='10' or float(x['target_mm'])not in (14.90,14.98,15.0114):continue
        lines.append('| %s | %.5f | %.5f | %.2f | %.2f |'%(x['variant'],float(x['actual_turn_mm']),
           1.e3*float(x['step_mm']),float(x['retention_N']),float(x['loop_work_Nmm'])))
    lines+=['','半步加密与五倍步长用于识别数值敏感性。主表保留此前完整 m10 加载、卸载使用的 1.92075 μm 增量。未辨识反肩微小圆角、各孔高度差或动态黏弹行为。表内力峰不能当作实物扭矩指标或机构卡顿次数。','',
       '详细记录见 [独立留出](留出试验.csv)、[不同网格与步长](卸载增量与网格.csv)、[跨网格与增量预测](异网格及异增量预测.csv)、[单元外功和势能](单元外功与势能.csv)、[小倾角轴向投影](小倾角轴向投影.csv)。']
    dump(result/'拟合边界.json',info)
    (result/'读数.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':summarize()
