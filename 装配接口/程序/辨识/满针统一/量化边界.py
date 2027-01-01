"""Evaluate tactile decision sensitivity, not an assembly Monte Carlo.
Half a linear increment on each of two readings gives one increment
in the difference. No changes to logged commands or to the simulator.
"""
from 进度 import *
from 接触扇区 import get
def compare(v,t,d,idx):
    p,g,o=paths(v,t);q=float(read(p/'start/start.json')['case']['quant'])
    if d is None:
        file=p/'finish/trajectory.csv.datum';doc=o/'整程.json'
    else:
        file=D/v/d/'记录/trace.csv.datum';doc=O/v/(d+'.json')
    if not doc.exists():return []
    moves=[]
    for r in lines(file):
        j=int(r['index'])+3
        if j not in idx or r['success']!='1' or int(r['attempt'])<2:continue
        x=float(r['reference'])-float(r['observed']);y=x-float(r['delta'])
        prior=min(x,y)-(14.605-7.85)
        def flip(gain):
            return bool(prior-q<gain<=prior+q)
        moves.append(dict(v=v,t=t,j=j,axis_step_mm=q,now_mm=x,previous_mm=y,
            reserve_mm=prior,two_marks=prior>=0.,near_quantum=flip(0.),conservative=prior>=q,
            near_conservative_boundary=flip(q),ledger=sha(file),case_record=sha(doc),official=d is None))
    return moves
def run():
    a=[]
    for args in [('P62','C_L01',None,(178,193)),('P62','C_L03',None,(178,193)),
                 ('P62','C_L13',None,(208,223,238,253,268)),
                 ('P55','C_L05','同抓/seal_mode/phase_grid/C_L05_179_213',(193,208)),
                 ('P59','C_L17','同抓/seal_mode/full_sector/C_L17_179_213',(193,208)),
                 ('P59','C_L17','同抓/seal_mode+full_sector/phase_grid/C_L17_209_228',(223,)),
                 ('P60','C_L09','试段/phase_grid/C_L09_178_228',(193,208)),
                 ('P57','C_L13','试段/indexed_seal/C_L13_208_243',(223,238))]:
        a.extend(compare(*args))
    out=O/'视觉落指'
    write(out/'口沿量化.json',dict(method=sha(Path(__file__)),base=14.605-7.85,scored=False,
        limits='Only axial rounding in a pair of tactile depth differences. No grip deflection, angular error, delayed sampling or model uncertainty covered.',
        samples=a))
    with (out/'口沿量化.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('版本 工况 来源 动作 上次口沿进给_mm 本次口沿进给_mm 较小值减标称线_mm 轴向一格_mm 达线 两次舍入可能跨线 加一格后达线'.split())
        for r in a:
            w.writerow([r['v'],r['t'],'托盘'if r['official']else '已存动作',r['j'],*[round(r[q],6)for q in ('previous_mm','now_mm','reserve_mm','axis_step_mm')],
                int(r['two_marks']),int(r['near_quantum']),int(r['conservative'])])
    print('samples',len(a),'within one tick',[(r['t'],r['j'],round(r['reserve_mm'],4))for r in a if r['near_quantum']])
if __name__=='__main__':assert __debug__;run()
