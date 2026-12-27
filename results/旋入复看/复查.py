"""逐幅复算最后换抓前的相机建议。只需 NumPy。无采样位置也不自动补值。"""
from pathlib import Path
import csv, math
import numpy as np
from axial_optics import cap


def require(ok,message):
    if not ok:
        raise ValueError(message)


def replay(where):
    rows=[]
    with (where/'camera_motion.csv').open(encoding='utf8') as f:
        rows.extend(csv.DictReader(f))
    files={p.relative_to(where/'输入') for p in (where/'输入').glob('*/*.npz')}
    seen=set()
    for row in rows:
        key=Path(row['case'])/('view'+row['action']+'.npz')
        require(key in files and key not in seen, '重复或缺失记录 '+str(key))
        seen.add(key)
        with np.load(where/'输入'/key,allow_pickle=False) as source:
            require(set(source.files)=={'step','z','r','c'}, '帧字段不全')
            require(source['step'].item()==int(row['source_step']), '曝光时点不一致')
            # 只有以下三项进入估计函数，不读编号、动作、实际深度和反力。
            reading=cap(source['z'],source['r'],source['c'],blocks=False)
        require(reading['ref']==int(row['ref_px']) and reading['lid']==int(row['cap_px']), '样点数不同')
        require(reading['valid']==int(row['valid']), '是否可读的判断不同')
        if reading['valid']:
            require(reading['reading']==float(row['read_mm']), '读数不同')
            require(math.isclose(reading['estimate'],float(row['est_mm']),abs_tol=1e-9), '估计不匹配')
        else:
            require(not row['read_mm'], '缺少读数却给出数字')
        retry=bool(reading['valid'] and 0.<reading['reading']<=14.)
        require(str(retry)==row['request_again'],'复探决定不同')
        print(row['case'],row['action'],row['read_mm'] or '不可读','请求再抓' if retry else '不否决')
    require(seen==files and len(seen)>0,'发现未列出的图像或空目录')
    print('已复算',len(seen),'帧')


if __name__=='__main__':
    replay(Path(__file__).resolve().parent)
