"""Normalize explicit call-outs once, preserving their status as comparator bounds."""
import json,math,numpy as np,csv
from pathlib import Path
from j599 import config,data
root=data.parent;S=config['shell'];C=config['contact'];T=config['thread'];M=config['material']
def main():
    out=[]
    def item(name,v,lo,hi,ref,unit='mm'):
        ok=(lo is None or v>=lo-1.e-9) and (hi is None or v<=hi+1.e-9)
        out.append([name,unit,round(v,8),lo,hi,ref,'范围内' if ok else '复查'])
    item('方盘边长',S['flange_width'],45.7,46.3,'J599 B.1')
    item('插头长',S['plug_length'],None,31.,'J599 B.7')
    item('插座长',S['socket_length'],None,31.8,'J599 B.1')
    item('插头连接环最大直径',2*S['ring_out'],None,48.,'J599 B.7')
    item('插座长',S['socket_length'],None,31.5,'/20H Z')
    item('插座法兰后表面',S['flange_end'],18.82,20.07,'/20H V')
    item('插座法兰厚度',S['flange_thickness'],2.1,3.2,'/20H W')
    item('长孔跨径',S['flange_slot_total'],5.95,6.35,'/20H PP')
    item('长孔宽',S['flange_slot_width'],3.71,4.11,'/20H P')
    item('红圈后沿',S['band_red'][1],12.40,12.95,'/20H 图1')
    source='系列III 图3'
    item('座口内径 H',2*S['Rsocket'],35.84,35.99,source)
    item('键槽底径 J',2*S['Rslot'],37.92,38.20,source)
    item('绝缘体 G',2*S['Rinsert'],31.27,31.65,source)
    item('壳体 F',2*T['external_radius'][0],39.02,39.42,source)
    item('导向直径 W',2*S['Rguide'],35.61,35.77,source)
    item('跨键直径 V',2*S['Roverkey'],37.57,37.85,source)
    item('键长',S['key_rear']-S['key_front'],7.24,None,source)
    item('键前退距',S['key_front'],.76,.89,source)
    item('前口倒角',S['entry_chamfer'],.18,None,source+' 注19')
    item('环遮入长度',S['shoulder']-S['ring_front'],13.20,13.74,source)
    item('周边密封初接触 A',S['seal_initial'],14.50,14.73,source)
    item('金属台肩',S['shoulder'],15.01,15.09,source)
    item('插孔安装板位置 D',C['socket_face'],.64,.94,source)
    item('针尖到肩 P',S['shoulder']-C['pin_z'],5.11,6.15,source)
    item('密封凸台对肩',S['shoulder']-C['lip_a'],1.60,1.93,source)
    item('针侧基面 S',S['shoulder']-C['lip_c'],.24,.65,source)
    item('屏蔽簧外径 FF',2*S['band_outer_r'],36.12,None,source)
    for k,vals in [('BB',T['external_radius']),('DD',T['internal_radius'])]:
        for u,v in zip(('minor','pitch','major'),vals):
            x,y=T[k+'_in'][u];item(k+' '+u,2*v,x*25.4,y*25.4,'图3 BB/DD 镀后')
    for j in range(5):
        item('键宽 '+str(j),S['key_widths'][j],1.19 if j else 2.41,1.35 if j else 2.57,'图6')
        item('槽宽 '+str(j),S['slot_widths'][j],1.57 if j else 3.17,1.73 if j else 3.33,'图6')
    for i,k in enumerate(['rear_root_r','rear_pitch_r','Rrear']):
        item('尾牙 '+k,2*S[k],[35.55,36.199,36.794][i],[35.747,36.324,36.974][i],'图10 VV')
    item('尾端密封外径 HH',2*S['rear_end_r'],35.41,35.56,'图10')
    item('针侧密封凸台直径 C',C['lip_d'],1.27,1.35,'图14')
    item('密封凸台基径 E',C['lip_base_d'],1.75,1.88,'图14')
    item('密封凸台直段轴向尺寸',C['lip_b']-C['lip_a'],.51,.64,'图14')
    item('密封凸台总高',C['lip_c']-C['lip_a'],1.19,1.45,'图14')
    item('自由态内孔上界 D',C['lip_hole_unloaded'],None,.71,'图14')
    item('插孔入口直径 G',C['entry_d'],1.60,1.70,'图14')
    item('插孔直孔 F',C['bore_d'],.89,.97,'图14')
    item('插孔入口直段',C['land'],0.,.13,'图14')
    item('入口角度',C['lead_angle_deg'],43.,47.,'图14','deg')
    item('插针直径',C['pin_d'],.0295*25.4,.0305*25.4,'/58-360')
    item('针尖平顶直径',C['pin_tip_flat_d'],None,.011*25.4,'/58-360')
    item('针尖圆弧半径',C['pin_tip_arc_radius'],.01*25.4,.02*25.4,'/58-360')
    item('护套直径',C['cup_od'],None,.062*25.4,'/56-348')
    item('护套入口',C['cup_opening_d'],.047*25.4,None,'/56-348')
    item('护套喉径',C['cup_throat_d'],.031*25.4,None,'/56-348')
    with (root/'验证/几何/参数对照.csv').open('w',encoding='utf-8-sig')as fp:
        w=csv.writer(fp);w.writerow(['尺寸','单位','R1模型输入','下界','上界','来源','参数比对']);w.writerows(out)
    failed=[r for r in out if r[-1]!='范围内']
    print('parameter crosschecks',len(out),'mismatches',failed)
    assert not failed
if __name__=='__main__':main()
