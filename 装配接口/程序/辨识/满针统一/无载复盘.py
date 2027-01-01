"""Write one compact comparison of already saved, checked no-pad windows.
All inputs concern earlier closed trials. No outcome is recalculated."""
from 进度 import *
def report():
    chosen=['P69/C_L01','P72/C_L03','P69/C_L05','P69/C_L09','P70/C_L11','P69/C_L13','P69/C_L17','P72/C_L19']
    lines0=['# 手指离开后，螺套相对谁在转','',
      '每条整程选择无指接触且由完整动作组成的区间，按外环相对插头本体的净旋角绝对值取最大的一段。每一步均从三指合力记录核对三指为零，另由独立的位姿记录分别计算外环和本体相对插座的转角。正号表示从电缆侧向插座看顺时针。表中使用同一条轨迹的首尾姿态，微小差异来自投影。','',
      '|版本和记录|场景|来料|动作|时长 s|环对本体 °|环对插座 °|本体对插座 °|积分步|',
      '|---|---|---|---|---:|---:|---:|---:|---:|']
    for test in chosen:
        v,t=test.split('/');p,g,o=paths(v,t);a=read(o/'无指旋转.json');meta=read(o/'登记.json')
        assert a['source']==sha(Path(__file__).with_name('无指旋转.py'))and a['trial']==sha(o/'登记.json')
        assert a['zero_contact_rows']==a['largest']['row1']-a['largest']['row0']
        k=a['largest'];delta='|'.join(f'{f:+.4f}'for f in a['turn_deg'])
        lines0.append(f"|[{v} {t}](../{v}/记录/{t}/无指旋转.json)|{meta['lab']}|{meta['case']}|{k['first']}–{k['last']}|{k['seconds']:.2f}|{delta}|{a['zero_contact_rows']:,}|")
    lines0.extend(['','同一轨迹中的无接触区间可能出现在刚离开插头尾部、两次抓持之间，或者最终撤手后。表中使用各来源的原始成绩，P70 的 C_L11 在后续动作触发保护。这里只比较运动，选用不同版本的这些记录不能计算某一版的成功率。','',
      'S5-C 的内部约束以实际接触产生止推与凸轮反力，间隙内没有另加恒定的空转阻力。上述转角涉及离手时的角速度、安装间隙与真实牙面接触。这些记录没有分离各因素的贡献，也没有给实物的自由滑行定量标定。曾描述的约 60° 换向轻转发生在手动换向时，无法直接用于估算无指接触时的惯性旋转。','',
      '本项回读不改控制与评分。后续检查应分别对照腕角、环对座、环对本体，以及本体对座的运动。离手后相对转角不能归功于主动传矩。绝对摩擦及无指滑行仍需实物试验。','',
      '[逐步核查程序](../../../程序/辨识/满针统一/无指旋转.py) · [同版本整程索引](../同版本对照.md)'])
    (O/'P73/无指旋转.md').write_text('\n'.join(lines0)+'\n')
if __name__=='__main__':assert __debug__;report()
