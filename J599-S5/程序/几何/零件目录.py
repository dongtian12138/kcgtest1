from 通用 import *
names={'housing':'铝合金壳体与尾端','coupling_ring':'连接螺套与四处随动点','rear_stop':'止转端面凸轮环',
       'snap_ring':'开口挡圈','rear_collar':'随动黑色尾环','shield':'屏蔽簧片','shield_ring':'屏蔽固持环',
       'seal_support':'界面密封垫','insert':'绝缘基座','face':'插孔导入口','bond':'封接层',
       'grommet':'尾部封线体','mark':'后释放蓝带','blue':'后释放蓝带','red':'到位指示红带',
       'lip':'界面密封凸台','gasket':'周边密封圈','collet':'金属接触件保持夹','insulator_rim':'尾部绝缘环'}
def make():
    rows=[]
    for f in sorted(details.glob('*.json')):
        p=read(f)
        n=p['name']
        kind=n[4:]
        if kind=='rear':continue
        path=components/(n+'.step')
        volume=p['volume_mm3']
        if kind=='housing':
            path=cad/(n[:4]+'one_piece.step')
            volume+=read(details/(n[:4]+'rear.json'))['volume_mm3']
        assert path.is_file(),path
        rows.append(dict(name=n,label=names[kind],file=str(path.relative_to(data)),material=p['material'],
            color=p['color'],group=p['group'],count=p['n'],volume=volume,xyz=p.get('translations_mm',[[0,0,0]])))
    assert len(rows)==25
    dump(data/'parts.json',rows)
    dump(meshdir/'design.json',{'parts':family()})
if __name__=='__main__':make()
