"""Prepare a scene from the same three-period CAD meshes and the common fitted camera."""
from 派生 import old,new,cp
cp(old/'验证/图像/侧照拟合.json',new/'验证/图像/侧照拟合.json')
p=new/'程序/view/实物视角.py'
s=(old/'程序/view/实物视角.py').read_text()
s=s.replace('J599_R2.blend','J599_S3.blend').replace("'R2_'+name","'S3_'+name").replace('the R2 assembly','the S3 assembly')
s=s.replace('J599 III assembly reference. Internal dimensions and force are engineering estimates.', 'J599 III. Three equivalent ramps fitted to the reported release pattern. Actual internal profile and preload unknown.')
p.write_text(s)
(new/'程序/view/场景回读.py').write_text((old/'程序/view/场景回读.py').read_text().replace('J599_R2.blend','J599_S3.blend'))
