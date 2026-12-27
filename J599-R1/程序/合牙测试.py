from 牙体 import *
for name,T in zip(['external','internal'],pair()):
 s=build(T,.035)
 if T.outer:b=cq.Solid.makeCylinder(T.minor,9.8,(0,0,-9.8)).cut(cq.Solid.makeCylinder(17.97,11,(0,0,-10)))
 else:b=cq.Solid.makeCylinder(22.20,9.0,(0,0,6.24)).cut(cq.Solid.makeCylinder(T.major,10,(0,0,6.0)))
 v=b.Volume()+3*T.volume()
 print(name,b.isValid(),s.isValid(),v,flush=True)
 c=b.fuse(*[rotation(s,i*120) for i in range(3)],tol=5.e-7)
 print('fused',c.isValid(),len(c.Solids()),len(c.Faces()),c.Volume(1.e-8)/v,flush=True)
 print(check(c,root/'构建/STEP'/('combine_'+name+'.step')),flush=True)
