"""Only the four physical input angle encoders feed estimated camera masks.
Elastic carrier angles never leave the plant. Closure is the crossed branch."""
import numpy as np
from math import pi,sin,cos,atan2,sqrt
tick=pi/1440.
U=np.array([80*pi/180+.095,80*pi/180,80*pi/180+.095])
def angles(q):
 x,y=70*cos(q+50*pi/180),70*sin(q+50*pi/180)
 dx,dy=10*cos(23*pi/180),10*sin(23*pi/180)
 e,f=x-dx,y-dy;d=np.hypot(e,f)
 a=(68**2-10**2+d*d)/(2*d);h=sqrt(max(0.,68**2-a*a))
 # Branch sign from HandKit (40 deg example checks this orientation).
 X,Y=(e*a-f*h)/d,(f*a+e*h)/d
 return atan2(Y-f,X-e),atan2(Y,X)
base,rod=angles(0.)
def wrap(x):return atan2(sin(x),cos(x))
def encode_hand(x):
 q=tick*np.floor(x[[9,13,18]]/tick+.5)
 step=pi/400.
 yaw=step*np.floor(x[7]/step+.5)
 v=np.zeros(8)
 v[0]=v[5]=yaw
 for j,a in enumerate([1,3,6]):
  u=U[j]-q[j]
  b,_=angles(u);v[a]=q[j];v[a+1]=U[j]-(wrap(b-base)-u)
 return v
def expand(x):
 v=np.zeros(21);v[:7]=x[:7]
 v[7]=v[16]=x[7]
 for j,(k,t)in enumerate(zip([9,13,18],[8,10,13])):
  u=U[j]-x[t];b,g=angles(u)
  v[k]=x[t];v[k+1]=U[j]-(wrap(b-base)-u);v[k+2]=wrap(g-rod)
 return v
