// Compact plots use the recorded interval-mean moments. Do not infer a contact peak
// from the renderer frame rate. The matched comparison uses the same input in both directions.
const palette=()=>{const s=getComputedStyle(document.documentElement);return ['--text','--sub','--line','--blue'].map(k=>s.getPropertyValue(k).trim())}
const el=id=>document.getElementById(id)
let records=[],sides=[]
export function prepareTraces(meta,buf){
 records=meta.rig.cycles.map(r=>({...r,a:new Float32Array(buf,...r.t)}))
 sides=meta.rig.matched.map(pair=>pair.map(s=>new Float32Array(buf,...s.v)))
}
export function sample(metal,progress){
 let v=records[+metal],start=v.fields.length*Math.round(progress*(v.n-1))
 return Object.fromEntries(v.fields.map((k,j)=>[k,v.a[start+j]]))
}
export function chart(mode,metal,progress){
 const side=mode=='lock'
 let d=el('lines'),width=d.clientWidth,h=d.clientHeight
 if(!width||!h)return
 const scale=2
 d.width=width*scale;d.height=h*scale
 let c=d.getContext('2d')
 c.scale(scale,scale)
 const [text,sub,line,blue]=palette(),orange=matchMedia('(prefers-color-scheme:dark)').matches?'#ffb76a':'#ae4d0c'
 let left=32,right=width-7,upper=11,lower=h-21
 const yside=sides[metal]
 let lo=Infinity,hi=-Infinity
 if(side){for(const line of yside)for(let i=1;i<line.length;i+=2){lo=Math.min(lo,line[i]);hi=Math.max(hi,line[i])}}
 else{const rec=records[metal];for(let i=0;i<rec.n;i++){let v=rec.a[i*rec.fields.length+5]*.001;lo=Math.min(lo,v);hi=Math.max(hi,v)}}
 let a=side?Math.min(-.08,lo-.02):Math.min(-1.45,lo-.14),b=side?Math.max(.35,hi+.02):Math.max(2.52,hi+.14)
 const y=v=>lower-(v-a)*(lower-upper)/(b-a)
 const x=v=>left+(right-left)*v
 const stroke=(color,points,w=1)=>{
   c.beginPath();c.lineWidth=w;c.strokeStyle=color
   points.forEach(([u,v],i)=>i?c.lineTo(u,v):c.moveTo(u,v));c.stroke()
 }
 c.font='11px Arial,sans-serif';c.textAlign='right';c.textBaseline='middle';c.fillStyle=sub
 for(let j of side?(b>.5?[0,.2,.4,.6]:[0,.15,.30]):[-1,0,1,2]){
   stroke(line,[[left,y(j)],[right,y(j)]],j==0?1.3:.65)
   c.fillText(j==0?'0':side?j.toFixed(2):String(j),left-4,y(j))
 }
 const f=records[+metal]
 if(side){
   for(let k=0;k<2;k++){
     const pts=[],u=yside[k]
     for(let i=0;i<u.length;i+=2)pts.push([x((u[i]-u[0])/(u[u.length-2]-u[0])),y(u[i+1])])
     stroke(k?orange:blue,pts,1.4)
   }
 } else {
   let pts=[]
   for(let i=0;i<f.n;i++)pts.push([x(i/(f.n-1)),y(f.a[i*f.fields.length+5]*.001)])
   stroke(blue,pts,1.0)
   const px=x(progress),v=sample(metal,progress)
   stroke(text,[[px,upper],[px,lower]],.7)
   c.fillStyle=text;c.beginPath();c.arc(px,y(v.drive*.001),3.1,0,2*Math.PI);c.fill()
 }
 c.fillStyle=sub
 for(let i=0;i<=3;i++){
   c.textAlign=i==0?'left':i==3?'right':'center'
   const duration=side?yside[0][yside[0].length-2]-yside[0][0]:f.duration
   c.fillText((duration*i/3).toFixed(side?2:1)+(i==3?' s':''),x(i/3),h-9)
 }
}
