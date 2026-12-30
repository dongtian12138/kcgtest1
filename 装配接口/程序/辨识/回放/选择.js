function choose(){
 const requested=query.get('case')||''
 const current=runs.filter(x=>x.variant===activeVariant)
 const selected=current.find(x=>x.id===requested)||current.find(x=>x.result==='SEATED_AND_LOADED')||current.find(x=>x.frames>3000)||current[0]
 $('series').replaceChildren()
 for(const v of ['C','TE','A','B'])if(runs.some(x=>x.variant===v))$('series').add(new Option(labelsByModel[v],v))
 $('series').value=activeVariant
 const nameOf=(k,v)=>k==='case'?label(v):v==='轨道'?'轨道 · 400 km':v==='地面'?'地面 · 1 g':v==='放宽'?'放宽精度':v==='原条件'?'原精度':v
 const fields={lab:'lab',cond:'condition',case:'key'}
 for(const k in fields){
  const field=fields[k]
  for(const v of new Set(current.map(x=>x[field])))$(k).add(new Option(nameOf(k,v),v))
  $(k).value=selected[field]
 }
 function closest(variant,required){
    return runs.filter(x=>x.variant===variant&&(!required||x[fields[required]]===$(required).value))
      .map(x=>({x,score:(x.key===$('case').value?8:0)+(x.lab===$('lab').value?4:0)+(x.condition===$('cond').value?2:0)}))
      .sort((a,b)=>b.score-a.score)[0]?.x
 }
 $('series').onchange=()=>{
   const row=closest($('series').value)
   if(!row)return
   const a=new URL(location.href);a.search=new URLSearchParams({case:row.id,metric:mode,...(view==='station'&&row.lab!=='轨道'?{}:{view})})
   location.assign(a.href)
 }
 for(const k in fields)$(k).onchange=()=>openRun(closest(activeVariant,k)).catch(fail)
 return selected
}
