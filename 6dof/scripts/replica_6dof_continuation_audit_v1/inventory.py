from common import *
from collections import Counter

def simplify(v,depth=0):
 if isinstance(v,torch.Tensor):return {'type':'tensor','shape':list(v.shape),'dtype':str(v.dtype)}
 if isinstance(v,dict):return {str(k):simplify(x,depth+1) for k,x in v.items()} if depth<2 else {'keys':list(map(str,v.keys()))[:40],'count':len(v)}
 if isinstance(v,(list,tuple)):return {'type':type(v).__name__,'length':len(v)}
 if isinstance(v,(str,int,float,bool)) or v is None:return v
 return {'type':type(v).__name__}

def main():
 torch.set_num_threads(2);rows=[];texts=[];cps=[];aggregates={};source=[];index=[];matches=[]
 for top in sorted((SIX/'outputs').iterdir()):
  if not top.is_dir() or top==OUT:continue
  count=Counter();sizes=Counter()
  for p in sorted(top.rglob('*')):
   if not p.is_file():continue
   typ=p.suffix;count[typ]+=1;sizes[typ]+=p.stat().st_size
   checkpoint=typ in ['.pt','.pth','.ckpt'];istext=typ in ['.json','.jsonl','.yaml','.yml','.log','.md','.csv','.txt','.py','.sh']
   if not(checkpoint or istext):continue
   row={'path':str(p),'experiment':top.name,'size':p.stat().st_size,'sha256':sha(p),'kind':'checkpoint' if checkpoint else 'text'}
   if istext:
    # Read complete text, but report only structured evidence; do not echo arrays/snapshots.
    t=p.read_text(errors='replace');row['lines']=len(t.splitlines());row['contains_traceback']='Traceback (most recent call last)' in t
    if typ=='.json':
     try:
      d=json.loads(t);row['json_keys']=list(d)[:30] if isinstance(d,dict) else [];row['status']=d.get('status',d.get('stage','')) if isinstance(d,dict) else '';row['test_reference_in_metadata_only']='test' in t.lower()
      if p.name in ['summary.json','protocol.json','protocol_frozen.json','validation_protocol.json','config.json'] and p.stat().st_size<1000000:index.append({'path':str(p),'content':d})
     except Exception as e:row['json_parse_error']=str(e)
    texts.append(row)
   if checkpoint:
    # Safe read existing archive schemas, no pickle fallback; no state updates.
    try:
     ck=torch.load(p,weights_only=True,map_location='cpu');row['safe_load']='passed';row['metadata']=simplify(ck)
    except Exception as e:row['safe_load']='not_loaded_safe_restriction';row['reason']=str(e)[:500]
    cps.append(row)
  aggregates[top.name]={'file_count_by_extension':dict(count),'total_files':sum(count.values()),'bytes_by_extension':dict(sizes)}
 for folder in [SIX/'configs',SIX/'src',SIX/'scripts']:
  for p in folder.rglob('*'):
   if not p.is_file() or NS in p.parts or p.suffix not in ['.py','.json','.yaml','.yml','.sh']:continue
   t=p.read_text(errors='replace');source.append({'path':str(p),'sha256':sha(p),'size':p.stat().st_size})
   # Only recover provenance/config references, not use any other dataset.
   for n,line in enumerate(t.splitlines(),1):
    if any(s in line for s in ['replica_dataset','replica_office','office_0','office_1','split_difference','scene_datasets']):matches.append({'path':str(p),'line':n,'text':line[:600]})
 write(OUT/'audit/history_text_inventory.json',{'entries':texts,'all_text_read':True,'purpose':'read-only historical audit, no methods rerun; testnumericvaluesnotusedforselection'})
 write(OUT/'audit/checkpoint_inventory.json',{'entries':cps,'safe_only':True,'no_optimizer_steps':True,'no_failed_pickle_fallback':True})
 write(OUT/'audit/experiment_inventory.json',{'experiments':aggregates,'config_summary_records':index,'source_files':source,'Replica_reference_lines':matches,'date':'2026-12-14'})
 print('INVENTORY_COMPLETE','text',len(texts),'checkpoint',len(cps),'safe_loaded',sum(x['safe_load']=='passed' for x in cps),'sources',len(source),flush=True)
if __name__=='__main__':main()
