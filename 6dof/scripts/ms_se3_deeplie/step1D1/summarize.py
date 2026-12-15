from common import *
def cr(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def main():
    rows=cr('A_vs_P_equivalence.csv');summary=[]
    scopes=sorted({(r['split'],r['scope'],r['object_a'],r['reference_b']) for r in rows})
    for split,scope,a,b in scopes:
        rr=[r for r in rows if (r['split'],r['scope'],r['object_a'],r['reference_b'])==(split,scope,a,b)]
        summary.append(dict(split=split,scope=scope,object_a=a,reference_b=b,n=len(rr),absolute_error=stats([float(r['absolute_score_error']) for r in rr]),relative_error=stats([float(r['relative_score_error']) for r in rr]),feature_difference=stats([float(r['feature_L2_error']) for r in rr]),not_pose_accuracy=True))
    groups=[]
    for split,group,a,b in sorted({(r['split'],r['group'],r['object_a'],r['reference_b']) for r in rows}):
        rr=[r for r in rows if (r['split'],r['group'],r['object_a'],r['reference_b'])==(split,group,a,b)]
        groups.append(dict(split=split,group=group,object_a=a,reference_b=b,n=len(rr),absolute_error=stats([float(r['absolute_score_error']) for r in rr]),relative_error=stats([float(r['relative_score_error']) for r in rr])))
    jr=cr('jacobian_equivalence.csv');hr=cr('hessian_curvature_comparison.csv');js=[];hs=[]
    for a,b in [('A','P'),('A','Aeq'),('P','Aeq')]:
        for split in ['fixed','val','test']:
            rr=[r for r in jr if r['split']==split and (r['object_a'],r['reference_b'])==(a,b)]
            js.append(dict(split=split,object_a=a,reference_b=b,n=len(rr),Frobenius_error=stats([float(r['Frobenius_error']) for r in rr]),relative_Frobenius=stats([float(r['relative_Frobenius_error']) for r in rr]),
               rank_a_counts={str(k):sum(json.loads(r['right_spectrum_a'])['numeric_rank']==k for r in rr) for k in range(7)},
               energy_entropy_a=stats([json.loads(r['right_spectrum_a'])['squared_singular_entropy_rank'] for r in rr]),energy_entropy_b=stats([json.loads(r['right_spectrum_b'])['squared_singular_entropy_rank'] for r in rr])))
            h=[r for r in hr if r['split']==split and (r['object_a'],r['reference_b'])==(a,b) and r['chart_status']=='smooth']
            hs.append(dict(split=split,object_a=a,reference_b=b,n_smooth=len(h),negative_curvature_count_a=sum(json.loads(r['right_curvature_a'])['negative']>0 for r in h),negative_curvature_count_b=sum(json.loads(r['right_curvature_b'])['negative']>0 for r in h),
                Hessian_Frobenius_error=stats([float(r['right_Hessian_Frobenius_error']) for r in h])))
    write('equivalence_summary.json',dict(by_scope=summary,by_motion_group=groups,jacobians=js,hessians=hs,
      ID_OOD_interpretation='function/feature differences on saved motions, not unknown-pose accuracy; labels read only after closure decision lock',no_model_selection=True))
    print('SUMMARY',len(rows),'value comparisons',len(jr),'Jacobian and',len(hr),'Hessian comparisons',flush=True)
if __name__=='__main__':setup();main()
