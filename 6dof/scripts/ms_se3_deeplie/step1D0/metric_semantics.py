from candidates import *
def main():
    X,meta,_=probes();u=se3_log(se3_exp(X))/D;records=[]
    for i,z in enumerate(u):
        j=torch.autograd.functional.jacobian(b_feature_u,z,vectorize=True)
        records.append(dict(index=i,probe_id=meta[i]['id'],pullback_minus_metric_Frobenius=float((j.T@j-metric_b(z)).norm())))
    write('metric_field_vs_pullback.json',dict(records=records,max_difference=max(r['pullback_minus_metric_Frobenius'] for r in records),definition='M(u) is a chosen body coframe field; dfB^TdfB contains dM terms, even before SE3 Log differential',not_geodesic_distance=True))
    # Group summaries use saved exact mechanism labels; no ID/OOD reinterpretation.
    rows=[]
    with (OUT/'equivariance_per_probe.csv').open() as f:
        rr=list(csv.DictReader(f))
    for name,check,group in sorted({(r['candidate'],r['check'],r['group']) for r in rr}):
        vals=[float(r['error']) for r in rr if (r['candidate'],r['check'],r['group'])==(name,check,group)]
        rows.append(dict(candidate=name,check=check,mechanism_group=group,n=len(vals),max_error=max(vals),mean_error=sum(vals)/len(vals)))
    csvwrite('equivariance_by_mechanism_group.csv',rows)
if __name__=='__main__':setup();main()
