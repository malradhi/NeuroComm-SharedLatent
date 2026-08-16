import pandas as pd
from neurocomm.stats import paired_participant_test,holm,hierarchical_bootstrap_ci

def test_stats():
    d=pd.DataFrame({'participant':['a','a','b','b'],'trial_id':[1,2,1,2],'proposed':[2,3,4,5],'comparator':[1,1,2,2]})
    r=paired_participant_test(d); assert r['n_participants']==2 and r['r_rb_abs']>=0
    assert len(holm([.01,.03,.2]))==3
    ci=hierarchical_bootstrap_ci(d,200,seed=1); assert len(ci)==2 and ci[0]<=ci[1]

def test_bootstrap_weights_participants_equally():
    # One participant has many more trials. The target statistic remains the
    # mean of participant means rather than the pooled trial mean.
    rows=[]
    for i in range(20): rows.append({'participant':'many','trial_id':i,'proposed':1.0,'comparator':0.0})
    rows.append({'participant':'few','trial_id':0,'proposed':5.0,'comparator':0.0})
    d=pd.DataFrame(rows)
    r=paired_participant_test(d)
    assert abs(r['mean_delta']-3.0)<1e-12
    ci=hierarchical_bootstrap_ci(d,1000,seed=3)
    assert ci[0] <= 3.0 <= ci[1]
