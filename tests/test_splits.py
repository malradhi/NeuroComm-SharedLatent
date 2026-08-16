import pandas as pd
from neurocomm.splits import split_zuco_sentence,split_swpd_word_disjoint,assert_no_group_leakage

def test_sentence_no_leakage():
    rows=[]
    for s in range(40):
        for p in range(3): rows.append({'sentence_id':f's{s}','subject':p,'corpus':'z1','paradigm':'NR'})
    d=split_zuco_sentence(pd.DataFrame(rows),13); assert_no_group_leakage(d,'sentence_id')
def test_word_disjoint():
    rows=[]
    for w in range(20):
        for r in range(3): rows.append({'sample_id':f'{w}-{r}','target_text':f'w{w}','word_id':f'w{w}'})
    d=split_swpd_word_disjoint(pd.DataFrame(rows),0,5); assert_no_group_leakage(d,'word_id')

def test_zuco_duplicate_text_never_crosses_strata():
    df=pd.DataFrame([
        {'sentence_id':'a1','target_text':'Same sentence','subject':'p1','corpus':'z1','paradigm':'NR'},
        {'sentence_id':'a2','target_text':' same   sentence ','subject':'p2','corpus':'z2','paradigm':'TSR'},
    ] + [
        {'sentence_id':f's{i}','target_text':f'unique {i}','subject':'p1','corpus':'z1','paradigm':'NR'}
        for i in range(30)
    ])
    out=split_zuco_sentence(df,13)
    assert len(set(out.loc[out.target_text.str.contains('sentence',case=False),'split']))==1
