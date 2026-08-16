import numpy as np

def text_metrics(pred,ref,bertscore_model='roberta-large'):
    from sacrebleu.metrics import BLEU
    from rouge_score import rouge_scorer
    from nltk.translate.meteor_score import meteor_score
    b1=BLEU(effective_order=True,max_ngram_order=1).corpus_score(pred,[ref]).score; b4=BLEU(effective_order=True,max_ngram_order=4).corpus_score(pred,[ref]).score
    rs=rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True); rl=np.mean([rs.score(r,p)['rougeL'].fmeasure for p,r in zip(pred,ref)])*100
    met=np.mean([meteor_score([r.split()],p.split()) for p,r in zip(pred,ref)])*100
    from bert_score import score as bs
    _,_,f=bs(pred,ref,model_type=bertscore_model,verbose=False); return {'BLEU1':float(b1),'BLEU4':float(b4),'ROUGE_L':float(rl),'METEOR':float(met),'BERTScore_F1_100':float(f.mean()*100)}
