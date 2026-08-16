#!/usr/bin/env python
"""Offline end-to-end smoke validation using synthetic neural/audio data.

"""
from __future__ import annotations
import os, sys, json, math, random, shutil, subprocess, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, soundfile as sf, yaml
from torch import nn
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from neurocomm.data import ManifestDataset, collate_manifest, UniqueTargetBatchSampler
from neurocomm.models import SharedNeuroModel, DiffusionRefiner
from neurocomm.training import stage1_epoch, save_checkpoint, load_weights, move_batch
from neurocomm.metrics.latent import linear_cka,retrieval,true_shuffled_cosine,cross_modal_neighborhood
from neurocomm.metrics.acoustic import mel_l1, mel_pearson
from neurocomm.controls import apply_control, trial_shuffle
from neurocomm.stats import paired_participant_test, holm, hierarchical_bootstrap_ci
from neurocomm.waveform import mel_to_waveform
from neurocomm.mel_normalization import load_mel_stats, normalize_mel, denormalize_mel
from neurocomm.utils import seed_everything

torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass

WORK=ROOT/'_smoke'
if WORK.exists(): shutil.rmtree(WORK)
(WORK/'raw').mkdir(parents=True); (WORK/'processed').mkdir(); (WORK/'manifests').mkdir(); (WORK/'runs').mkdir()
seed_everything(13); rng=np.random.default_rng(13)

# ---------------- raw synthetic ZuCo-like exports ----------------
zu_rows=[]
for i in range(20):
    sid=f'z{i:03d}'; subject=f'Z{i%6+1}'; sent=f'sentence {i%10}'
    x=rng.normal(size=(105,140+rng.integers(0,30))).astype('float32')
    p=WORK/'raw'/f'{sid}.npy'; np.save(p,x)
    zu_rows.append(dict(sample_id=sid,subject=subject,signal_path=p,target_text=sent,sentence_id=f'S{i%10}',corpus='z1',paradigm='NR'))
pd.DataFrame(zu_rows).to_csv(WORK/'zuco_index.csv',index=False)
subprocess.run([sys.executable,str(ROOT/'scripts/prepare_zuco.py'),'--index',str(WORK/'zuco_index.csv'),'--out-dir',str(WORK/'processed/zuco'),'--manifest',str(WORK/'manifests/zuco_all.csv')],check=True,cwd=ROOT)
subprocess.run([sys.executable,str(ROOT/'scripts/build_splits.py'),'--manifest',str(WORK/'manifests/zuco_all.csv'),'--dataset','zuco','--output',str(WORK/'manifests/zuco_split.csv'),'--seed','13'],check=True,cwd=ROOT)

# ---------------- raw synthetic visual EEG .pth ----------------
vis=[]; images=[]; caps=[]
for i in range(12):
    iid=f'img{i:03d}.jpg'; images.append(iid); caps.append({'image_id':iid,'caption':f'visual concept {i%6}'})
    vis.append({'eeg':torch.tensor(rng.normal(size=(128,500)).astype('float32')),'image':i,'subject':f'V{i%6+1}','label':i%6,'block':i//2})
torch.save({'dataset':vis,'images':images},WORK/'raw/visual.pth')
# block-disjoint split by block: 0-3 train,4 val,5 test
sp={'splits':[{'train':list(range(0,8)),'val':list(range(8,10)),'test':list(range(10,12))}]}
torch.save(sp,WORK/'raw/visual_splits.pth'); pd.DataFrame(caps).to_csv(WORK/'raw/captions.csv',index=False)
subprocess.run([sys.executable,str(ROOT/'scripts/prepare_visual_eeg.py'),'--dataset-pth',str(WORK/'raw/visual.pth'),'--splits-pth',str(WORK/'raw/visual_splits.pth'),'--captions',str(WORK/'raw/captions.csv'),'--out-dir',str(WORK/'processed/visual'),'--manifest',str(WORK/'manifests/visual_split.csv'),'--start','20','--stop','120'],check=True,cwd=ROOT)

# ---------------- raw synthetic SWPD-like HFA + WAV ----------------
sw=[]
for i in range(20):
    sid=f'sw{i:03d}'; subject=f'S{i%5+1}'; word=f'woord{i%10}'
    T=18+rng.integers(0,4); hfa=rng.normal(size=(10+(i%3),T)).astype('float32')
    hp=WORK/'raw'/f'{sid}_hfa.npy'; np.save(hp,hfa)
    dur=T*0.01; n=max(800,int(16000*dur)); t=np.arange(n)/16000; wav=(0.08*np.sin(2*np.pi*(160+10*(i%5))*t)).astype('float32')
    wp=WORK/'raw'/f'{sid}.wav'; sf.write(wp,wav,16000)
    cp=WORK/'raw'/f'{sid}_coords.npy'; np.save(cp,rng.normal(size=(hfa.shape[0],3)).astype('float32'))
    sw.append(dict(sample_id=sid,subject=subject,signal_path=hp,audio_path=wp,target_text=word,coords_path=cp))
pd.DataFrame(sw).to_csv(WORK/'swpd_index.csv',index=False)
subprocess.run([sys.executable,str(ROOT/'scripts/prepare_swpd.py'),'--index',str(WORK/'swpd_index.csv'),'--out-dir',str(WORK/'processed/swpd'),'--manifest',str(WORK/'manifests/swpd_all.csv')],check=True,cwd=ROOT)
subprocess.run([sys.executable,str(ROOT/'scripts/build_splits.py'),'--manifest',str(WORK/'manifests/swpd_all.csv'),'--dataset','swpd','--protocol','word-disjoint','--output',str(WORK/'manifests/swpd_split.csv'),'--fold','0'],check=True,cwd=ROOT)
subprocess.run([sys.executable,str(ROOT/'scripts/fit_mel_normalization.py'),'--manifest',str(WORK/'manifests/swpd_split.csv'),'--output',str(WORK/'processed/normalization/swpd_mel_stats.npz')],check=True,cwd=ROOT)

# Add deterministic synthetic 16-D semantic anchors to all manifests. Related text identities share anchor.
def add_anchors(path):
    df=pd.read_csv(path); ad=WORK/'processed/anchors'; ad.mkdir(exist_ok=True)
    for idx,r in df.iterrows():
        txt=str(r.target_text).strip().lower(); ss=int.from_bytes(hashlib.sha256(txt.encode()).digest()[:4],'little'); rr=np.random.default_rng(ss); a=rr.normal(size=16).astype('float32'); a/=np.linalg.norm(a)+1e-8
        p=ad/f"{r.sample_id}.npy"; np.save(p,a); df.loc[idx,'anchor_path']=str(p)
    df.to_csv(path,index=False)
for manifest,mode in [
    (WORK/'manifests/zuco_split.csv','channel'),
    (WORK/'manifests/visual_split.csv','channel'),
    (WORK/'manifests/swpd_split.csv','subject-channel'),
]:
    subprocess.run([sys.executable,str(ROOT/'scripts/fit_signal_normalization.py'),'--manifest',str(manifest),'--mode',mode,'--stats-dir',str(WORK/'processed/normalization')],check=True,cwd=ROOT)
for p in [WORK/'manifests/zuco_split.csv',WORK/'manifests/visual_split.csv',WORK/'manifests/swpd_split.csv']: add_anchors(p)

# Tiny frozen language-like head for offline smoke test. It preserves the same API as production soft-prefix decoder.
class TinyTextHead(nn.Module):
    def __init__(self,d=16):
        super().__init__(); self.proj=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,32));
        # fixed deterministic class embeddings; only neural projection is trainable
        g=torch.Generator().manual_seed(7); e=torch.randn(32,32,generator=g); self.register_buffer('classes',nn.functional.normalize(e,dim=-1))
    def _ids(self,texts): return torch.tensor([abs(hash(str(t).strip().lower()))%32 for t in texts],dtype=torch.long)
    def training_loss(self,z,texts,max_length=64):
        q=nn.functional.normalize(self.proj(z),dim=-1); logits=q@self.classes.T*8.; return nn.functional.cross_entropy(logits,self._ids(texts).to(z.device))
    @torch.no_grad()
    def generate_greedy(self,z,max_new_tokens=64):
        q=nn.functional.normalize(self.proj(z),dim=-1); ids=(q@self.classes.T).argmax(-1).tolist(); return [f'token-{i}' for i in ids]

cfg={
'experiment':{'name':'smoke','output_dir':str(WORK/'runs')},
'data':{'zuco_manifest':str(WORK/'manifests/zuco_split.csv'),'visual_manifest':str(WORK/'manifests/visual_split.csv'),'swpd_manifest':str(WORK/'manifests/swpd_split.csv'),'batch_size':4,'num_workers':0,'mel_stats_path':str(WORK/'processed/normalization/swpd_mel_stats.npz')},
'model':{'d_model':16,'encoder_blocks':1,'heads':2,'ff_dim':32,'conv_kernel':5,'dropout':0.0,'eeg_stride':20,'seeg_stride':1,'prefix_tokens':2,'llm_name':'offline-tiny','alignment_dim':16,'alignment_temperature':0.07,'share_encoder':True,'use_alignment':True,'acoustic_decoder_blocks':1,'mel_bins':80},
'diffusion':{'residual_blocks':6,'base_width':8,'timestep_dim':16,'train_steps':10,'ddim_steps':3},
'training':{'stage1_lr':3e-4,'stage2_lr':1e-4,'weight_decay':1e-2,'grad_clip':1.,'warmup_fraction':.1,'max_epochs':1,'patience':2,'grad_accum_steps':1,'lambda_mel':1.,'lambda_align':.1,'amp':False},
'evaluation':{'max_generation_tokens':8,'bertscore_model':'offline','griffin_lim_iters':2,'sample_rate':16000,'n_fft':1024,'win_length':400,'hop_length':160,'n_mels':80,'whisper_model':None}
}
smoke_cfg=WORK/'smoke_config.yaml'; smoke_cfg.write_text(yaml.safe_dump(cfg,sort_keys=False))

# Dataset-balanced semantic loader, preserving unique targets per batch.
def dl(path,split,unique=False):
    ds=ManifestDataset(path,split)
    if unique:
        bs=UniqueTargetBatchSampler(ds,4,True,13); return DataLoader(ds,batch_sampler=bs,collate_fn=collate_manifest)
    return DataLoader(ds,batch_size=2,shuffle=True,collate_fn=collate_manifest)
class Balanced:
    def __init__(self,a,b): self.a=a; self.b=b
    def __len__(self): return 2
    def __iter__(self):
        ia,ib=iter(self.a),iter(self.b)
        for k in range(len(self)):
            usea=(k%2==0)
            try: yield next(ia if usea else ib)
            except StopIteration:
                if usea: ia=iter(self.a); yield next(ia)
                else: ib=iter(self.b); yield next(ib)

sem=Balanced(dl(cfg['data']['zuco_manifest'],'train',True),dl(cfg['data']['visual_manifest'],'train',True)); seeg=dl(cfg['data']['swpd_manifest'],'train',True)
semv=Balanced(dl(cfg['data']['zuco_manifest'],'val',True),dl(cfg['data']['visual_manifest'],'val',True)); seegv=dl(cfg['data']['swpd_manifest'],'val',True)
model=SharedNeuroModel(cfg,with_text_decoder=False); model.text=TinyTextHead(16)
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4)
for ep in range(1):
    tr=stage1_epoch(model,sem,seeg,opt,torch.device('cpu'),cfg,True); va=stage1_epoch(model,semv,seegv,opt,torch.device('cpu'),cfg,False); print('stage1',ep+1,tr,va, flush=True)
ck=WORK/'runs/best_stage1.pt'; save_checkpoint(model,opt,1,ck,cfg)
# reload into same smoke architecture
m2=SharedNeuroModel(cfg,False); m2.text=TinyTextHead(16); load_weights(m2,ck,False); m2.eval()

# Stage-2 diffusion tiny optimization
D=DiffusionRefiner(80,8,16,16,10); od=torch.optim.AdamW(D.parameters(),lr=1e-4)
sdl=dl(cfg['data']['swpd_manifest'],'train')
vals=[]
for step,b in enumerate(sdl):
    b=move_batch(b,torch.device('cpu'))
    with torch.no_grad(): h,mask,_,_=m2.encode(b,'seeg'); coarse=m2.acoustic(h,mask); n=min(coarse.shape[1],b['mel'].shape[1]); h=h[:,:n]; mask=mask[:,:n]; coarse=coarse[:,:n]; y=b['mel'][:,:n]
    ms=load_mel_stats(cfg['data']['mel_stats_path']); loss=D.loss(normalize_mel(y,ms),normalize_mel(coarse,ms),h,mask); od.zero_grad(); loss.backward(); od.step(); vals.append(float(loss.detach()))
    break
print('diffusion',np.mean(vals), flush=True)
diff_ck=WORK/'runs/best_diffusion.pt'; torch.save({'model':D.state_dict(),'config':cfg,'epoch':1,'best_val':float(np.mean(vals))},diff_ck)

# One DDIM sample + acoustic metrics + waveform inversion
b=next(iter(dl(cfg['data']['swpd_manifest'],'test'))); b=move_batch(b,torch.device('cpu'))
with torch.no_grad(): h,mask,zs,qs=m2.encode(b,'seeg'); coarse=m2.acoustic(h,mask); n=min(coarse.shape[1],b['mel'].shape[1]); ms=load_mel_stats(cfg['data']['mel_stats_path']); pred=denormalize_mel(D.ddim_sample(normalize_mel(coarse[:,:n],ms),h[:,:n],mask[:,:n],1),ms); ref=b['mel'][:,:n]
p0=pred[0].numpy(); r0=ref[0].numpy(); print('acoustic',mel_l1(p0,r0),mel_pearson(p0,r0)); wav=mel_to_waveform(p0,n_iter=1); print('waveform_samples',len(wav),np.isfinite(wav).all())

# Grounding control shape checks
zeeg=next(iter(dl(cfg['data']['zuco_manifest'],'test'))); x=zeeg['signal'];
for kind in ['genuine','zero','noise','temporal_permutation']:
    y=apply_control(x,kind); assert y.shape==x.shape and torch.isfinite(y).all()
y=trial_shuffle(x,zeeg['subject']); assert y.shape==x.shape

# Latent metrics across EEG/sEEG test data
def collect(path,split,mod):
    Z=[]; A=[]; IDs=[]
    for bb in dl(path,split):
        _,_,z,q=m2.encode(bb,mod); Z.append(z.detach().numpy()); A.append(bb['anchor'].numpy()); IDs.extend([str(t).lower() for t in bb['target_text']])
    return np.concatenate(Z),np.concatenate(A),np.asarray(IDs)
ez,ea,eid=collect(cfg['data']['zuco_manifest'],'test','eeg'); vz,va,vid=collect(cfg['data']['visual_manifest'],'test','eeg'); sz,sa,sid=collect(cfg['data']['swpd_manifest'],'test','seeg')
Z=np.concatenate([ez,vz,sz]); A=np.concatenate([ea,va,sa]); IDs=np.concatenate([eid,vid,sid])
# use fixed random posthoc linear map only for metric API smoke
R=rng.normal(size=(16,16)); Q=Z@R
print('latent_cka',linear_cka(Z,A)); print('latent_retrieval',retrieval(Q,A,IDs)); print('latent_cos',true_shuffled_cosine(Q,A)); print('cross_modal',cross_modal_neighborhood(np.concatenate([ez,vz]),sz,np.concatenate([ea,va]),sa))

# stats smoke
stat=pd.DataFrame({'participant':[f'p{i%5}' for i in range(30)],'trial_id':np.arange(30),'proposed':rng.normal(0.0,1,30),'comparator':rng.normal(.2,1,30)})
r=paired_participant_test(stat); r['ci']=hierarchical_bootstrap_ci(stat,200); print('stats',r,'holm',holm([.01,.03,.2]))

# Exercise the public acoustic evaluation entry points on the synthetic checkpoints.
subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_acoustic.py'),'--config',str(smoke_cfg),'--stage1',str(ck),'--diffusion',str(diff_ck),'--device','cpu','--out',str(WORK/'acoustic_eval.csv')],check=True,cwd=ROOT)
subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_diffusion_controls.py'),'--config',str(smoke_cfg),'--stage1',str(ck),'--diffusion',str(diff_ck),'--device','cpu','--out',str(WORK/'diffusion_controls.csv')],check=True,cwd=ROOT)

summary={'stage1_checkpoint':str(ck),'synthetic_zuco_n':len(pd.read_csv(cfg['data']['zuco_manifest'])),'synthetic_visual_n':len(pd.read_csv(cfg['data']['visual_manifest'])),'synthetic_swpd_n':len(pd.read_csv(cfg['data']['swpd_manifest'])),'status':'PASS'}
(WORK/'smoke_summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
