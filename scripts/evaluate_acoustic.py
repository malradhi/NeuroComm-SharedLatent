#!/usr/bin/env python
"""Evaluate SWPD spectrogram fidelity, intelligibility and optional Whisper ASR.

All waveform metrics reconstruct both prediction and reference through the same
fixed Mel-inversion + Griffin--Lim path. When a diffusion checkpoint is used,
DDIM operates in the training-normalized Mel domain and predictions are
converted back to the original log-Mel scale before paper metrics are computed.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from _common import *
from neurocomm.config import load_config
from neurocomm.models import SharedNeuroModel, DiffusionRefiner
from neurocomm.training import load_weights, move_batch
from neurocomm.metrics.acoustic import mel_l1, mel_pearson, intelligibility
from neurocomm.waveform import mel_to_waveform
from neurocomm.mel_normalization import load_mel_stats, normalize_mel, denormalize_mel
from neurocomm.utils import device_from_arg, seed_everything


def _norm_text(s):
    return ' '.join(str(s).strip().lower().split())


def _load_whisper(model_name, device):
    if not model_name:
        return None
    try:
        from transformers import pipeline
    except ImportError as e:
        raise RuntimeError('transformers is required for Whisper ASR evaluation') from e
    pipe_device = 0 if device.type == 'cuda' else -1
    return pipeline('automatic-speech-recognition', model=model_name, device=pipe_device)


def _asr(pipe, wav, sr, language='dutch'):
    if pipe is None:
        return None
    result = pipe(
        {'array': np.asarray(wav, dtype=np.float32), 'sampling_rate': sr},
        generate_kwargs={'language': language, 'task': 'transcribe'},
    )
    return _norm_text(result['text'])


p = argparse.ArgumentParser()
p.add_argument('--config', required=True)
p.add_argument('--stage1', required=True)
p.add_argument('--diffusion')
p.add_argument('--device')
p.add_argument('--seed', type=int, default=13)
p.add_argument('--split', default='test')
p.add_argument('--whisper-model', default=None,
               help='Exact fixed Whisper checkpoint. Overrides evaluation.whisper_model.')
p.add_argument('--save-wavs', action='store_true')
p.add_argument('--out', default='results/acoustic_trials.csv')
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(a.seed)
dev = device_from_arg(a.device)
model = SharedNeuroModel(cfg, False).to(dev)
load_weights(model, a.stage1, False)
model.eval()

mel_stats = None
diff = None
if a.diffusion:
    mel_stats = load_mel_stats(cfg.get('data', {}).get('mel_stats_path'))
    d = cfg['diffusion']
    diff = DiffusionRefiner(
        cfg['model']['mel_bins'], d['base_width'], d['timestep_dim'],
        cfg['model']['d_model'], d['train_steps']
    ).to(dev)
    diff.load_state_dict(torch.load(a.diffusion, map_location='cpu', weights_only=False)['model'])
    diff.eval()

whisper_name = a.whisper_model or cfg.get('evaluation', {}).get('whisper_model')
whisper = _load_whisper(whisper_name, dev)
if whisper is None:
    print('Whisper ASR: skipped (set --whisper-model to the exact checkpoint used for the paper).')

try:
    from jiwer import cer as jiwer_cer
except ImportError:
    jiwer_cer = None

wav_dir = Path('results/wavs')
if a.save_wavs:
    wav_dir.mkdir(parents=True, exist_ok=True)

rows = []
eval_cfg = cfg['evaluation']
for b in loader(cfg['data']['swpd_manifest'], a.split, 1, 0, False):
    b = move_batch(b, dev)
    with torch.no_grad():
        h, m, _, _ = model.encode(b, 'seeg')
        coarse = model.acoustic(h, m)
        n = min(coarse.shape[1], b['mel'].shape[1])
        coarse = coarse[:, :n]
        ref = b['mel'][:, :n]
        h = h[:, :n]
        m = m[:, :n]
        if diff is not None:
            coarse_n = normalize_mel(coarse, mel_stats)
            pred_n = diff.ddim_sample(coarse_n, h, m, cfg['diffusion']['ddim_steps'])
            pred = denormalize_mel(pred_n, mel_stats)
        else:
            pred = coarse

    p0 = pred[0].cpu().numpy()
    r0 = ref[0].cpu().numpy()
    pred_wav = mel_to_waveform(
        p0, sr=eval_cfg['sample_rate'], n_fft=eval_cfg['n_fft'],
        win_length=eval_cfg['win_length'], hop_length=eval_cfg['hop_length'],
        n_iter=eval_cfg['griffin_lim_iters']
    )
    ref_wav = mel_to_waveform(
        r0, sr=eval_cfg['sample_rate'], n_fft=eval_cfg['n_fft'],
        win_length=eval_cfg['win_length'], hop_length=eval_cfg['hop_length'],
        n_iter=eval_cfg['griffin_lim_iters']
    )
    intel = intelligibility(ref_wav, pred_wav, eval_cfg['sample_rate'])
    target = _norm_text(b['target_text'][0])
    hyp = _asr(whisper, pred_wav, eval_cfg['sample_rate'])
    row = {
        'sample_id': b['sample_id'][0],
        'participant': b['subject'][0],
        'target_text': target,
        'mel_l1': mel_l1(p0, r0),
        'pearson': mel_pearson(p0, r0),
        'stoi': intel['STOI'],
        'estoi': intel['eSTOI'],
    }
    if hyp is not None:
        row['whisper_text'] = hyp
        row['word_correct'] = float(hyp == target)
        if jiwer_cer is not None:
            row['cer'] = float(jiwer_cer(target, hyp))
    if a.save_wavs:
        sf.write(wav_dir / f"{b['sample_id'][0]}_pred.wav", pred_wav, eval_cfg['sample_rate'])
        sf.write(wav_dir / f"{b['sample_id'][0]}_reference_reconstructed.wav", ref_wav, eval_cfg['sample_rate'])
    rows.append(row)

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
metric_cols = [c for c in ['mel_l1', 'pearson', 'stoi', 'estoi', 'word_correct', 'cer'] if c in df]
participant = df.groupby('participant')[metric_cols].mean(numeric_only=True)
participant.to_csv(out.with_name(out.stem + '_participants.csv'))
print('trial-level:', out)
print('participant-level mean:')
print(participant.mean(numeric_only=True))
