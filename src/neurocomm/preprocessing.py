import numpy as np
from scipy import signal
import librosa

def lowpass_zero_phase(x, fs, cutoff=40.0):
    sos=signal.butter(6, cutoff, btype='lowpass', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)

def hfa_envelope(x, fs=1024, low=70, high=170, line_freq=50, window_ms=50, hop_ms=10):
    y=np.asarray(x,dtype=np.float64)
    for f in np.arange(line_freq, high+line_freq, line_freq):
        if f >= fs/2: break
        b,a=signal.iirnotch(f, 30, fs); y=signal.filtfilt(b,a,y,axis=-1)
    sos=signal.butter(4,[low, min(high,fs/2-1)],btype='bandpass',fs=fs,output='sos'); y=signal.sosfiltfilt(sos,y,axis=-1)
    env=np.abs(signal.hilbert(y,axis=-1)); win=max(1,round(window_ms*fs/1000)); hop=max(1,round(hop_ms*fs/1000))
    starts=np.arange(0,max(1,env.shape[-1]-win+1),hop); feat=np.stack([env[...,s:s+win].mean(-1) for s in starts],axis=-1)
    return feat.astype(np.float32)

def log_mel(audio, sr=16000, n_fft=1024, win_length=400, hop_length=160, n_mels=80):
    S=librosa.feature.melspectrogram(y=np.asarray(audio,dtype=np.float32),sr=sr,n_fft=n_fft,win_length=win_length,hop_length=hop_length,n_mels=n_mels,power=1.0)
    return np.log(np.maximum(S,1e-5)).T.astype(np.float32)

def zscore_train_apply(train_arrays, arrays, eps=1e-8):
    cat=np.concatenate(train_arrays,axis=-1); mu=cat.mean(-1,keepdims=True); sd=cat.std(-1,keepdims=True)
    return [((x-mu)/(sd+eps)).astype(np.float32) for x in arrays], mu, sd

def normalize_coords(coords, eps=1e-8):
    c=np.asarray(coords,dtype=np.float32); return (c-c.mean(0,keepdims=True))/(c.std(0,keepdims=True)+eps)
