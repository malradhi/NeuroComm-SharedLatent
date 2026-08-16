from functools import lru_cache
import numpy as np
import librosa


@lru_cache(maxsize=8)
def _mel_pinv(sr, n_fft, n_mels):
    basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, norm='slaney')
    return np.linalg.pinv(basis).astype(np.float64)


def mel_to_waveform(
    log_mel,
    sr=16000,
    n_fft=1024,
    win_length=400,
    hop_length=160,
    n_iter=64,
    log_clip=(-20.0, 10.0),
):
    """Deterministically invert log-Mel magnitudes and reconstruct with Griffin--Lim.

    """
    x = np.asarray(log_mel, dtype=np.float64)
    x = np.nan_to_num(x, nan=log_clip[0], posinf=log_clip[1], neginf=log_clip[0])
    x = np.clip(x, log_clip[0], log_clip[1])
    mel = np.exp(x.T)
    pinv = _mel_pinv(sr, n_fft, mel.shape[0])
    mag = np.maximum(pinv @ mel, 0.0)
    wav = librosa.griffinlim(
        mag,
        n_iter=n_iter,
        hop_length=hop_length,
        win_length=win_length,
        n_fft=n_fft,
        init='random',
        random_state=0,
    )
    return np.asarray(wav, dtype=np.float32)
