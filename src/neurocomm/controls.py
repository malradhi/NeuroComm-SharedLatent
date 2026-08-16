import torch


def apply_control(signal, kind, time_mask=None, block_size=50):
    """Apply a neural-input control while respecting padded sequence lengths.

    """
    x = signal.clone()
    if time_mask is None:
        time_mask = torch.ones(signal.shape[0], signal.shape[-1], dtype=torch.bool, device=signal.device)
    valid = time_mask[:, None, :]

    if kind == 'genuine':
        return x
    if kind == 'zero':
        return torch.zeros_like(x)
    if kind == 'noise':
        noise = torch.randn_like(x)
        return torch.where(valid, noise, torch.zeros_like(noise))
    if kind == 'temporal_permutation':
        out = torch.zeros_like(x)
        for b in range(x.shape[0]):
            length = int(time_mask[b].sum().item())
            if length <= 0:
                continue
            src = x[b, :, :length]
            chunks = [src[:, i:i + block_size] for i in range(0, length, block_size)]
            order = torch.randperm(len(chunks), device=x.device)
            out[b, :, :length] = torch.cat([chunks[int(i)] for i in order], dim=-1)[:, :length]
        return out
    raise ValueError(kind)


def trial_shuffle(signal, subjects):
    """Legacy within-batch shuffle helper.

    """
    out = signal.clone()
    for s in set(subjects):
        idx = [i for i, v in enumerate(subjects) if v == s]
        if len(idx) > 1:
            perm = torch.tensor(idx, device=signal.device)[torch.randperm(len(idx), device=signal.device)]
            out[idx] = signal[perm]
    return out
