from pathlib import Path
import torch


def move_batch(b, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}


def compact_state_dict(model):
    # Frozen pretrained LM is reloaded from Hugging Face; do not duplicate multi-GB weights in checkpoints.
    return {k: v for k, v in model.state_dict().items() if not k.startswith('text.lm.')}


def save_checkpoint(model, opt, epoch, path, cfg, scheduler=None, extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    obj = {'model': compact_state_dict(model), 'optimizer': opt.state_dict(), 'epoch': epoch, 'config': cfg}
    if scheduler is not None:
        obj['scheduler'] = scheduler.state_dict()
    if extra:
        obj.update(extra)
    torch.save(obj, path)


def load_weights(model, path, strict=False):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(ck['model'], strict=strict)
    return ck


def stage1_epoch(model, eeg_loader, seeg_loader, opt, device, cfg, train=True, scheduler=None):
    model.train(train)
    accum = cfg['training']['grad_accum_steps']
    amp_enabled = bool(cfg['training']['amp'] and device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    total = 0.0
    n = 0
    if train:
        opt.zero_grad(set_to_none=True)
    eit = iter(eeg_loader)
    sit = iter(seeg_loader)
    steps = max(len(eeg_loader), len(seeg_loader))
    for step in range(steps):
        try:
            e = next(eit)
        except StopIteration:
            eit = iter(eeg_loader)
            e = next(eit)
        try:
            s = next(sit)
        except StopIteration:
            sit = iter(seeg_loader)
            s = next(sit)
        e = move_batch(e, device)
        s = move_batch(s, device)
        with torch.set_grad_enabled(train), torch.amp.autocast('cuda', enabled=amp_enabled):
            out = model.forward_stage1(e, s)
            loss = (
                out['text_loss']
                + cfg['training']['lambda_mel'] * out['mel_loss']
                + cfg['training']['lambda_align'] * out['align_loss']
            )
            scaled = loss / accum
        if train:
            scaler.scale(scaled).backward()
            if (step + 1) % accum == 0 or step == steps - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['training']['grad_clip'])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
        total += float(loss.detach())
        n += 1
    return total / max(n, 1)
