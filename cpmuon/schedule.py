"""The learning-rate schedule used in every experiment: linear warmup, then cosine decay to a floor."""
import math


def warmup_cosine(step: int, total_steps: int, peak: float, warmup_frac: float = 0.1, final_frac: float = 0.1) -> float:
    w = max(1, int(warmup_frac * total_steps))
    if step < w:
        return peak * (step + 1) / w
    r = (step - w) / max(1, total_steps - w)
    return peak * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * r)))


def warmup_cosine_lambda(total_steps: int, warmup_frac: float = 0.1, final_frac: float = 0.1):
    """Multiplier function for ``torch.optim.lr_scheduler.LambdaLR``."""
    return lambda step: warmup_cosine(step, total_steps, 1.0, warmup_frac, final_frac)
