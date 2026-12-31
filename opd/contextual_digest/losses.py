"""Token-level reverse-KL distillation."""
import torch


def relay_token_losses(student_log_probs, old_log_probs, teacher_log_probs, clip_ratio=0.2):
    """PPO surrogate. Only the current student log probabilities carry gradients."""
    if student_log_probs.ndim != 1 or not (student_log_probs.shape == old_log_probs.shape == teacher_log_probs.shape):
        raise ValueError("Expected aligned response log probabilities")
    if not 0 < clip_ratio < 1:
        raise ValueError("Invalid clipping interval")
    old = old_log_probs.detach()
    advantage = teacher_log_probs.detach() - old
    ratio = (student_log_probs - old).exp()
    bounded = ratio.clamp(1 - clip_ratio, 1 + clip_ratio)
    losses = -torch.minimum(ratio * advantage, bounded * advantage)
    if not torch.isfinite(losses).all():
        raise FloatingPointError("Non-finite token loss")
    return losses
