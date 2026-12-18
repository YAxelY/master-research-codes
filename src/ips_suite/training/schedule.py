"""Learning-rate schedule, identical to the original IPS code"""

import math


def adjust_learning_rate(n_epoch_warmup, n_epoch, max_lr, optimizer, n_step_epoch, step):
    max_steps    = int(n_epoch * n_step_epoch)
    warmup_steps = int(n_epoch_warmup * n_step_epoch)
    if step < warmup_steps:
        lr = max_lr * step / max(warmup_steps, 1)
    else:
        s = step - warmup_steps
        m = max(max_steps - warmup_steps, 1)
        q = 0.5 * (1 + math.cos(math.pi * s / m))
        end_lr = max_lr * 0.001
        lr = max_lr * q + end_lr * (1 - q)
    # every group follows the schedule, times its own 'lr_mult' (1 if absent:
    # a single group, as in the original code; CountNet's head has its own)
    for g in optimizer.param_groups:
        g['lr'] = lr * g.get('lr_mult', 1.0)
    return lr
