import numpy as np
from torch.optim.lr_scheduler import LambdaLR, _LRScheduler
from torch.optim.lr_scheduler import ReduceLROnPlateau

class WarmCosineScheduler(_LRScheduler):

    def __init__(self, optimizer, base_value, final_value, total_iters, warmup_iters=0, start_warmup_value=0, ):
        self.final_value = final_value
        self.total_iters = total_iters
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

        iters = np.arange(total_iters - warmup_iters)
        schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))
        self.schedule = np.concatenate((warmup_schedule, schedule))

        super(WarmCosineScheduler, self).__init__(optimizer)

    def get_lr(self):
        if self.last_epoch >= self.total_iters:
            return [self.final_value for base_lr in self.base_lrs]
        else:
            return [self.schedule[self.last_epoch] for base_lr in self.base_lrs]


class WarmLinearScheduler(LambdaLR):
    """Warm up and decay linearly over the planned optimizer updates."""

    def __init__(self, optimizer, total_iters):
        if total_iters < 1:
            raise ValueError("WarmLinearScheduler requires at least one training batch.")

        warmup_iters = min(100, total_iters // 10)
        decay_iters = max(1, total_iters - warmup_iters - 1)
        min_factor = 0.1

        def lr_factor(step):
            if step < warmup_iters:
                return min_factor + (1 - min_factor) * step / warmup_iters

            progress = min(1.0, (step - warmup_iters) / decay_iters)
            return min_factor + (1 - min_factor) * (1 - progress)

        super().__init__(optimizer, lr_lambda=lr_factor)
