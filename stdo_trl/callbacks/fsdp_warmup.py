import torch
from transformers import TrainerCallback


class FSDPRootWarmupCallback(TrainerCallback):
    """Tiny forward on the FSDP root before TRL's vLLM weight sync touches child modules."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.done = False

    def on_train_begin(self, args, state, control, **kwargs):
        if self.done:
            return
        self.done = True
        wrapped = getattr(self.trainer, "model_wrapped", None)
        if wrapped is None:
            return
        try:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        except Exception:
            return
        if not isinstance(wrapped, FSDP):
            return

        device = self.trainer.accelerator.device
        ids = torch.ones((1, 8), dtype=torch.long, device=device)
        was_training = wrapped.training
        wrapped.eval()
        with torch.no_grad():
            wrapped(input_ids=ids, attention_mask=torch.ones_like(ids))
        wrapped.train(was_training)

        if self.trainer.accelerator.is_main_process:
            print("[fsdp-warmup] root forward done", flush=True)