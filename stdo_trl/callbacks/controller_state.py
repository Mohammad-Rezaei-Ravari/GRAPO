import json
import os

from transformers import TrainerCallback

FILENAME = "stdo_controller_state.json"
_FLOAT_KEYS = (
    "kl_ema", "u_c", "c_bar", "v_hat", "u_state_kl",
    "u_state_clip", "prev_adv_std",
)
_INT_KEYS = ("step_idx", "soft_ref_steps", "v_hat_step")
_BOOL_KEYS = ("soft_ref_active",)


def save_controller_state(cfg, directory):
    os.makedirs(directory, exist_ok=True)
    data = {}
    for key in _FLOAT_KEYS:
        if hasattr(cfg, key):
            data[key] = float(getattr(cfg, key))
    for key in _INT_KEYS:
        if hasattr(cfg, key):
            data[key] = int(getattr(cfg, key))
    for key in _BOOL_KEYS:
        if hasattr(cfg, key):
            data[key] = bool(getattr(cfg, key))
    with open(os.path.join(directory, FILENAME), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_controller_state(cfg, directory):
    path = os.path.join(directory, FILENAME)
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for key, value in data.items():
        if key in _INT_KEYS:
            value = int(value)
        elif key in _BOOL_KEYS:
            value = bool(value)
        elif key in _FLOAT_KEYS:
            value = float(value)
        else:
            continue
        setattr(cfg, key, value)
    return True


class ControllerStateCallback(TrainerCallback):
    def __init__(self, stdo_config):
        self.cfg = stdo_config

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            save_controller_state(
                self.cfg,
                os.path.join(args.output_dir, f"checkpoint-{state.global_step}"),
            )
