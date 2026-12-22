# presets.py

from stdo.configs.base import STDOConfig


# =========================================================
# Main Proposed Methods
# =========================================================

PRESETS = {

    # -----------------------------------------------------
    # Main methods
    # -----------------------------------------------------

    "stdo_tanh": STDOConfig.stdo_tanh(),

    "stdo_cosh": STDOConfig.stdo_cosh(),

    # -----------------------------------------------------
    # Surrogate Ablations
    # -----------------------------------------------------

    "stdo_tanh_no_surrogate":
        STDOConfig.stdo_tanh_no_surrogate(),

    "stdo_tanh_with_kl_penalty":
        STDOConfig.stdo_tanh_with_kl_penalty(),

    "stdo_cosh_with_kl_penalty":
        STDOConfig.stdo_cosh_with_kl_penalty(),

    # -----------------------------------------------------
    # Controller Ablations
    # -----------------------------------------------------

    "stdo_tanh_fixed_c":
        STDOConfig.stdo_tanh_fixed_c(),

    "stdo_tanh_no_signal_gate":
        STDOConfig.stdo_tanh_no_signal_gate(),

    "stdo_tanh_no_soft_ref":
        STDOConfig.stdo_tanh_no_soft_ref(),

    "stdo_cosh_fixed_c":
        STDOConfig.stdo_cosh_fixed_c(),

    "stdo_cosh_no_signal_gate":
        STDOConfig.stdo_cosh_no_signal_gate(),

    # -----------------------------------------------------
    # EMA Ablations
    # -----------------------------------------------------

    "stdo_tanh_no_ema_kl":
        STDOConfig.stdo_tanh_no_ema_kl(),

    "stdo_tanh_no_ema_c":
        STDOConfig.stdo_tanh_no_ema_c(),

    "stdo_tanh_no_ema_both":
        STDOConfig.stdo_tanh_no_ema_both(),

    # -----------------------------------------------------
    # Baselines
    # -----------------------------------------------------

    "grpo":
        STDOConfig.grpo(),

    "grpo_scale2":
        STDOConfig.grpo(scale=2.0),

    "sapo":
        STDOConfig.sapo(),

    "sapo_scale2":
        STDOConfig.sapo(scale=2.0),
}


# =========================================================
# Helper Functions
# =========================================================

def get_preset(name: str) -> STDOConfig:
    """
    Load preset by name.

    Example:
        cfg = get_preset("stdo_tanh")
    """
    if name not in PRESETS:
        raise ValueError(
            f"Unknown preset '{name}'. "
            f"Available presets: {list(PRESETS.keys())}"
        )

    return PRESETS[name]


def list_presets():
    """
    Print all available presets.
    """
    for k in PRESETS:
        print(k)


# =========================================================
# Example Usage
# =========================================================

if __name__ == "__main__":

    list_presets()

    cfg = get_preset("stdo_tanh")

    print(cfg)
    print(cfg.to_dict())