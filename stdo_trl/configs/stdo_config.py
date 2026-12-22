"""TRL-side training arguments.

Algorithmic STDO fields intentionally live in ``stdo.configs.base.STDOConfig``.
Keeping a second copy here previously allowed the two configuration objects to
silently disagree.
"""

from dataclasses import dataclass
from trl import GRPOConfig


@dataclass
class STDOTrainerConfig(GRPOConfig):
    """GRPOConfig plus experiment metadata only.

    ``num_iterations``, ``generation_batch_size``, ``beta`` and all other TRL
    arguments are inherited from GRPOConfig. STDO objective/controller options
    are passed separately through STDOConfig.
    """

    experiment_group: str = "G1_main"
    experiment_name: str = "stdo_tanh"
    seed_value: int = 42
