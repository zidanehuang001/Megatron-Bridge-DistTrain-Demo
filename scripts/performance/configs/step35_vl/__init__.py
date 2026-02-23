try:
    import megatron.bridge  # noqa: F401

    HAVE_MEGATRON_BRIDGE = True
except ModuleNotFoundError:
    HAVE_MEGATRON_BRIDGE = False

if HAVE_MEGATRON_BRIDGE:
    from .step35_vl_pretrain import (
        step35_vl_196b_a11b_pretrain_config_b200,
        step35_vl_196b_a11b_pretrain_config_gb200,
        step35_vl_196b_a11b_pretrain_config_h100,
    )

from .step35_vl_workload_base_configs import (
    STEP35_VL_196B_A11B_PRETRAIN_CONFIG_B200_BF16,
    STEP35_VL_196B_A11B_PRETRAIN_CONFIG_GB200_BF16,
    STEP35_VL_196B_A11B_PRETRAIN_CONFIG_H100_BF16,
)

__all__ = [
    "STEP35_VL_196B_A11B_PRETRAIN_CONFIG_GB200_BF16",
    "STEP35_VL_196B_A11B_PRETRAIN_CONFIG_B200_BF16",
    "STEP35_VL_196B_A11B_PRETRAIN_CONFIG_H100_BF16",
]

if HAVE_MEGATRON_BRIDGE:
    __all__.extend(
        [
            "step35_vl_196b_a11b_pretrain_config_gb200",
            "step35_vl_196b_a11b_pretrain_config_b200",
            "step35_vl_196b_a11b_pretrain_config_h100",
        ]
    )
