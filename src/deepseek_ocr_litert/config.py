"""Configuration for Unlimited-SVG / DeepSeek-OCR decoder architecture."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class UnlimitedSVGDecoderConfig:
    """Exact decoder hyperparameters verified from baidu/Unlimited-SVG/config.json
    and configuration_deepseek_v2.py (revision 63a509cb).
    """

    vocab_size: int = 129280
    hidden_size: int = 1280
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int = 10
    head_dim: int = 128
    intermediate_size: int = 6848
    moe_intermediate_size: int = 896
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    num_experts_per_tok: int = 6
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    scoring_func: str = "softmax"
    topk_method: str = "greedy"
    norm_topk_prob: bool = False
    routed_scaling_factor: float = 1.0
    use_mla: bool = False
    attention_bias: bool = False
    max_position_embeddings: int = 32768
    export_max_seq_len: int = 8192
    bos_token_id: int = 0
    eos_token_id: int = 1

    @property
    def shared_intermediate_size(self) -> int:
        return self.moe_intermediate_size * self.n_shared_experts
