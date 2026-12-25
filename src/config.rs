//! Model hyperparameters read from the container header.

use anyhow::{Result, ensure};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_layers_per_attn_res_block: usize,
    pub sconv_kernel_size: usize,
    pub unpadded_vocab_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub rms_norm_eps: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub log_scaling_alpha: f32,
    pub log_scaling_n_floor: f32,
    pub final_logit_softcapping: f32,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub loop_config: LoopConfig,
}

/// One execution of a physical layer; looped layers run once per pass with their own cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pass {
    pub layer: usize,
    /// Which trip through the loop this is; `None` outside the loop.
    pub loop_pass: Option<usize>,
}

impl Config {
    pub fn from_header(header_config: &serde_json::Value) -> Result<Self> {
        let config: Self = serde_json::from_value(header_config["text_config"].clone())?;
        // The packing and the kernels are specialised to this geometry.
        ensure!(
            config.hidden_size == 2304
                && config.num_attention_heads == 24
                && config.num_key_value_heads == 8
                && config.head_dim == 128
                && config.d_rel == 16
                && config.rel_extent == 1024
                && config.sliding_window_size == 1024
                && config.intermediate_size == 1152
                && config.n_routed_experts == 128
                && config.num_experts_per_tok == 8
                && config.sconv_kernel_size == 4
                && config.n_layers_per_attn_res_block == 6,
            "unsupported model geometry"
        );
        let l = &config.loop_config;
        ensure!(
            l.core_start == 6
                && l.core_end == 18
                && l.num_passes == 3
                && config.num_hidden_layers == 24,
            "unsupported loop layout"
        );
        Ok(config)
    }

    pub fn is_local(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    /// Execution order of all layer passes (48 for Neutrino-2).
    pub fn passes(&self) -> Vec<Pass> {
        let l = &self.loop_config;
        let outer = |layer| Pass { layer, loop_pass: None };
        (0..l.core_start)
            .map(outer)
            .chain((0..l.num_passes).flat_map(|p| {
                (l.core_start..l.core_end).map(move |layer| Pass { layer, loop_pass: Some(p) })
            }))
            .chain((l.core_end..self.num_hidden_layers).map(outer))
            .collect()
    }

    /// Attention temperature growth of the full-attention layers at `position`.
    pub fn log_scale(&self, position: usize) -> f32 {
        let ratio = (position as f32 + 1.0) / self.log_scaling_n_floor;
        1.0 + self.log_scaling_alpha * ratio.max(1.0).ln()
    }
}
