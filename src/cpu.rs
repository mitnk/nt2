//! Reference engine: a direct, single-token transcription of the looped Inkling-2 forward pass.
//!
//! It favours clarity over speed and exists to define correct results for the Metal engine.

use std::path::Path;

use anyhow::{Result, ensure};
use half::f16;
use rayon::prelude::*;

use crate::{
    codec::{self, Codebook, NormalFloat, Rotation, dot, nf_matvec, trellis_tile_bytes},
    config::{Config, Pass},
    container::Container,
    embedding::Embedding,
};

const HIDDEN: usize = 2304;
const ATTN: usize = 3072;
const HEADS: usize = 24;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const KV_DIM: usize = KV_HEADS * HEAD_DIM;
const D_REL: usize = 16;
const REL_EXTENT: usize = 1024;
const FFN: usize = 1152;
const EXPERTS: usize = 128;
/// Inputs a kernel-4 causal convolution remembers.
const CONV_HISTORY: usize = 3;

/// `x * rsqrt(mean(x^2) + eps)`, optionally times a learned weight.
pub(crate) fn rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let scale = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    match weight {
        Some(w) => x.iter().zip(w).map(|(x, w)| x * scale * w).collect(),
        None => x.iter().map(|x| x * scale).collect(),
    }
}

/// Shrinks `v` to L2 norm `threshold` if it is longer.
fn l2_clip(v: &mut [f32], threshold: f32) {
    let scale = (threshold / (dot(v, v).sqrt() + 1e-6)).min(1.0);
    v.iter_mut().for_each(|x| *x *= scale);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softmax(v: &mut [f32]) {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    v.iter_mut().for_each(|x| *x = (*x - max).exp());
    let sum: f32 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= sum);
}

fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|row| dot(row, x)).collect()
}

fn matvec_f16(w: &[f16], x: &[f32]) -> Vec<f32> {
    w.par_chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(w, x)| w.to_f32() * x).sum())
        .collect()
}

struct NfMatrix<'a> {
    format: NormalFloat,
    payload: &'a [u8],
    scales: &'a [f16],
    rows: usize,
}

impl NfMatrix<'_> {
    fn mul(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; self.rows];
        nf_matvec(self.format, self.payload, self.scales, x, &mut out);
        out
    }
}

/// Low-rank correction `A B x` on the unrotated input.
struct LowRank<'a> {
    a: &'a [f16],
    b: &'a [f16],
}

impl LowRank<'_> {
    fn add_to(&self, x: &[f32], out: &mut [f32]) {
        let correction = matvec_f16(self.a, &matvec_f16(self.b, x));
        out.iter_mut().zip(correction).for_each(|(o, c)| *o += c);
    }
}

/// Key or value convolution: fixed taps, or taps predicted from the projection input.
enum KvConv<'a> {
    Static(&'a [f32]),
    Dynamic { taps: &'a [f32], proj: &'a [f32] },
}

struct Gate<'a> {
    down: &'a [f16],
    forget: &'a [f16],
    message: &'a [f16],
}

impl Gate<'_> {
    fn apply(&self, x: &[f32], message: &[f32], eps: f32) -> Vec<f32> {
        let joint = [rms_norm(x, None, eps), rms_norm(message, None, eps)].concat();
        let z = matvec_f16(self.down, &joint);
        let (forget, gate) = (matvec_f16(self.forget, &z), matvec_f16(self.message, &z));
        (0..HIDDEN).map(|i| (1.0 - forget[i].tanh()) * x[i] + gate[i].tanh() * message[i]).collect()
    }
}

struct Layer<'a> {
    rot_attn: Rotation,
    rot_out: Rotation,
    rot_gate_up: Rotation,
    rot_down: Rotation,
    q: NfMatrix<'a>,
    out_gate: NfMatrix<'a>,
    rel: NfMatrix<'a>,
    k: NfMatrix<'a>,
    v: NfMatrix<'a>,
    o: NfMatrix<'a>,
    q_low_rank: Option<LowRank<'a>>,
    o_low_rank: Option<LowRank<'a>>,
    /// One query (shared) or three (query, key, value inputs); absent in layer 0.
    attn_query: Option<&'a [f32]>,
    mlp_query: &'a [f32],
    /// One weight shared by q/k/v, or three.
    input_norms: Vec<&'a [f32]>,
    mlp_norm: &'a [f32],
    k_conv: KvConv<'a>,
    v_conv: KvConv<'a>,
    attn_conv: &'a [f32],
    mlp_conv: &'a [f32],
    q_scale: &'a [f32],
    rel_scale: &'a [f32],
    rel_proj: &'a [f32],
    sink: &'a [f32],
    router: &'a [f16],
    router_bias: &'a [f32],
    /// Per expert: gate-up rate, down rate, gate-up offset, down offset.
    expert_meta: &'a [u32],
    gate_up: &'a [u8],
    gate_up_scale: &'a [f16],
    down: &'a [u8],
    down_scale: &'a [f16],
    /// Message gates for the q, k, v and MLP inputs of looped layers.
    gates: Vec<Gate<'a>>,
    local: bool,
}

fn rotation(
    c: &Container,
    prefix: &str,
    name: &str,
    len: usize,
    blocks: usize,
) -> Result<Rotation> {
    Ok(Rotation {
        signs: c.tensor(&format!("{prefix}sg.{name}"), len)?.to_vec(),
        q: c.tensor(&format!("{prefix}Q.{name}"), blocks * blocks)?.to_vec(),
    })
}

impl<'a> Layer<'a> {
    fn load(c: &'a Container, index: usize) -> Result<Self> {
        let p = format!("L{index:02}.");
        let s = format!("side.layers.{index}.");
        let nf = |name: &str, rows: usize, cols: usize| -> Result<NfMatrix<'a>> {
            let payload_name = format!("{p}attn.{name}.pay");
            let payload = c.tensor::<u8>(&payload_name, c.entry(&payload_name)?.nbytes)?;
            // The bit width follows from the payload size.
            let format = match payload.len() * 8 / (rows * cols) {
                4 => NormalFloat::Nf4G128,
                5 => NormalFloat::Nf5G64,
                bits => anyhow::bail!("{payload_name}: unsupported width {bits}"),
            };
            let scales =
                c.tensor(&format!("{p}attn.{name}.sc"), rows * cols / format.group_cols())?;
            Ok(NfMatrix { format, payload, scales, rows })
        };
        let low_rank = |name: &str, rows: usize, cols: usize| -> Result<Option<LowRank<'a>>> {
            let (a, b) = (format!("{p}attn.{name}.eora_A"), format!("{p}attn.{name}.eora_B"));
            if !c.contains(&a) {
                return Ok(None);
            }
            Ok(Some(LowRank { a: c.tensor(&a, rows * 32)?, b: c.tensor(&b, 32 * cols)? }))
        };
        let side = |name: &str, len: usize| c.tensor::<f32>(&format!("{s}{name}"), len);
        let local = c.config.is_local(index);
        let conv = |name: &str| -> Result<KvConv<'a>> {
            Ok(if local {
                KvConv::Static(side(&format!("self_attn.{name}.sconv.conv1d.weight"), KV_DIM * 4)?)
            } else {
                KvConv::Dynamic {
                    taps: side(&format!("self_attn.{name}.sconv.static_weight"), 4 * KV_DIM)?,
                    proj: side(
                        &format!("self_attn.{name}.sconv.weight_proj.weight"),
                        KV_HEADS * 4 * HIDDEN,
                    )?,
                }
            })
        };
        let looped = &c.config.loop_config;
        let gates = if (looped.core_start..looped.core_end).contains(&index) {
            ["q", "k", "v", "mlp"]
                .iter()
                .map(|g| {
                    let t =
                        |n: &str, len| c.tensor(&format!("{s}{g}_message_gate.{n}.weight"), len);
                    Ok(Gate {
                        down: t("down_proj", 64 * 2 * HIDDEN)?,
                        forget: t("forget_gate_proj", HIDDEN * 64)?,
                        message: t("message_gate_proj", HIDDEN * 64)?,
                    })
                })
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let pay = |name: &str| {
            let name = format!("{p}moe.{name}");
            c.tensor::<u8>(&name, c.entry(&name)?.nbytes)
        };
        let norms: &[&str] = if local {
            &["input_layernorm.weight"]
        } else {
            &["q_input_layernorm.weight", "k_input_layernorm.weight", "v_input_layernorm.weight"]
        };
        Ok(Self {
            rot_attn: rotation(c, &p, "attn_in", HIDDEN, 9)?,
            rot_out: rotation(c, &p, "o_in", ATTN, 3)?,
            rot_gate_up: rotation(c, &p, "gu", HIDDEN, 9)?,
            rot_down: rotation(c, &p, "dn", FFN, 9)?,
            q: nf("q", ATTN, HIDDEN)?,
            out_gate: nf("og", ATTN, HIDDEN)?,
            rel: nf("rel", HEADS * D_REL, HIDDEN)?,
            k: nf("k", KV_DIM, HIDDEN)?,
            v: nf("v", KV_DIM, HIDDEN)?,
            o: nf("o", HIDDEN, ATTN)?,
            q_low_rank: low_rank("q", ATTN, HIDDEN)?,
            o_low_rank: low_rank("o", HIDDEN, ATTN)?,
            attn_query: if index == 0 {
                None
            } else {
                Some(side("attention_input.query", if local { HIDDEN } else { 3 * HIDDEN })?)
            },
            mlp_query: side("mlp_input.query", HIDDEN)?,
            input_norms: norms.iter().map(|n| side(n, HIDDEN)).collect::<Result<_>>()?,
            mlp_norm: side("post_attention_layernorm.weight", HIDDEN)?,
            k_conv: conv("k_proj")?,
            v_conv: conv("v_proj")?,
            attn_conv: side("post_attention_convolution.conv1d.weight", HIDDEN * 4)?,
            mlp_conv: side("post_mlp_convolution.conv1d.weight", HIDDEN * 4)?,
            q_scale: side("self_attn.q_proj.norm.scale", ATTN)?,
            rel_scale: side("self_attn.relative_position_bias.norm.scale", HEADS * D_REL)?,
            rel_proj: side("self_attn.relative_position_bias.proj", D_REL * REL_EXTENT)?,
            sink: side("self_attn.sink_proj.weight", HEADS * HIDDEN)?,
            router: c.tensor(&format!("{s}mlp.gate.weight"), EXPERTS * HIDDEN)?,
            router_bias: &c.tensor("router_bias", 24 * EXPERTS)?[index * EXPERTS..][..EXPERTS],
            expert_meta: c.tensor(&format!("{p}moe.meta"), EXPERTS * 4)?,
            gate_up: pay("gu_pay")?,
            gate_up_scale: c.tensor(&format!("{p}moe.gu_al"), EXPERTS * HIDDEN)?,
            down: pay("dn_pay")?,
            down_scale: c.tensor(&format!("{p}moe.dn_al"), EXPERTS * HIDDEN)?,
            gates,
            local,
        })
    }
}

/// Last three inputs of a causal convolution, oldest first.
#[derive(Clone)]
struct ConvState(Vec<f32>);

impl ConvState {
    fn new(channels: usize) -> Self {
        Self(vec![0.0; CONV_HISTORY * channels])
    }

    fn at(&self, lag: usize, channel: usize) -> f32 {
        self.0[(CONV_HISTORY - lag) * (self.0.len() / CONV_HISTORY) + channel]
    }

    fn push(&mut self, x: &[f32]) {
        self.0.copy_within(x.len().., 0);
        self.0[(CONV_HISTORY - 1) * x.len()..].copy_from_slice(x);
    }

    /// `(x + sum_lag w[c][3 - lag] x[t - lag]) / sqrt(5)`.
    fn run(&mut self, weight: &[f32], x: &[f32]) -> Vec<f32> {
        let out = x.iter().zip(weight.chunks_exact(4)).enumerate().map(|(c, (&x0, w))| {
            let past: f32 = (1..=CONV_HISTORY).map(|lag| w[3 - lag] * self.at(lag, c)).sum();
            (x0 + w[3] * x0 + past) / 5f32.sqrt()
        });
        let out = out.collect();
        self.push(x);
        out
    }

    fn run_kv(&mut self, conv: &KvConv, input: &[f32], x: &[f32]) -> Vec<f32> {
        let (taps, proj) = match conv {
            KvConv::Static(weight) => return self.run(weight, x),
            KvConv::Dynamic { taps, proj } => (taps, proj),
        };
        let dynamic = matvec(proj, input);
        let out = (0..KV_DIM).map(|c| {
            let tap = |lag: usize| taps[lag * KV_DIM + c] + dynamic[c / HEAD_DIM * 4 + lag];
            let past: f32 = (1..=CONV_HISTORY).map(|lag| tap(lag) * self.at(lag, c)).sum();
            (x[c] + tap(0) * x[c] + past) / 3.0
        });
        let out = out.collect();
        self.push(x);
        out
    }
}

/// Recurrent state of one layer pass.
struct PassState {
    k: Vec<f32>,
    v: Vec<f32>,
    k_conv: ConvState,
    v_conv: ConvState,
    attn_conv: ConvState,
    mlp_conv: ConvState,
}

/// Attention over the RMS-normalised `states` with fixed learned queries.
fn mix_states(states: &[&[f32]], query: &[f32]) -> Vec<f32> {
    let normed: Vec<_> = states.iter().map(|s| rms_norm(s, None, 1e-6)).collect();
    let mut weights: Vec<f32> =
        normed.iter().map(|s| dot(s, query) / (HIDDEN as f32).sqrt()).collect();
    softmax(&mut weights);
    let mut out = vec![0.0; HIDDEN];
    for (s, w) in normed.iter().zip(weights) {
        out.iter_mut().zip(s).for_each(|(o, x)| *o += w * x);
    }
    out
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

struct Head<'a> {
    query: &'a [f32],
    norm: &'a [f32],
    rot: Rotation,
    t1: NfMatrix<'a>,
    t2: NfMatrix<'a>,
    t3: (&'a [u8], &'a [f16]),
    t0: &'a [f16],
    row_of_token: &'a [u32],
    codebook: Codebook,
}

pub struct CpuEngine<'a> {
    config: &'a Config,
    layers: Vec<Layer<'a>>,
    passes: Vec<Pass>,
    states: Vec<PassState>,
    embedding: Embedding<'a>,
    head: Head<'a>,
    message_query: &'a [f32],
    expert_codebook: Codebook,
    position: usize,
}

impl<'a> CpuEngine<'a> {
    pub fn new(c: &'a Container) -> Result<Self> {
        let vocab = c.config.unpadded_vocab_size;
        let meta = c.head_meta;
        ensure!(meta.n4 + meta.n3 + meta.nt + meta.n0 == vocab, "head tiers do not cover vocab");
        let all = |name: &str| c.tensor::<u8>(name, c.entry(name)?.nbytes);
        let nf = |tier: &str, format: NormalFloat, rows: usize| -> Result<NfMatrix<'a>> {
            let scales = c.tensor(&format!("head.{tier}_sc"), rows * HIDDEN / 128)?;
            Ok(NfMatrix { format, payload: all(&format!("head.{tier}_pay"))?, scales, rows })
        };
        let config = &c.config;
        let passes = config.passes();
        let states = passes
            .iter()
            .map(|_| PassState {
                k: Vec::new(),
                v: Vec::new(),
                k_conv: ConvState::new(KV_DIM),
                v_conv: ConvState::new(KV_DIM),
                attn_conv: ConvState::new(HIDDEN),
                mlp_conv: ConvState::new(HIDDEN),
            })
            .collect();
        let single = |prefix: &str| -> Result<Rotation> {
            Ok(Rotation {
                signs: c.tensor(&format!("{prefix}.sg"), HIDDEN)?.to_vec(),
                q: c.tensor(&format!("{prefix}.Q"), 81)?.to_vec(),
            })
        };
        Ok(Self {
            layers: (0..config.num_hidden_layers)
                .map(|i| Layer::load(c, i))
                .collect::<Result<_>>()?,
            passes,
            states,
            embedding: Embedding::new(c)?,
            head: Head {
                query: c.tensor("side.final_input.query", HIDDEN)?,
                norm: c.tensor("side.norm.weight", HIDDEN)?,
                rot: single("head")?,
                t1: nf("t1", NormalFloat::Nf4G128, meta.n4)?,
                t2: nf("t2", NormalFloat::Nf3G128, meta.n3)?,
                t3: (all("head.t3_pay")?, c.tensor("head.t3_al", meta.nt)?),
                t0: c.tensor("head.t0_w", meta.n0 * HIDDEN)?,
                row_of_token: c.tensor("head.inv_perm", vocab)?,
                codebook: Codebook::new(c.tensor("vocab_cb128k", 16384 * 4)?),
            },
            message_query: c.tensor("side.message_input.query", 12 * 4 * HIDDEN)?,
            expert_codebook: Codebook::new(c.tensor("exp_cb128k", 16384 * 4)?),
            config,
            position: 0,
        })
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// Runs one token through all passes and returns its final hidden state (before the head).
    pub fn step(&mut self, token: u32) -> Vec<f32> {
        let loop_start = self.config.loop_config.core_start;
        let block = self.config.n_layers_per_attn_res_block;
        let mut hidden = self.embedding.embed(token);
        // Hidden states entering each finished block of six layers.
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut loop_entry = (Vec::new(), Vec::new());
        let mut message_states: Vec<Vec<f32>> = Vec::new();
        for index in 0..self.passes.len() {
            let Pass { layer, loop_pass } = self.passes[index];
            if layer == loop_start {
                match loop_pass {
                    Some(0) => loop_entry = (hidden.clone(), blocks.clone()),
                    _ => {
                        // Later passes restart from the loop entry and read what the previous
                        // pass produced: its inner block states and its output.
                        message_states = blocks.split_off(loop_entry.1.len() + 1);
                        message_states.push(hidden);
                        (hidden, blocks) = loop_entry.clone();
                    }
                }
            }
            let messages = loop_pass.filter(|&p| p > 0).map(|_| {
                let states: Vec<_> = message_states.iter().map(Vec::as_slice).collect();
                let queries = &self.message_query[(layer - loop_start) * 4 * HIDDEN..];
                std::array::from_fn(|m| mix_states(&states, &queries[m * HIDDEN..][..HIDDEN]))
            });
            let boundary = layer % block == 0;
            let next = self.layer_pass(index, layer, &hidden, &mut blocks, boundary, messages);
            hidden = next;
        }
        self.position += 1;
        let mut states: Vec<_> = blocks.iter().map(Vec::as_slice).collect();
        states.push(&hidden);
        let mixed = mix_states(&states, self.head.query);
        rms_norm(&mixed, Some(self.head.norm), self.config.rms_norm_eps)
    }

    fn layer_pass(
        &mut self,
        index: usize,
        layer: usize,
        hidden: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        boundary: bool,
        messages: Option<[Vec<f32>; 4]>,
    ) -> Vec<f32> {
        let l = &self.layers[layer];
        let eps = self.config.rms_norm_eps;
        let with_partial = |blocks: &[Vec<f32>], partial: &[f32], query: &[f32]| {
            let mut states: Vec<_> = blocks.iter().map(Vec::as_slice).collect();
            states.push(partial);
            mix_states(&states, query)
        };

        let mut inputs: Vec<Vec<f32>> = match l.attn_query {
            None => vec![hidden.to_vec()],
            Some(q) => q.chunks_exact(HIDDEN).map(|q| with_partial(blocks, hidden, q)).collect(),
        };
        if let Some(messages) = &messages {
            inputs.resize(3, inputs[0].clone());
            for ((x, gate), message) in inputs.iter_mut().zip(&l.gates).zip(messages) {
                *x = gate.apply(x, message, eps);
            }
        }
        let normed: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(i, x)| rms_norm(x, Some(l.input_norms[i % l.input_norms.len()]), eps))
            .collect();
        let pick = |i: usize| &normed[i % normed.len()];
        let attn = attention(
            l,
            self.config,
            &mut self.states[index],
            self.position,
            [pick(0), pick(1), pick(2)],
        );
        let attn = self.states[index].attn_conv.run(l.attn_conv, &attn);

        let residual = if boundary {
            blocks.push(hidden.to_vec());
            attn
        } else {
            add(hidden, &attn)
        };
        let mut x = with_partial(blocks, &residual, l.mlp_query);
        if let Some(messages) = &messages {
            x = l.gates[3].apply(&x, &messages[3], eps);
        }
        let x = rms_norm(&x, Some(l.mlp_norm), eps);
        let mlp = moe(l, self.config, &self.expert_codebook, &x);
        let mlp = self.states[index].mlp_conv.run(l.mlp_conv, &mlp);
        add(&residual, &mlp)
    }

    /// Logits over the vocabulary for a hidden state returned by [`Self::step`].
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let h = &self.head;
        let rotated = h.rot.apply(hidden);
        let mut rows = h.t1.mul(&rotated);
        rows.extend(h.t2.mul(&rotated));
        let mut tail = vec![0.0; h.t3.1.len()];
        h.codebook.matvec(h.t3.0, 8, h.t3.1, &rotated, &mut tail);
        rows.extend(tail);
        rows.extend(matvec_f16(h.t0, hidden));
        let cap = self.config.final_logit_softcapping;
        h.row_of_token.iter().map(|&row| (rows[row as usize] / cap).tanh() * cap).collect()
    }
}

fn attention(
    l: &Layer,
    config: &Config,
    state: &mut PassState,
    position: usize,
    [xq, xk, xv]: [&Vec<f32>; 3],
) -> Vec<f32> {
    let rotated = [xq, xk, xv].map(|x| l.rot_attn.apply(x));
    let log_scale = if l.local { 1.0 } else { config.log_scale(position) };

    let mut q = l.q.mul(&rotated[0]);
    if let Some(low_rank) = &l.q_low_rank {
        low_rank.add_to(xq, &mut q);
    }
    let scaled = |v: &mut [f32], scale: &[f32], width: usize, threshold: f32| {
        v.iter_mut().zip(scale).for_each(|(x, s)| *x *= s);
        for head in v.chunks_exact_mut(width) {
            l2_clip(head, threshold);
            head.iter_mut().for_each(|x| *x *= log_scale);
        }
    };
    scaled(&mut q, l.q_scale, HEAD_DIM, config.qk_l2_clip_threshold);
    let mut rel = l.rel.mul(&rotated[0]);
    scaled(&mut rel, l.rel_scale, D_REL, config.rel_l2_clip_threshold);
    let out_gate = l.out_gate.mul(&rotated[0]);
    let sinks = matvec(l.sink, xq);

    let mut k = state.k_conv.run_kv(&l.k_conv, xk, &l.k.mul(&rotated[1]));
    k.chunks_exact_mut(HEAD_DIM).for_each(|h| l2_clip(h, config.qk_l2_clip_threshold));
    let v = state.v_conv.run_kv(&l.v_conv, xv, &l.v.mul(&rotated[2]));
    let v = v.chunks_exact(HEAD_DIM).flat_map(|h| rms_norm(h, None, config.rms_norm_eps));
    state.k.extend_from_slice(&k);
    state.v.extend(v);

    let first = if l.local { (position + 1).saturating_sub(config.sliding_window_size) } else { 0 };
    let (keys, values) = (&state.k, &state.v);
    let mut out = vec![0.0; ATTN];
    out.par_chunks_mut(HEAD_DIM).enumerate().for_each(|(h, out)| {
        let kv = |p: usize| (p * KV_HEADS + h / (HEADS / KV_HEADS)) * HEAD_DIM;
        let mut scores: Vec<f32> = (first..=position)
            .map(|p| {
                let distance = position - p;
                let bias = if distance < REL_EXTENT {
                    (0..D_REL)
                        .map(|r| rel[h * D_REL + r] * l.rel_proj[r * REL_EXTENT + distance])
                        .sum()
                } else {
                    0.0
                };
                let key = &keys[kv(p)..][..HEAD_DIM];
                dot(&q[h * HEAD_DIM..][..HEAD_DIM], key) / (HEAD_DIM as f32).sqrt() + bias
            })
            .collect();
        // The sink only absorbs probability mass.
        scores.push(sinks[h]);
        softmax(&mut scores);
        for (p, w) in (first..=position).zip(&scores) {
            let value = &values[kv(p)..][..HEAD_DIM];
            out.iter_mut().zip(value).for_each(|(o, v)| *o += w * v);
        }
    });
    out.iter_mut().zip(&out_gate).for_each(|(o, g)| *o *= sigmoid(*g));

    let mut projected = l.o.mul(&l.rot_out.apply(&out));
    if let Some(low_rank) = &l.o_low_rank {
        low_rank.add_to(&out, &mut projected);
    }
    projected
}

fn moe(l: &Layer, config: &Config, codebook: &Codebook, x: &[f32]) -> Vec<f32> {
    let scores: Vec<f32> = matvec_f16(l.router, x).into_iter().map(sigmoid).collect();
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by(|&a, &b| {
        (scores[b] + l.router_bias[b]).total_cmp(&(scores[a] + l.router_bias[a]))
    });
    order.truncate(config.num_experts_per_tok);
    let total: f32 = order.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;

    let rotated = l.rot_gate_up.apply(x);
    let outputs: Vec<Vec<f32>> = order
        .par_iter()
        .map(|&e| {
            let [gu_rate, dn_rate, gu_offset, dn_offset] =
                std::array::from_fn(|i| l.expert_meta[e * 4 + i] as usize);
            let bytes =
                |rate, col_tiles| HIDDEN / codec::TILE_ROWS * col_tiles * trellis_tile_bytes(rate);
            let mut gate_up = vec![0.0; 2 * FFN];
            codebook.matvec(
                &l.gate_up[gu_offset..][..bytes(gu_rate, 4)],
                gu_rate,
                &l.gate_up_scale[e * HIDDEN..][..HIDDEN],
                &rotated,
                &mut gate_up,
            );
            let (gate, up) = gate_up.split_at(FFN);
            let (gate_cap, up_cap) = (config.mlp_gate_softcap, config.mlp_up_softcap);
            let act: Vec<f32> = gate
                .iter()
                .zip(up)
                .map(|(&g, &u)| {
                    (g / gate_cap).tanh() * gate_cap * sigmoid(g) * (u / up_cap).tanh() * up_cap
                })
                .collect();
            let mut out = vec![0.0; HIDDEN];
            codebook.matvec(
                &l.down[dn_offset..][..bytes(dn_rate, 2)],
                dn_rate,
                &l.down_scale[e * HIDDEN..][..HIDDEN],
                &l.rot_down.apply(&act),
                &mut out,
            );
            let weight = scores[e] / total * config.route_scale;
            out.iter_mut().for_each(|x| *x *= weight);
            out
        })
        .collect();
    outputs.iter().fold(vec![0.0; HIDDEN], |acc, o| add(&acc, o))
}

/// Opens `path` and runs `tokens`, returning the logits after the last one.
pub fn logits_for(path: &Path, tokens: &[u32]) -> Result<Vec<f32>> {
    ensure!(!tokens.is_empty(), "no tokens");
    let container = Container::open(path)?;
    let mut engine = CpuEngine::new(&container)?;
    let mut hidden = Vec::new();
    for &token in tokens {
        hidden = engine.step(token);
    }
    Ok(engine.logits(&hidden))
}
