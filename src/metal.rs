//! Metal engine: batched forward passes over recurrent per-pass state.

use std::ops::Range;

use anyhow::{Context, Result, ensure};
use half::f16;
use rayon::prelude::*;

use crate::{
    config::{Config, Pass},
    container::Container,
    draft::{DraftHead, DraftSnapshot, DraftWeights, Guess, SharedHead, Taps},
    embedding::Embedding,
    gpu::{Buffer, Encoder, Gpu, Pipeline, Profile, Recording, Slice},
};

pub(crate) const HIDDEN: usize = 2304;
const ATTN: usize = 3072;
pub(crate) const HEADS: usize = 24;
pub(crate) const KV_HEADS: usize = 8;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const KV_DIM: usize = KV_HEADS * HEAD_DIM;
const REL: usize = 24 * 16;
const FFN: usize = 1152;
const EXPERTS: usize = 128;
const TOP_K: usize = 8;
const LOW_RANK: usize = 32;
pub(crate) const F32: usize = 4;
pub(crate) const F16: usize = 2;
/// Bytes between the gate codes of two streams.
const GATE_STRIDE: usize = (MAX_BATCH + BLOCK) * 64 * F32;
/// Rows of an expert matrix per threadgroup.
pub(crate) const TILE: usize = 32;

/// Most tokens evaluated by one command buffer.
pub const MAX_BATCH: usize = 1024;
/// Rows per tensor product, and spare rows that partial products may touch.
pub(crate) const BLOCK: usize = 32;
/// Most rows handled by the kernels that read weights once per batch and compute every row
/// exactly as if it were alone. Also the most tokens [`MetalEngine::verify`] accepts.
pub const FEW: usize = 8;
/// Kernels for experts shared by 1, 2, 3, 4 and more rows.
const SHARE_CLASSES: usize = 5;
/// Ring caches hold a multiple of this many positions, as `attention_block` needs.
const KEY_BLOCK: usize = 64;
/// Visible positions from which a single row uses the attention kernel with shared loads.
const SHARED_KEYS: usize = 2048;
/// Positions in a convolution history ring, as in `dense.metal`.
const HISTORY: usize = 16;

/// One pipeline for each row count from 1 to [`FEW`].
pub(crate) struct ByRows(Vec<Pipeline>);

impl ByRows {
    pub(crate) fn new(gpu: &Gpu, name: &str) -> Result<Self> {
        Ok(Self((1..=FEW).map(|n| gpu.pipeline(&format!("{name}_{n}"))).collect::<Result<_>>()?))
    }

    pub(crate) fn get(&self, rows: usize) -> &Pipeline {
        &self.0[rows - 1]
    }
}

macro_rules! pipelines {
    ($($field:ident = $name:literal),* $(,)?; $($few:ident = $few_name:literal),* $(,)?) => {
        struct Pipelines { $($field: Pipeline,)* $($few: ByRows),* }
        impl Pipelines {
            fn new(gpu: &Gpu) -> Result<Self> {
                Ok(Self {
                    $($field: gpu.pipeline($name)?,)*
                    $($few: ByRows::new(gpu, $few_name)?),*
                })
            }
        }
    };
}

pipelines! {
    mix = "mix_states",
    gate_input = "gate_input",
    gate_up = "gate_up",
    norm_rotate = "norm_rotate",
    rotate_out = "rotate_attn_out",
    swiglu = "swiglu_rotate",
    dense_f32 = "dense_f32",
    dense_f16 = "dense_f16",
    dense_f16_half = "dense_f16_half",
    dense_block = "dense_block",
    conv_residual = "conv_residual",
    conv_kv = "conv_kv",
    query_ready = "query_ready",
    relative_bias = "relative_bias",
    store_kv = "store_kv",
    attention1 = "attention_1",
    attention3 = "attention_3",
    attention_block = "attention_block",
    nf4_block = "Nf4_block",
    nf5_block = "Nf5_block",
    route = "route",
    plan = "plan_experts",
    gather_rows = "gather_rows",
    expert = "expert_product",
    expert_block8 = "expert_product_block_8",
    expert_block16 = "expert_product_block_16",
    expert_block32 = "expert_product_block_32",
    expert_block64 = "expert_product_block_64",
    gather = "gather_logits",
    clear_shared = "clear_shared",
    share = "share_experts",
    shared1 = "expert_product_shared_1",
    shared2 = "expert_product_shared_2",
    shared3 = "expert_product_shared_3",
    shared4 = "expert_product_shared_4",
    shared8 = "expert_product_shared_8";
    nf3 = "Nf3",
    nf4 = "Nf4",
    nf5 = "Nf5",
    head_tail = "head_tail",
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvArgs {
    rows: u32,
    channels: u32,
    low_rank: u32,
    routed: u32,
    replace: u32,
    position: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatherArgs {
    cap: f32,
    vocab: u32,
    tier_ends: [u32; 3],
    inputs: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QueryArgs {
    low_rank: u32,
    position: u32,
    log_scaled: u32,
    threshold: f32,
    alpha: f32,
    n_floor: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StoreArgs {
    position: u32,
    capacity: u32,
    threshold: f32,
}

/// Slots of the residual-state buffer. Hidden states that later layers attend to are written
/// straight into their slot, so nothing is copied.
mod slot {
    pub const EMBED: usize = 0;
    pub const LOOP_ENTRY: usize = 1;
    /// Middle of the loop, alternating between passes.
    pub const LOOP_MIDDLE: [usize; 2] = [2, 3];
    pub const LOOP_EXIT: usize = 4;
    /// Output of loop passes that are followed by another pass.
    pub const PASS_OUTPUT: [usize; 2] = [5, 6];
    pub const CURRENT: usize = 7;
    pub const AFTER_ATTENTION: usize = 8;
    pub const COUNT: usize = 9;
}

/// Byte offsets of one layer's weights inside the mapped file.
struct LayerWeights {
    attn_query: Option<usize>,
    mlp_query: usize,
    norms: Vec<usize>,
    mlp_norm: usize,
    rot_attn: [usize; 2],
    rot_out: [usize; 2],
    rot_up: [usize; 2],
    rot_down: [usize; 2],
    q: [usize; 2],
    out_gate: [usize; 2],
    rel: [usize; 2],
    k: [usize; 2],
    v: [usize; 2],
    o: [usize; 2],
    kv_nf5: bool,
    /// `[A, B]` corrections of the query and output projections.
    low_rank: Option<[[usize; 2]; 2]>,
    /// `[taps, predictor]` per key and value; the predictor exists in full-attention layers.
    kv_conv: [(usize, Option<usize>); 2],
    attn_conv: usize,
    mlp_conv: usize,
    q_scale: usize,
    rel_scale: usize,
    rel_profile: usize,
    sink: usize,
    router: usize,
    router_bias: usize,
    expert_meta: usize,
    up: [usize; 2],
    down: [usize; 2],
    /// `[down, forget, message]` per gated stream (q, k, v, mlp).
    gates: Vec<[usize; 3]>,
    local: bool,
}

impl LayerWeights {
    fn new(c: &Container, layer: usize) -> Result<Self> {
        let at = |name: &str| c.entry(name).map(|e| e.offset);
        let main = |name: &str| at(&format!("L{layer:02}.{name}"));
        let side = |name: &str| at(&format!("side.layers.{layer}.{name}"));
        let rot = |name: &str| {
            Ok::<_, anyhow::Error>([main(&format!("sg.{name}"))?, main(&format!("Q.{name}"))?])
        };
        let nf = |name: &str| {
            Ok::<_, anyhow::Error>([
                main(&format!("attn.{name}.pay"))?,
                main(&format!("attn.{name}.sc"))?,
            ])
        };
        let local = c.config.is_local(layer);
        let conv = |name: &str| -> Result<(usize, Option<usize>)> {
            let p = format!("self_attn.{name}.sconv");
            if local {
                Ok((side(&format!("{p}.conv1d.weight"))?, None))
            } else {
                let predictor = side(&format!("{p}.weight_proj.weight"))?;
                Ok((side(&format!("{p}.static_weight"))?, Some(predictor)))
            }
        };
        let low_rank = if c.contains(&format!("L{layer:02}.attn.q.eora_A")) {
            Some([
                [main("attn.q.eora_A")?, main("attn.q.eora_B")?],
                [main("attn.o.eora_A")?, main("attn.o.eora_B")?],
            ])
        } else {
            None
        };
        let looped =
            (c.config.loop_config.core_start..c.config.loop_config.core_end).contains(&layer);
        let gates = ["q", "k", "v", "mlp"]
            .iter()
            .filter(|_| looped)
            .map(|g| {
                let w = |n: &str| side(&format!("{g}_message_gate.{n}.weight"));
                Ok([w("down_proj")?, w("forget_gate_proj")?, w("message_gate_proj")?])
            })
            .collect::<Result<_>>()?;
        let norms: &[&str] = if local { &[""] } else { &["q_", "k_", "v_"] };
        Ok(Self {
            attn_query: if layer == 0 { None } else { Some(side("attention_input.query")?) },
            mlp_query: side("mlp_input.query")?,
            norms: norms
                .iter()
                .map(|n| side(&format!("{n}input_layernorm.weight")))
                .collect::<Result<_>>()?,
            mlp_norm: side("post_attention_layernorm.weight")?,
            rot_attn: rot("attn_in")?,
            rot_out: rot("o_in")?,
            rot_up: rot("gu")?,
            rot_down: rot("dn")?,
            q: nf("q")?,
            out_gate: nf("og")?,
            rel: nf("rel")?,
            k: nf("k")?,
            v: nf("v")?,
            o: nf("o")?,
            kv_nf5: c.entry(&format!("L{layer:02}.attn.k.pay"))?.nbytes * 8 == KV_DIM * HIDDEN * 5,
            low_rank,
            kv_conv: [conv("k_proj")?, conv("v_proj")?],
            attn_conv: side("post_attention_convolution.conv1d.weight")?,
            mlp_conv: side("post_mlp_convolution.conv1d.weight")?,
            q_scale: side("self_attn.q_proj.norm.scale")?,
            rel_scale: side("self_attn.relative_position_bias.norm.scale")?,
            rel_profile: side("self_attn.relative_position_bias.proj")?,
            sink: side("self_attn.sink_proj.weight")?,
            router: side("mlp.gate.weight")?,
            router_bias: at("router_bias")? + layer * EXPERTS * F32,
            expert_meta: main("moe.meta")?,
            up: [main("moe.gu_pay")?, main("moe.gu_al")?],
            down: [main("moe.dn_pay")?, main("moe.dn_al")?],
            gates,
            local,
        })
    }
}

/// Recurrent state of one layer pass.
struct PassState {
    keys: Buffer,
    values: Buffer,
    capacity: usize,
    /// Convolution inputs of the last [`HISTORY`] positions, in rings at the offsets in [`history`].
    history: Buffer,
}

mod history {
    use super::{F32, HIDDEN, HISTORY, KV_DIM};
    pub const KEYS: usize = 0;
    pub const VALUES: usize = KEYS + HISTORY * KV_DIM * F32;
    pub const ATTENTION: usize = VALUES + HISTORY * KV_DIM * F32;
    pub const MLP: usize = ATTENTION + HISTORY * HIDDEN * F32;
    pub const BYTES: usize = MLP + HISTORY * HIDDEN * F32;
}

macro_rules! scratch {
    ($($(#[$doc:meta])* $field:ident: $bytes:expr),* $(,)?) => {
        /// Per-batch intermediates, sized for [`MAX_BATCH`] rows and a spare block.
        struct Scratch { $($(#[$doc])* $field: Buffer),* }
        impl Scratch {
            fn new(gpu: &Gpu) -> Result<Self> {
                Ok(Self { $($field: gpu.alloc((MAX_BATCH + BLOCK) * $bytes)?),* })
            }
        }
    };
}

scratch! {
    states: slot::COUNT * HIDDEN * F32,
    mixed: 3 * HIDDEN * F32,
    messages: 4 * HIDDEN * F32,
    gate_input: 3 * 2 * HIDDEN * F16,
    gate_code: 3 * 64 * F32,
    gated: 3 * HIDDEN * F32,
    normed: 3 * HIDDEN * F32,
    rotated: 3 * HIDDEN * F16,
    q_raw: ATTN * F32,
    q: ATTN * F32,
    q_code: LOW_RANK * F32,
    out_gate: ATTN * F32,
    rel: REL * F32,
    bias: HEADS * 1024 * F32,
    sinks: HEADS * F32,
    k_raw: KV_DIM * F32,
    v_raw: KV_DIM * F32,
    k_taps: KV_HEADS * 4 * F32,
    v_taps: KV_HEADS * 4 * F32,
    k: KV_DIM * F32,
    v: KV_DIM * F32,
    attended: ATTN * F32,
    attended_rot: ATTN * F16,
    o_code: LOW_RANK * F32,
    projected: HIDDEN * F32,
    routes: TOP_K * 12,
    /// Work items of the block kernels, by size class.
    items: 4 * TOP_K * 12,
    /// Groups of entries by class, for [`SHARE_CLASSES`] x [`FEW`] rows, and their counts.
    shared: TOP_K * 4 * (1 + FEW),
    shared_groups: 12,
    expert_groups: 12,
    source_rows: TOP_K * 4,
    expert_in: TOP_K * HIDDEN * F16,
    expert_up: TOP_K * 2 * FFN * F32,
    expert_act: TOP_K * FFN * F16,
    expert_out: TOP_K * HIDDEN * F32,
}

struct HeadWeights {
    query: usize,
    norm: usize,
    rot: [usize; 2],
    nf4: [usize; 2],
    nf3: [usize; 2],
    tail: [usize; 2],
    raw: usize,
    row_of_token: usize,
    codebook: Buffer,
}

pub struct MetalEngine<'a> {
    gpu: Gpu,
    config: &'a Config,
    container: &'a Container,
    pipelines: Pipelines,
    weights: Buffer,
    layers: Vec<LayerWeights>,
    head: HeadWeights,
    message_query: usize,
    expert_codebook: Buffer,
    embedding: Embedding<'a>,
    passes: Vec<Pass>,
    states: Vec<PassState>,
    scratch: Scratch,
    head_rows: Buffer,
    logits: Buffer,
    max_context: usize,
    position: usize,
    gpu_seconds: f64,
    profile: Option<Profile>,
    /// Commands recorded ahead of time for batches that may come next.
    prepared: Vec<(Batch, Recording)>,
    draft: Option<DraftHead<'a>>,
}

/// Recurrent state at one position; see [`MetalEngine::snapshot`].
pub struct Snapshot {
    position: usize,
    /// Convolution history, and the key and value windows of sliding layers, per layer pass.
    states: Vec<(Vec<f32>, [Vec<f16>; 2])>,
    draft: Option<DraftSnapshot>,
}

/// Element offsets of `positions` in a `[head][slot][HEAD_DIM]` ring cache, head by head.
pub(crate) fn ring_rows(capacity: usize, positions: Range<usize>) -> impl Iterator<Item = usize> {
    (0..KV_HEADS).flat_map(move |head| {
        positions.clone().map(move |p| (head * capacity + p % capacity) * HEAD_DIM)
    })
}

/// Copies a trellis codebook of 4 x 4096 vectors so that the top two bits of an index become bits
/// 14 and 15. Bits 12 and 13 stay zero, so a quarter of the buffer is used. This saves the
/// innermost loop of the expert kernels three operations per lookup.
fn spread_codebook(gpu: &Gpu, container: &Container, name: &str) -> Result<Buffer> {
    const PART: usize = 4096 * 4;
    let parts = container.tensor::<f16>(name, 4 * PART)?.chunks_exact(PART);
    let mut table = gpu.alloc(4 * 4 * PART * F16)?;
    for (out, part) in table.write::<f16>().chunks_exact_mut(4 * PART).zip(parts) {
        out[..PART].copy_from_slice(part);
    }
    Ok(table)
}

/// Row count and position shared by every dispatch of a batch.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Batch {
    rows: usize,
    position: usize,
    /// Rows, from the end of the batch, whose logits are wanted. At most [`FEW`].
    outputs: usize,
}

impl<'a> MetalEngine<'a> {
    pub fn new(container: &'a Container, max_context: usize) -> Result<Self> {
        ensure!(max_context > 0, "context must not be empty");
        let config = &container.config;
        let gpu = Gpu::new()?;
        // SAFETY: `container` is borrowed for the lifetime of the engine, which owns the buffer.
        let weights = unsafe { gpu.wrap(container)? };
        let at = |name: &str| container.entry(name).map(|e| e.offset);
        let passes = config.passes();
        let states = passes
            .iter()
            .map(|pass| {
                // Sliding layers need the window of every row of a batch at once.
                let capacity = if config.is_local(pass.layer) {
                    max_context.min(config.sliding_window_size + MAX_BATCH)
                } else {
                    max_context
                };
                let capacity = capacity.next_multiple_of(KEY_BLOCK);
                Ok(PassState {
                    keys: gpu.alloc(capacity * KV_DIM * F16)?,
                    values: gpu.alloc(capacity * KV_DIM * F16)?,
                    capacity,
                    history: gpu.alloc(history::BYTES)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let vocab = config.unpadded_vocab_size;
        let engine = Self {
            pipelines: Pipelines::new(&gpu)?,
            layers: (0..config.num_hidden_layers)
                .map(|layer| LayerWeights::new(container, layer))
                .collect::<Result<_>>()?,
            head: HeadWeights {
                query: at("side.final_input.query")?,
                norm: at("side.norm.weight")?,
                rot: [at("head.sg")?, at("head.Q")?],
                nf4: [at("head.t1_pay")?, at("head.t1_sc")?],
                nf3: [at("head.t2_pay")?, at("head.t2_sc")?],
                tail: [at("head.t3_pay")?, at("head.t3_al")?],
                raw: at("head.t0_w")?,
                row_of_token: at("head.inv_perm")?,
                codebook: spread_codebook(&gpu, container, "vocab_cb128k")?,
            },
            message_query: at("side.message_input.query")?,
            expert_codebook: spread_codebook(&gpu, container, "exp_cb128k")?,
            embedding: Embedding::new(container)?,
            scratch: Scratch::new(&gpu)?,
            head_rows: gpu.alloc(FEW * vocab * F32)?,
            logits: gpu.alloc(FEW * vocab * F32)?,
            gpu,
            config,
            container,
            weights,
            passes,
            states,
            max_context,
            position: 0,
            gpu_seconds: 0.0,
            profile: None,
            prepared: Vec::new(),
            draft: None,
        };
        engine.gpu.make_resident(&[&engine.weights])?;
        Ok(engine)
    }

    pub fn device_name(&self) -> String {
        self.gpu.device_name()
    }

    pub fn allocated_bytes(&self) -> usize {
        self.gpu.allocated_bytes()
    }

    /// Total GPU execution time so far.
    pub fn gpu_seconds(&self) -> f64 {
        self.gpu_seconds
    }

    /// Starts collecting per-stage GPU times, which slows evaluation down. Returns the times
    /// collected since the last call, if any.
    pub fn restart_profile(&mut self) -> Option<Profile> {
        self.profile.replace(Profile::new())
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Forgets all processed tokens.
    pub fn reset(&mut self) {
        self.position = 0;
        for state in &mut self.states {
            state.history.write::<f32>().fill(0.0);
        }
    }

    /// Copies everything needed to return to the current position later, as long as the tokens
    /// before it stay the same: full-attention caches only ever grow, so they are not copied.
    pub fn snapshot(&self) -> Snapshot {
        let kept = self.position.min(self.config.sliding_window_size);
        let states = self
            .passes
            .iter()
            .zip(&self.states)
            .map(|(pass, state)| {
                let window = if self.config.is_local(pass.layer) {
                    [&state.keys, &state.values].map(|cache| {
                        let cache = cache.read::<f16>();
                        let rows = ring_rows(state.capacity, self.position - kept..self.position);
                        rows.flat_map(|at| &cache[at..at + HEAD_DIM]).copied().collect()
                    })
                } else {
                    Default::default()
                };
                (state.history.read::<f32>().to_vec(), window)
            })
            .collect();
        let draft = self.draft.as_ref().map(|draft| draft.snapshot(self.position));
        Snapshot { position: self.position, states, draft }
    }

    /// Returns to a snapshot taken earlier on the current token sequence.
    pub fn restore(&mut self, snapshot: &Snapshot) {
        let position = snapshot.position;
        let kept = position.min(self.config.sliding_window_size);
        for (state, (history, window)) in self.states.iter_mut().zip(&snapshot.states) {
            state.history.write::<f32>()[..history.len()].copy_from_slice(history);
            for (cache, saved) in [&mut state.keys, &mut state.values].into_iter().zip(window) {
                let cache = cache.write::<f16>();
                let rows = ring_rows(state.capacity, position - kept..position);
                for (at, row) in rows.zip(saved.chunks_exact(HEAD_DIM)) {
                    cache[at..at + HEAD_DIM].copy_from_slice(row);
                }
            }
        }
        if let (Some(draft), Some(saved)) = (&mut self.draft, &snapshot.draft) {
            draft.restore(saved, position);
        }
        self.position = position;
    }

    /// Loads the draft head, which enables [`Self::guess`]. Must come before the first token.
    pub fn attach_draft(&mut self, weights: &'a DraftWeights) -> Result<()> {
        ensure!(self.position == 0, "the draft head must see every token");
        let vocab = self.config.unpadded_vocab_size;
        let mut token_of_row = vec![0; vocab];
        for (token, &row) in (0..).zip(self.container.tensor::<u32>("head.inv_perm", vocab)?) {
            token_of_row[row as usize] = token;
        }
        let meta = &self.container.head_meta;
        let raw = meta.n4 + meta.n3 + meta.nt;
        let token = |row| token_of_row[if row < meta.n4 { row } else { raw + row - meta.n4 }];
        self.draft = Some(DraftHead::new(&self.gpu, weights, token, self.max_context)?);
        Ok(())
    }

    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }

    /// Guesses the token after `token`, without evaluating `token` in the main model. `depth`
    /// counts the guesses since the last evaluation; each one builds on the one before.
    pub fn guess(&mut self, token: u32, depth: usize) -> Result<Guess> {
        let position = self.position + depth;
        ensure!(position < self.max_context, "context is full");
        let embedding = self.embedding.embed(token);
        let w = |offset| self.weights.at(offset);
        let head = SharedHead {
            rotation: self.head.rot.map(w),
            nf4: self.head.nf4.map(w),
            raw: w(self.head.raw),
        };
        let draft = self.draft.as_mut().context("no draft head is loaded")?;
        let submission = draft.start_guess(&self.gpu, &head, &embedding, position, depth)?;
        // Checking this guess and those before it will probably be the next batch. Batches with
        // fewer guesses stay prepared, in case the caller decides to drop some.
        let rows = depth + 2;
        let batch = Batch { rows, position: self.position, outputs: rows };
        let recording = (rows <= FEW && self.position + rows <= self.max_context)
            .then(|| self.gpu.record(|e| self.encode(e, batch)));
        let draft = self.draft.as_mut().context("no draft head is loaded")?;
        let (guess, seconds) = draft.finish_guess(submission)?;
        // Keeps one per shape: a queue blocks when too many command buffers are pending.
        self.prepared.retain(|(shape, _)| *shape != batch);
        self.prepared.extend(recording.transpose()?.map(|recording| (batch, recording)));
        self.gpu_seconds += seconds;
        Ok(guess)
    }

    /// Appends `tokens` and returns the logits after the last one.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.check(tokens)?;
        let batches = tokens.chunks(MAX_BATCH);
        let last = batches.len() - 1;
        for (i, batch) in batches.enumerate() {
            self.evaluate(batch, usize::from(i == last))?;
        }
        Ok(&self.logits.read()[..self.config.unpadded_vocab_size])
    }

    /// Appends up to [`FEW`] tokens and returns the logits after each of them, one after the
    /// other. They are the same as from one [`Self::forward`] call per token. The last tokens may
    /// be taken back with [`Self::rewind`].
    pub fn verify(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.check(tokens)?;
        ensure!(tokens.len() <= FEW, "too many tokens to verify");
        self.evaluate(tokens, tokens.len())?;
        Ok(&self.logits.read()[..tokens.len() * self.config.unpadded_vocab_size])
    }

    /// Logits after token `row` of the last [`Self::verify`], or after the last [`Self::forward`]
    /// for row 0.
    pub fn logits(&self, row: usize) -> &[f32] {
        let vocab = self.config.unpadded_vocab_size;
        &self.logits.read()[row * vocab..][..vocab]
    }

    /// Drops the latest `tokens` tokens, which must come from the last [`Self::verify`]. The
    /// caches are rings with room to spare, so nothing before the dropped tokens was overwritten.
    pub fn rewind(&mut self, tokens: usize) {
        assert!(tokens < FEW && tokens <= self.position, "cannot rewind {tokens} tokens");
        self.position -= tokens;
        if let Some(draft) = &mut self.draft {
            draft.drop_rows(tokens);
        }
    }

    fn check(&self, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "no tokens to evaluate");
        ensure!(
            self.position + tokens.len() <= self.max_context,
            "context of {} tokens is full",
            self.max_context
        );
        let vocab = self.config.unpadded_vocab_size;
        ensure!(tokens.iter().all(|&t| (t as usize) < vocab), "token id out of range");
        Ok(())
    }

    fn evaluate(&mut self, batch: &[u32], outputs: usize) -> Result<()> {
        let embedding = &self.embedding;
        self.scratch.states.write::<f32>()[..batch.len() * HIDDEN]
            .par_chunks_exact_mut(HIDDEN)
            .zip(batch)
            .for_each(|(row, &token)| row.copy_from_slice(&embedding.embed(token)));
        self.gpu_seconds +=
            self.run(Batch { rows: batch.len(), position: self.position, outputs })?;
        self.position += batch.len();
        if let Some(draft) = &mut self.draft {
            draft.set_rows(batch.len());
        }
        Ok(())
    }

    /// Evaluates one batch whose embeddings are in place and returns the GPU seconds.
    fn run(&mut self, b: Batch) -> Result<f64> {
        if let Some(mut profile) = self.profile.take() {
            let seconds = self.gpu.profile(&mut profile, |e| self.encode(e, b));
            self.profile = Some(profile);
            return seconds;
        }
        let prepared = self.prepared.iter().position(|(shape, _)| *shape == b);
        let recording = match prepared {
            Some(index) => self.prepared.swap_remove(index).1,
            None => self.gpu.record(|e| self.encode(e, b))?,
        };
        let submission = recording.submit();
        self.prepared.clear();
        // A decoding step is usually followed by another one, whose commands do not depend on
        // the token. Recording them now keeps the GPU from waiting for them later.
        let next = Batch { position: b.position + 1, ..b };
        let prepared = (b.rows == 1 && b.outputs == 1 && next.position < self.max_context)
            .then(|| self.gpu.record(|e| self.encode(e, next)));
        let seconds = submission.wait()?;
        self.prepared.extend(prepared.transpose()?.map(|recording| (next, recording)));
        Ok(seconds)
    }

    fn w(&self, offset: usize) -> Slice<'_> {
        self.weights.at(offset)
    }

    fn state_slot(&self, slot: usize, b: Batch) -> Slice<'_> {
        self.scratch.states.at(slot * b.rows * HIDDEN * F32)
    }

    fn encode(&self, e: &Encoder, b: Batch) {
        let looped = &self.config.loop_config;
        let block = self.config.n_layers_per_attn_res_block;
        // Slots of the block-entry states visible to the current layer.
        let mut blocks = Vec::new();
        let mut input = slot::EMBED;
        for (index, &Pass { layer, loop_pass }) in self.passes.iter().enumerate() {
            let pass = loop_pass.unwrap_or(0);
            if layer == looped.core_start {
                // Every loop pass restarts from the same entry state.
                input = slot::LOOP_ENTRY;
                blocks.truncate(1);
            }
            let messages = (loop_pass.is_some() && pass > 0)
                .then(|| [slot::LOOP_MIDDLE[(pass - 1) % 2], slot::PASS_OUTPUT[(pass - 1) % 2]]);
            let next = layer + 1;
            let output = if next == looped.core_start {
                slot::LOOP_ENTRY
            } else if next == looped.core_end && pass + 1 < looped.num_passes {
                slot::PASS_OUTPUT[pass % 2]
            } else if next == looped.core_end {
                slot::LOOP_EXIT
            } else if next.is_multiple_of(block) && next < self.config.num_hidden_layers {
                slot::LOOP_MIDDLE[pass % 2]
            } else {
                slot::CURRENT
            };
            self.encode_pass(e, b, index, layer, input, output, &mut blocks, messages);
            input = output;
        }
        if b.outputs > 0 || self.draft.is_some() {
            blocks.push(input);
            self.encode_final(e, b, &blocks);
        }
    }

    fn mix(
        &self,
        e: &Encoder,
        b: Batch,
        slots: &[usize],
        query: usize,
        count: usize,
        out: &Buffer,
    ) {
        let mut args = [0u32; 8];
        args[..3].copy_from_slice(&[slots.len() as u32, count as u32, b.rows as u32]);
        for (arg, &slot) in args[3..].iter_mut().zip(slots) {
            *arg = slot as u32;
        }
        e.bind(&self.pipelines.mix, &[self.scratch.states.at(0), self.w(query), out.at(0)], args)
            .groups([b.rows, 1, 1], 192);
    }

    /// Gated blend of `x` with `messages`; `gates` holds one weight triple per stream.
    fn gate(
        &self,
        e: &Encoder,
        b: Batch,
        x: &Buffer,
        shared_input: bool,
        messages: Slice,
        gates: &[[usize; 3]],
    ) {
        let s = &self.scratch;
        let args = [b.rows as u32, u32::from(shared_input), (MAX_BATCH + BLOCK) as u32];
        let weight = |stream: usize, part: usize| self.w(gates[stream.min(gates.len() - 1)][part]);
        e.bind(&self.pipelines.gate_input, &[x.at(0), messages, s.gate_input.at(0)], args)
            .groups([b.rows, gates.len(), 1], 192);
        e.barrier("gate_input");
        for (stream, gate) in gates.iter().enumerate() {
            let x = s.gate_input.at(stream * b.rows * 2 * HIDDEN * F16);
            let y = s.gate_code.at(stream * GATE_STRIDE);
            let dims = [2 * HIDDEN, 64];
            if b.rows <= FEW {
                self.dense(e, &self.pipelines.dense_f16_half, gate[0], x, y, dims, b.rows);
            } else {
                let args = [dims[0] as u32 / 4, dims[1] as u32];
                e.bind(&self.pipelines.dense_block, &[self.w(gate[0]), x, y], args)
                    .groups([2, b.rows.div_ceil(BLOCK), 1], 32);
            }
        }
        e.barrier("gate_down");
        let [f0, f1, f2] = std::array::from_fn(|i| weight(i, 1));
        let [m0, m1, m2] = std::array::from_fn(|i| weight(i, 2));
        let buffers = [x.at(0), messages, s.gate_code.at(0), f0, f1, f2, m0, m1, m2, s.gated.at(0)];
        e.bind(&self.pipelines.gate_up, &buffers, args)
            .threads([HIDDEN, b.rows, gates.len()], [256, 1, 1]);
        e.barrier("gate_up");
    }

    fn norm_rotate(
        &self,
        e: &Encoder,
        b: Batch,
        x: Slice,
        norms: &[usize],
        rot: [usize; 2],
        streams: usize,
    ) {
        let s = &self.scratch;
        let [n0, n1, n2] = std::array::from_fn(|i| self.w(norms[i.min(norms.len() - 1)]));
        let buffers =
            [x, n0, n1, n2, self.w(rot[0]), self.w(rot[1]), s.normed.at(0), s.rotated.at(0)];
        e.bind(&self.pipelines.norm_rotate, &buffers, [b.rows as u32, norms.len() as u32])
            .groups([b.rows, streams, 1], 256);
    }

    /// `y[row] = W x[row]` for a normal-float matrix, given its few-row and block kernels.
    fn nf(
        &self,
        e: &Encoder,
        kernels: (&ByRows, &Pipeline),
        w: [usize; 2],
        x: Slice,
        y: &Buffer,
        [cols, outs]: [usize; 2],
        rows: usize,
    ) {
        let buffers = [self.w(w[0]), self.w(w[1]), x, y.at(0)];
        let dims = [cols as u32, outs as u32];
        let tiles = outs / TILE;
        if rows <= FEW {
            // Enough SIMD groups to fill the GPU even for matrices with few rows.
            let split = (256 / tiles).next_power_of_two().clamp(1, 8);
            e.bind(kernels.0.get(rows), &buffers, dims).groups([tiles, 1, 1], 32 * split);
        } else {
            e.bind(kernels.1, &buffers, dims).groups([tiles, rows.div_ceil(BLOCK), 1], 32);
        }
    }

    /// `y[row] = W x[row]` for a small unquantized matrix.
    fn dense(
        &self,
        e: &Encoder,
        pipeline: &Pipeline,
        w: usize,
        x: Slice,
        y: Slice,
        [cols, outs]: [usize; 2],
        rows: usize,
    ) {
        let groups = outs.div_ceil(8);
        e.bind(pipeline, &[self.w(w), x, y], [cols as u32 / 4, outs as u32])
            .groups([groups, rows, 1], 256);
    }

    fn encode_pass(
        &self,
        e: &Encoder,
        b: Batch,
        index: usize,
        layer: usize,
        input: usize,
        output: usize,
        blocks: &mut Vec<usize>,
        messages: Option<[usize; 2]>,
    ) {
        let (l, s, p) = (&self.layers[layer], &self.scratch, &self.pipelines);
        let rows = b.rows;
        let streams_in = if l.local { 1 } else { 3 };

        // Attention input: residual mixing, then messages from the previous loop pass.
        if let Some(query) = l.attn_query {
            let slots = [blocks.as_slice(), &[input]].concat();
            self.mix(e, b, &slots, query, streams_in, &s.mixed);
        }
        if let Some(slots) = messages {
            let first = (layer - self.config.loop_config.core_start) * 4 * HIDDEN * F32;
            self.mix(e, b, &slots, self.message_query + first, 4, &s.messages);
        }
        e.barrier("mix+messages");
        let (x, streams) = if messages.is_some() {
            self.gate(e, b, &s.mixed, l.local, s.messages.at(0), &l.gates[..3]);
            (s.gated.at(0), 3)
        } else if l.attn_query.is_some() {
            (s.mixed.at(0), streams_in)
        } else {
            (self.state_slot(input, b), 1)
        };
        self.norm_rotate(e, b, x, &l.norms, l.rot_attn, streams);
        e.barrier("norm_rotate");
        self.encode_attention(e, b, index, l, streams);

        let boundary = layer.is_multiple_of(self.config.n_layers_per_attn_res_block);
        let state = &self.states[index];
        let residual = |x: &Buffer, routed, conv, history, low_a, low_rank, from, to, replace| {
            let buffers = [
                x.at(0),
                self.w(conv),
                state.history.at(history),
                self.w(low_a),
                s.o_code.at(0),
                self.state_slot(from, b),
                self.state_slot(to, b),
                s.routes.at(0),
            ];
            let args = ConvArgs {
                rows: rows as u32,
                channels: HIDDEN as u32,
                low_rank: u32::from(low_rank),
                routed: u32::from(routed),
                replace: u32::from(replace),
                position: b.position as u32,
            };
            e.bind(&p.conv_residual, &buffers, args).threads([HIDDEN, 1, 1], [256, 1, 1]);
            e.barrier("conv");
        };
        let low_a = l.low_rank.map_or(l.attn_conv, |r| r[1][0]);
        let after = slot::AFTER_ATTENTION;
        let has_low_rank = l.low_rank.is_some();
        residual(
            &s.projected,
            false,
            l.attn_conv,
            history::ATTENTION,
            low_a,
            has_low_rank,
            input,
            after,
            boundary,
        );
        if boundary {
            blocks.push(input);
        }

        let slots = [blocks.as_slice(), &[after]].concat();
        self.mix(e, b, &slots, l.mlp_query, 1, &s.mixed);
        e.barrier("mix");
        let x = if messages.is_some() {
            let message = s.messages.at(3 * rows * HIDDEN * F32);
            self.gate(e, b, &s.mixed, true, message, &l.gates[3..]);
            s.gated.at(0)
        } else {
            s.mixed.at(0)
        };
        self.norm_rotate(e, b, x, &[l.mlp_norm], l.rot_up, 1);
        e.barrier("norm_rotate");
        self.encode_moe(e, b, l);
        residual(
            &s.expert_out,
            true,
            l.mlp_conv,
            history::MLP,
            l.mlp_conv,
            false,
            after,
            output,
            false,
        );
    }

    /// From normalised inputs to the output projection in `scratch.projected`.
    fn encode_attention(
        &self,
        e: &Encoder,
        b: Batch,
        index: usize,
        l: &LayerWeights,
        streams: usize,
    ) {
        let (s, p, state) = (&self.scratch, &self.pipelines, &self.states[index]);
        let rows = b.rows;
        let stream = |i: usize| i.min(streams - 1) * rows * HIDDEN;
        let nf4 = (&p.nf4, &p.nf4_block);
        let nf_kv = if l.kv_nf5 { (&p.nf5, &p.nf5_block) } else { nf4 };
        let x = |i: usize| s.rotated.at(stream(i) * F16);
        self.nf(e, nf4, l.q, x(0), &s.q_raw, [HIDDEN, ATTN], rows);
        self.nf(e, nf4, l.out_gate, x(0), &s.out_gate, [HIDDEN, ATTN], rows);
        self.nf(e, nf4, l.rel, x(0), &s.rel, [HIDDEN, REL], rows);
        self.nf(e, nf_kv, l.k, x(1), &s.k_raw, [HIDDEN, KV_DIM], rows);
        self.nf(e, nf_kv, l.v, x(2), &s.v_raw, [HIDDEN, KV_DIM], rows);
        let normed = |i: usize| s.normed.at(stream(i) * F32);
        self.dense(e, &p.dense_f32, l.sink, normed(0), s.sinks.at(0), [HIDDEN, HEADS], rows);
        if let Some([[_, low_b], _]) = l.low_rank {
            let dims = [HIDDEN, LOW_RANK];
            self.dense(e, &p.dense_f16, low_b, normed(0), s.q_code.at(0), dims, rows);
        }
        for (i, taps) in [(0, &s.k_taps), (1, &s.v_taps)] {
            if let Some(predictor) = l.kv_conv[i].1 {
                let dims = [HIDDEN, KV_HEADS * 4];
                self.dense(e, &p.dense_f32, predictor, normed(i + 1), taps.at(0), dims, rows);
            }
        }
        e.barrier("attn proj");

        let args = QueryArgs {
            low_rank: u32::from(l.low_rank.is_some()),
            position: b.position as u32,
            log_scaled: u32::from(!l.local),
            threshold: self.config.qk_l2_clip_threshold,
            alpha: self.config.log_scaling_alpha,
            n_floor: self.config.log_scaling_n_floor,
        };
        let low_a = l.low_rank.map_or(l.q_scale, |r| r[0][0]);
        let buffers = [s.q_raw.at(0), self.w(low_a), s.q_code.at(0), self.w(l.q_scale), s.q.at(0)];
        e.bind(&p.query_ready, &buffers, args).groups([HEADS, rows, 1], 32);
        let args = QueryArgs { threshold: self.config.rel_l2_clip_threshold, ..args };
        let buffers = [s.rel.at(0), self.w(l.rel_scale), self.w(l.rel_profile), s.bias.at(0)];
        e.bind(&p.relative_bias, &buffers, args).threads([256, HEADS, rows], [256, 1, 1]);
        for (raw, conv, past, taps, out) in [
            (&s.k_raw, l.kv_conv[0], history::KEYS, &s.k_taps, &s.k),
            (&s.v_raw, l.kv_conv[1], history::VALUES, &s.v_taps, &s.v),
        ] {
            let buffers =
                [raw.at(0), self.w(conv.0), state.history.at(past), taps.at(0), out.at(0)];
            let dynamic = u32::from(conv.1.is_some());
            e.bind(&p.conv_kv, &buffers, [rows as u32, dynamic, b.position as u32])
                .threads([KV_DIM, 1, 1], [256, 1, 1]);
        }
        e.barrier("attn prep");

        let (position, capacity) = (b.position as u32, state.capacity as u32);
        let args = StoreArgs { position, capacity, threshold: self.config.qk_l2_clip_threshold };
        let buffers = [s.k.at(0), s.v.at(0), state.keys.at(0), state.values.at(0)];
        e.bind(&p.store_kv, &buffers, args).groups([KV_HEADS, rows, 1], 32);
        e.barrier("store_kv");

        let window = if l.local { self.config.sliding_window_size as u32 } else { 0 };
        let buffers = [
            s.q.at(0),
            state.keys.at(0),
            state.values.at(0),
            s.bias.at(0),
            s.sinks.at(0),
            s.out_gate.at(0),
            s.attended.at(0),
        ];
        // More SIMD groups than visible positions would only add merge work.
        let visible = (b.position + rows).min(if l.local { 1024 } else { usize::MAX });
        let threads = 32 * visible.div_ceil(8).clamp(1, 20);
        let args = [position, capacity, window, rows as u32];
        if rows <= FEW {
            // Heads with the same keys and values share the loads. With little to load, spreading
            // the heads over more GPU cores is faster.
            let (kernel, heads) = if rows == 1 && (l.local || visible < SHARED_KEYS) {
                (&p.attention1, HEADS)
            } else {
                (&p.attention3, KV_HEADS)
            };
            e.bind(kernel, &buffers, args).groups([heads, rows, 1], threads);
        } else {
            e.bind(&p.attention_block, &buffers, args).groups([HEADS, rows.div_ceil(BLOCK), 1], 32);
        }
        e.barrier("attention");

        let [signs, q3] = l.rot_out.map(|offset| self.w(offset));
        e.bind(&p.rotate_out, &[s.attended.at(0), signs, q3, s.attended_rot.at(0)], ())
            .groups([rows, 1, 1], 128);
        if let Some([_, [_, low_b]]) = l.low_rank {
            let dims = [ATTN, LOW_RANK];
            self.dense(e, &p.dense_f16, low_b, s.attended.at(0), s.o_code.at(0), dims, rows);
        }
        e.barrier("rotate_out");
        self.nf(e, nf4, l.o, s.attended_rot.at(0), &s.projected, [ATTN, HIDDEN], rows);
        e.barrier("attn out");
    }

    /// From `scratch.normed` / `scratch.rotated` to `scratch.expert_out`.
    fn encode_moe(&self, e: &Encoder, b: Batch, l: &LayerWeights) {
        let (s, p) = (&self.scratch, &self.pipelines);
        let (single, few) = (b.rows == 1, b.rows <= FEW);
        let entries = b.rows * TOP_K;
        let tiles = HIDDEN / TILE;
        let buffers = [s.normed.at(0), self.w(l.router), self.w(l.router_bias), s.routes.at(0)];
        e.bind(&p.route, &buffers, self.config.route_scale).groups([b.rows, 1, 1], 512);
        if !single && few {
            e.bind(&p.clear_shared, &[s.shared_groups.at(0)], tiles as u32)
                .threads([SHARE_CLASSES * 3, 1, 1], [32, 1, 1]);
        }
        e.barrier("route");
        if !single && few {
            let buffers = [s.routes.at(0), s.shared.at(0), s.shared_groups.at(0)];
            e.bind(&p.share, &buffers, entries as u32).threads([entries, 1, 1], [32, 1, 1]);
            e.barrier("share");
        } else if !few {
            let buffers =
                [s.routes.at(0), s.items.at(0), s.expert_groups.at(0), s.source_rows.at(0)];
            e.bind(&p.plan, &buffers, [entries as u32, tiles as u32, entries as u32])
                .threads([32, 1, 1], [32, 1, 1]);
            e.barrier("plan");
            e.bind(&p.gather_rows, &[s.rotated.at(0), s.source_rows.at(0), s.expert_in.at(0)], ())
                .threads([HIDDEN / 4, entries, 1], [192, 1, 1]);
            e.barrier("gather");
        }
        let product = |w: [usize; 2], x: &Buffer, y: &Buffer, down: bool| {
            let args = [u32::from(down), if down { 2 } else { 4 }];
            let buffers = [
                self.w(w[0]),
                self.w(l.expert_meta),
                self.w(w[1]),
                self.expert_codebook.at(0),
                x.at(0),
                y.at(0),
            ];
            if single {
                e.bind(&p.expert, &buffers, args)
                    .also(7, s.routes.at(0))
                    .groups([tiles, entries, 1], if down { 64 } else { 128 });
            } else if few {
                // An expert is shared by at most all rows.
                let variants = [&p.shared1, &p.shared2, &p.shared3, &p.shared4, &p.shared8];
                let variants = &variants[..b.rows.min(variants.len())];
                for (class, variant) in variants.iter().enumerate() {
                    e.bind(variant, &buffers, args)
                        .also(7, s.routes.at(0))
                        .also(8, s.shared.at(0))
                        .groups_indirect(
                            s.shared_groups.at(class * 12),
                            if down { 64 } else { 128 },
                        );
                }
            } else {
                let variants =
                    [&p.expert_block8, &p.expert_block16, &p.expert_block32, &p.expert_block64];
                for (class, variant) in variants.into_iter().enumerate() {
                    e.bind(variant, &buffers, args)
                        .also(7, s.items.at(class * entries * 12))
                        .groups_indirect(s.expert_groups.at(class * 12), 32);
                }
            }
            e.barrier(if down { "expert down" } else { "expert up" });
        };
        product(l.up, if few { &s.rotated } else { &s.expert_in }, &s.expert_up, false);
        let [signs, q9] = l.rot_down.map(|offset| self.w(offset));
        e.bind(&p.swiglu, &[s.expert_up.at(0), signs, q9, s.expert_act.at(0)], ())
            .groups([entries, 1, 1], 128);
        e.barrier("swiglu");
        product(l.down, &s.expert_act, &s.expert_out, true);
    }

    /// Final norm of all rows, logits of the last `outputs` rows, and the draft head's context.
    fn encode_final(&self, e: &Encoder, b: Batch, slots: &[usize]) {
        let (h, s) = (&self.head, &self.scratch);
        self.mix(e, b, slots, h.query, 1, &s.mixed);
        e.barrier("mix");
        self.norm_rotate(e, b, s.mixed.at(0), &[h.norm], h.rot, 1);
        e.barrier("head norm");
        if let Some(draft) = &self.draft {
            let [first, second] = slot::PASS_OUTPUT;
            let slots = [first, second, slot::LOOP_EXIT];
            let taps = Taps { states: s.states.at(0), slots, normed: s.normed.at(0) };
            draft.encode_fuse(e, &taps, b.rows);
        }
        if b.outputs > 0 {
            self.encode_head(e, b);
        }
        if let Some(draft) = &self.draft {
            if b.outputs == 0 {
                e.barrier("draft fuse");
            }
            draft.encode_products(e, b.rows);
            e.barrier("draft context");
            draft.encode_store(e, b.position, b.rows);
        }
    }

    /// Logits from the normalised final states. The last dispatch is left without a barrier.
    fn encode_head(&self, e: &Encoder, b: Batch) {
        let (h, s, p) = (&self.head, &self.scratch, &self.pipelines);
        let meta = &self.container.head_meta;
        let n = b.outputs;
        let first_row = (b.rows - n) * HIDDEN;
        let x = s.rotated.at(first_row * F16);
        let mut first = 0;
        for (kernels, w, rows) in [(&p.nf4, h.nf4, meta.n4), (&p.nf3, h.nf3, meta.n3)] {
            let buffers = [self.w(w[0]), self.w(w[1]), x, self.head_rows.at(first * n * F32)];
            e.bind(kernels.get(n), &buffers, [HIDDEN as u32, rows as u32])
                .groups([rows / TILE, 1, 1], 32);
            first += rows;
        }
        let [tail, scales] = h.tail.map(|offset| self.w(offset));
        let buffers = [tail, scales, h.codebook.at(0), x, self.head_rows.at(first * n * F32)];
        e.bind(p.head_tail.get(n), &buffers, meta.nt as u32).groups([meta.nt / TILE, 1, 1], 128);
        first += meta.nt;
        let normed = s.normed.at(first_row * F32);
        let rows = self.head_rows.at(first * n * F32);
        self.dense(e, &p.dense_f16, h.raw, normed, rows, [HIDDEN, meta.n0], n);
        e.barrier("head");
        let vocab = self.config.unpadded_vocab_size;
        let args = GatherArgs {
            cap: self.config.final_logit_softcapping,
            vocab: vocab as u32,
            tier_ends: [meta.n4, meta.n4 + meta.n3, first].map(|end| end as u32),
            inputs: n as u32,
        };
        let buffers = [self.head_rows.at(0), self.w(h.row_of_token), self.logits.at(0)];
        e.bind(&p.gather, &buffers, args).threads([vocab, n, 1], [256, 1, 1]);
    }
}
