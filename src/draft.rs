//! The draft head: a small transformer that guesses the next tokens for the main model to check.
//!
//! It reads four hidden states of the main model ("taps"): the outputs of the three loop passes
//! and the normalised final state. A per-channel mix of them gives each of its three layers one
//! key and value per processed token. Drafted tokens add keys and values of their own, in the
//! same rings, until the main model reaches their positions and overwrites them.
//!
//! The format has no public description. The structure was inferred from the tensor names and
//! shapes, and confirmed by comparing probabilities with the official runtime, which agree to
//! about 1%; `tests/model.rs` keeps some of its outputs.

use std::{ops::Range, path::Path};

use anyhow::{Result, ensure};
use half::f16;

use crate::{
    container::Tensors,
    gpu::{Buffer, Encoder, Gpu, Pipeline, Recording, Slice, Submission},
    metal::{
        BLOCK, ByRows, F16, F32, FEW, HEAD_DIM, HEADS, HIDDEN, KV_DIM, KV_HEADS, MAX_BATCH, TILE,
        ring_rows,
    },
};

const LAYERS: usize = 3;
const TAPS: usize = 4;
const ATTN: usize = HEADS * HEAD_DIM;
const FFN: usize = 9216;
/// Visible positions per layer.
const WINDOWS: [usize; LAYERS] = [1024, 8192, 1024];
const CONF_HIDDEN: usize = 128;
/// Rows between two layers in the context buffers.
const STRIDE: usize = MAX_BATCH + BLOCK;
/// Head rows the draft can choose from: the NF4 tier and the unquantized tier.
const ROWS: [usize; 2] = [32768, 58];

/// Memory-mapped weights of the draft head.
#[derive(Debug)]
pub struct DraftWeights(Tensors);

impl DraftWeights {
    pub fn open(path: &Path) -> Result<Self> {
        let (tensors, config, _) =
            Tensors::open(path, b"FEAG3M01", "fermion_v51_eagle3_v2_nf4_mac_v2")?;
        let expected = serde_json::json!({
            "arch": "eagle3_v2_nf4_g128_v2", "hidden_size": HIDDEN, "num_hidden_layers": LAYERS,
            "intermediate_size": FFN, "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "layer_windows": WINDOWS,
            "tap_capture_mode": "core_exit_post_l17_plus_final_norm",
            "tap_fusion_mode": "per_channel", "conf_hidden": CONF_HIDDEN, "rot_mode": "none",
        });
        for (key, value) in expected.as_object().into_iter().flatten() {
            ensure!(config[key] == *value, "unsupported draft head: {key} is {}", config[key]);
        }
        Ok(Self(tensors))
    }
}

/// A guessed token.
#[derive(Debug, Clone, Copy)]
pub struct Guess {
    pub token: u32,
    /// Probability the draft itself gives the token.
    pub probability: f32,
    /// Learned estimate of the chance that the main model agrees.
    pub confidence: f32,
}

/// Where the main model keeps what the draft head reads.
pub(crate) struct Taps<'a> {
    pub states: Slice<'a>,
    pub slots: [usize; 3],
    pub normed: Slice<'a>,
}

/// The main model's output head, which the draft shares.
pub(crate) struct SharedHead<'a> {
    pub rotation: [Slice<'a>; 2],
    pub nf4: [Slice<'a>; 2],
    pub raw: Slice<'a>,
}

type Matrix = [usize; 2];

struct Layer {
    in_norm: usize,
    post_norm: usize,
    q_norm: usize,
    k_norm: usize,
    k_norm_ctx: usize,
    q: Matrix,
    /// Keys and values of drafted tokens, then of processed ones.
    kv: [Matrix; 2],
    kv_ctx: [Matrix; 2],
    o: Matrix,
    gate_up: [Matrix; 2],
    down: Matrix,
    keys: Buffer,
    values: Buffer,
    capacity: usize,
    window: usize,
}

struct Pipelines {
    fuse: Pipeline,
    residual_norm: Pipeline,
    store: Pipeline,
    query: Pipeline,
    attention: Pipeline,
    swiglu: Pipeline,
    choose: Pipeline,
    norm_rotate: Pipeline,
    dense_f16: Pipeline,
    dense_f32: Pipeline,
    nf4: ByRows,
    nf4_block: Pipeline,
}

struct Scratch {
    /// Normalised layer contexts, `[layer][STRIDE][HIDDEN]`.
    context: Buffer,
    /// Raw context keys and values, `[layer][STRIDE][KV_DIM]`.
    ctx_kv: [Buffer; 2],
    /// Contribution of each processed row to the first draft input.
    first_input: Buffer,
    hidden: Buffer,
    normed: Buffer,
    q_raw: Buffer,
    q: Buffer,
    kv: [Buffer; 2],
    attended: Buffer,
    projected: Buffer,
    gate_up: [Buffer; 2],
    act: Buffer,
    final_normed: Buffer,
    rotated: Buffer,
    rows: Buffer,
    conf: Buffer,
    choice: Buffer,
}

/// Small tensors used on the CPU.
struct Host {
    step_bias: Vec<f32>,
    gate_first: Vec<f32>,
    /// Gate times norm weight of the previous hidden state.
    gate_previous: Vec<f32>,
    /// Weights of the three statistics that follow the hidden state in the confidence input.
    conf_stats: Vec<[f32; 3]>,
    conf_bias: Vec<f32>,
    conf_out: Vec<f32>,
    conf_out_bias: f32,
    tokens: Vec<u32>,
}

pub struct DraftHead<'a> {
    _weights: &'a DraftWeights,
    buffer: Buffer,
    /// Copies of small tensors in the layout the kernels want.
    tap_norms: usize,
    mix: usize,
    fuse_norms: Buffer,
    conf_hidden: Buffer,
    final_norm: usize,
    layers: Vec<Layer>,
    pipelines: Pipelines,
    scratch: Scratch,
    host: Host,
    /// Row of `first_input` that belongs to the last processed token.
    last_row: usize,
    /// Commands for the next guess of the running draft.
    prepared: Option<(usize, Recording)>,
}

/// State at one position: ring windows per layer, and the last row's `first_input`.
pub(crate) struct DraftSnapshot {
    windows: Vec<[Vec<f16>; 2]>,
    first_input: Vec<f32>,
}

impl<'a> DraftHead<'a> {
    pub(crate) fn new(
        gpu: &Gpu,
        weights: &'a DraftWeights,
        head_token_of_row: impl Fn(usize) -> u32,
        max_context: usize,
    ) -> Result<Self> {
        let t = &weights.0;
        // SAFETY: `weights` is borrowed for the lifetime of the head, which owns the buffer.
        let buffer = unsafe { gpu.wrap(t)? };
        gpu.make_resident(&[&buffer])?;
        let at = |name: &str| t.entry(name).map(|e| e.offset);
        let floats = |name: &str, len: usize| t.tensor::<f32>(name, len).map(<[f32]>::to_vec);
        let layers = (0..LAYERS)
            .map(|l| {
                let at = |name: &str| at(&format!("E{l}.{name}"));
                let matrix = |name: &str| {
                    Ok::<_, anyhow::Error>([
                        at(&format!("{name}.pay"))?,
                        at(&format!("{name}.sc"))?,
                    ])
                };
                let capacity = max_context.min(WINDOWS[l] + MAX_BATCH);
                Ok(Layer {
                    in_norm: at("in_norm")?,
                    post_norm: at("post_norm")?,
                    q_norm: at("q_norm")?,
                    k_norm: at("k_norm")?,
                    k_norm_ctx: at("k_norm_ctx")?,
                    q: matrix("attn.q_proj")?,
                    kv: [matrix("attn.k_proj")?, matrix("attn.v_proj")?],
                    kv_ctx: [matrix("attn.k_proj_ctx")?, matrix("attn.v_proj_ctx")?],
                    o: matrix("attn.o_proj")?,
                    gate_up: [matrix("mlp.gate_proj")?, matrix("mlp.up_proj")?],
                    down: matrix("mlp.down_proj")?,
                    keys: gpu.alloc(capacity * KV_DIM * F16)?,
                    values: gpu.alloc(capacity * KV_DIM * F16)?,
                    capacity,
                    window: WINDOWS[l],
                })
            })
            .collect::<Result<_>>()?;
        ensure!(
            t.entry("fuse_ch_weight")?.shape == [TAPS, TAPS, HIDDEN],
            "unexpected shape of the tap mix"
        );
        // The four tap norms are neighbours in the file, with no padding in between.
        let tap_norms = at("tap_norm.0")?;
        for i in 1..TAPS {
            let expected = tap_norms + i * HIDDEN * F32;
            ensure!(at(&format!("tap_norm.{i}"))? == expected, "tap norms are not contiguous");
        }
        let mut fuse_norms = gpu.alloc(TAPS * HIDDEN * F32)?;
        let names = ["E0.dflare_norm", "E1.dflare_norm", "E2.dflare_norm", "input_dflare_norm"];
        for (out, name) in fuse_norms.write::<f32>().chunks_exact_mut(HIDDEN).zip(names) {
            out.copy_from_slice(t.tensor(name, HIDDEN)?);
        }
        let conf = floats("conf.w0", CONF_HIDDEN * (HIDDEN + 3))?;
        let conf_rows = || conf.chunks_exact(HIDDEN + 3);
        let mut conf_hidden = gpu.alloc(CONF_HIDDEN * HIDDEN * F32)?;
        for (out, row) in conf_hidden.write::<f32>().chunks_exact_mut(HIDDEN).zip(conf_rows()) {
            out.copy_from_slice(&row[..HIDDEN]);
        }
        let rec_norm = floats("rec_norm", HIDDEN)?;
        let host = Host {
            step_bias: floats("step_bias", HIDDEN)?,
            gate_first: floats("gate_tgt", HIDDEN)?,
            gate_previous: floats("gate_rec", HIDDEN)?
                .iter()
                .zip(rec_norm)
                .map(|(g, n)| g * n)
                .collect(),
            conf_stats: conf_rows().map(|r| std::array::from_fn(|i| r[HIDDEN + i])).collect(),
            conf_bias: floats("conf.b0", CONF_HIDDEN)?,
            conf_out: floats("conf.w2", CONF_HIDDEN)?,
            conf_out_bias: floats("conf.b2", 1)?[0],
            tokens: (0..ROWS[0] + ROWS[1]).map(head_token_of_row).collect(),
        };
        let floats = |n: usize| gpu.alloc(n * F32);
        let halves = |n: usize| gpu.alloc(n * F16);
        let kv_scratch = LAYERS * STRIDE * KV_DIM;
        let scratch = Scratch {
            context: halves(LAYERS * STRIDE * HIDDEN)?,
            ctx_kv: [floats(kv_scratch)?, floats(kv_scratch)?],
            first_input: floats(STRIDE * HIDDEN)?,
            hidden: floats(HIDDEN)?,
            normed: halves(HIDDEN)?,
            q_raw: floats(ATTN)?,
            q: floats(ATTN)?,
            kv: [floats(KV_DIM)?, floats(KV_DIM)?],
            attended: halves(ATTN)?,
            projected: floats(HIDDEN)?,
            gate_up: [floats(FFN)?, floats(FFN)?],
            act: halves(FFN)?,
            final_normed: floats(HIDDEN)?,
            rotated: halves(HIDDEN)?,
            rows: floats(ROWS[0] + ROWS[1])?,
            conf: floats(CONF_HIDDEN)?,
            choice: gpu.alloc(16)?,
        };
        let pipelines = Pipelines {
            fuse: gpu.pipeline("draft_fuse")?,
            residual_norm: gpu.pipeline("draft_residual_norm")?,
            store: gpu.pipeline("draft_store")?,
            query: gpu.pipeline("draft_query")?,
            attention: gpu.pipeline("draft_attention")?,
            swiglu: gpu.pipeline("draft_swiglu")?,
            choose: gpu.pipeline("draft_choose")?,
            norm_rotate: gpu.pipeline("norm_rotate")?,
            dense_f16: gpu.pipeline("dense_f16")?,
            dense_f32: gpu.pipeline("dense_f32")?,
            nf4: ByRows::new(gpu, "Nf4")?,
            nf4_block: gpu.pipeline("Nf4_block")?,
        };
        Ok(Self {
            tap_norms,
            mix: at("fuse_ch_weight")?,
            final_norm: at("norm.weight")?,
            _weights: weights,
            buffer,
            fuse_norms,
            conf_hidden,
            layers,
            pipelines,
            scratch,
            host,
            last_row: 0,
            prepared: None,
        })
    }

    fn w(&self, offset: usize) -> Slice<'_> {
        self.buffer.at(offset)
    }

    /// `y[row] = W x[row]`; see `MetalEngine::nf`.
    fn nf4(
        &self,
        e: &Encoder,
        w: [Slice; 2],
        x: Slice,
        y: Slice,
        [cols, outs]: [usize; 2],
        rows: usize,
    ) {
        let (buffers, dims, tiles) = ([w[0], w[1], x, y], [cols as u32, outs as u32], outs / TILE);
        if rows <= FEW {
            let split = (256 / tiles).next_power_of_two().clamp(1, 8);
            e.bind(self.pipelines.nf4.get(rows), &buffers, dims).groups([tiles, 1, 1], 32 * split);
        } else {
            let grid = [tiles, rows.div_ceil(BLOCK), 1];
            e.bind(&self.pipelines.nf4_block, &buffers, dims).groups(grid, 32);
        }
    }

    fn matrix(&self, w: Matrix) -> [Slice<'_>; 2] {
        w.map(|offset| self.w(offset))
    }

    /// First part of the work after a batch of the main model: mixes the taps. The rest is in
    /// [`Self::encode_products`] and [`Self::encode_store`]; barriers go in between.
    pub(crate) fn encode_fuse(&self, e: &Encoder, taps: &Taps, rows: usize) {
        let s = &self.scratch;
        let mut args = [rows as u32, 0, 0, 0, STRIDE as u32];
        for (arg, &slot) in args[1..4].iter_mut().zip(&taps.slots) {
            *arg = slot as u32;
        }
        let buffers = [
            taps.states,
            taps.normed,
            self.w(self.tap_norms),
            self.w(self.mix),
            self.fuse_norms.at(0),
            s.context.at(0),
            s.first_input.at(0),
        ];
        e.bind(&self.pipelines.fuse, &buffers, args).groups([rows, 1, 1], 192);
    }

    pub(crate) fn encode_products(&self, e: &Encoder, rows: usize) {
        let s = &self.scratch;
        for (l, layer) in self.layers.iter().enumerate() {
            for (w, y) in layer.kv_ctx.iter().zip(&s.ctx_kv) {
                let x = s.context.at(l * STRIDE * HIDDEN * F16);
                let y = y.at(l * STRIDE * KV_DIM * F32);
                self.nf4(e, self.matrix(*w), x, y, [HIDDEN, KV_DIM], rows);
            }
        }
    }

    pub(crate) fn encode_store(&self, e: &Encoder, position: usize, rows: usize) {
        for (l, layer) in self.layers.iter().enumerate() {
            let [k, v] = [0, 1].map(|i| self.scratch.ctx_kv[i].at(l * STRIDE * KV_DIM * F32));
            self.store(e, layer, [k, v], layer.k_norm_ctx, position, rows);
        }
    }

    fn store(
        &self,
        e: &Encoder,
        layer: &Layer,
        [k, v]: [Slice; 2],
        norm: usize,
        position: usize,
        rows: usize,
    ) {
        let buffers = [k, v, self.w(norm), layer.keys.at(0), layer.values.at(0)];
        e.bind(&self.pipelines.store, &buffers, [position as u32, layer.capacity as u32])
            .groups([KV_HEADS, rows, 1], 32);
    }

    /// Notes that the main model finished a batch, of which `rows` rows count.
    pub(crate) fn set_rows(&mut self, rows: usize) {
        self.last_row = rows - 1;
        self.prepared = None;
    }

    /// Drops the last `rows` rows of the latest batch.
    pub(crate) fn drop_rows(&mut self, rows: usize) {
        self.last_row -= rows;
    }

    /// Starts guessing the token after `embedding`, which belongs to the token at `position`. The
    /// first guess (`depth` 0) starts from the main model's last state, later ones from the last
    /// guess.
    pub(crate) fn start_guess(
        &mut self,
        gpu: &Gpu,
        head: &SharedHead,
        embedding: &[f32],
        position: usize,
        depth: usize,
    ) -> Result<Submission> {
        let host = &self.host;
        let mut input = vec![0.0; HIDDEN];
        if depth == 0 {
            let first = &self.scratch.first_input.read::<f32>()[self.last_row * HIDDEN..][..HIDDEN];
            for c in 0..HIDDEN {
                input[c] = embedding[c] + host.gate_first[c] * first[c] + host.step_bias[c];
            }
        } else {
            let last = &self.scratch.hidden.read::<f32>()[..HIDDEN];
            let scale = (last.iter().map(|x| x * x).sum::<f32>() / HIDDEN as f32 + 1e-6).sqrt();
            for c in 0..HIDDEN {
                input[c] =
                    embedding[c] + host.gate_previous[c] * last[c] / scale + host.step_bias[c];
            }
        }
        self.scratch.hidden.write::<f32>()[..HIDDEN].copy_from_slice(&input);
        let recording = match self.prepared.take().filter(|(p, _)| *p == position) {
            Some((_, recording)) => recording,
            None => gpu.record(|e| self.encode_guess(e, head, position))?,
        };
        let submission = recording.submit();
        self.prepared =
            Some((position + 1, gpu.record(|e| self.encode_guess(e, head, position + 1))?));
        Ok(submission)
    }

    /// Waits for the guess and returns it with the GPU seconds it took.
    pub(crate) fn finish_guess(&mut self, submission: Submission) -> Result<(Guess, f64)> {
        let seconds = submission.wait()?;
        let choice = self.scratch.choice.read::<f32>();
        let row = self.scratch.choice.read::<u32>()[0] as usize;
        let (probability, second, entropy) = (choice[1], choice[2], choice[3]);
        ensure!(row < self.host.tokens.len() && probability.is_finite(), "the draft head failed");
        let stats = [probability, entropy, probability - second];
        let mut logit = self.host.conf_out_bias;
        for (i, hidden) in self.scratch.conf.read::<f32>()[..CONF_HIDDEN].iter().enumerate() {
            let extra: f32 = stats.iter().zip(self.host.conf_stats[i]).map(|(s, w)| s * w).sum();
            let x = hidden + self.host.conf_bias[i] + extra;
            logit += self.host.conf_out[i] * x / (1.0 + (-x).exp());
        }
        let confidence = 1.0 / (1.0 + (-logit).exp());
        Ok((Guess { token: self.host.tokens[row], probability, confidence }, seconds))
    }

    fn encode_guess(&self, e: &Encoder, head: &SharedHead, position: usize) {
        let (s, p) = (&self.scratch, &self.pipelines);
        let residual_norm = |y: &Buffer, norm: usize, skip: bool| {
            let buffers = [s.hidden.at(0), y.at(0), self.w(norm), s.normed.at(0)];
            e.bind(&p.residual_norm, &buffers, u32::from(skip)).groups([1, 1, 1], 192);
            e.barrier("draft norm");
        };
        let product = |w: Matrix, x: &Buffer, y: &Buffer, dims: [usize; 2]| {
            self.nf4(e, self.matrix(w), x.at(0), y.at(0), dims, 1);
        };
        for (l, layer) in self.layers.iter().enumerate() {
            residual_norm(&s.projected, layer.in_norm, l == 0);
            product(layer.q, &s.normed, &s.q_raw, [HIDDEN, ATTN]);
            for (w, y) in layer.kv.iter().zip(&s.kv) {
                product(*w, &s.normed, y, [HIDDEN, KV_DIM]);
            }
            e.barrier("draft proj");
            let buffers = [s.q_raw.at(0), self.w(layer.q_norm), s.q.at(0)];
            e.bind(&p.query, &buffers, position as u32).groups([HEADS, 1, 1], 32);
            self.store(e, layer, [s.kv[0].at(0), s.kv[1].at(0)], layer.k_norm, position, 1);
            e.barrier("draft prep");
            let buffers = [s.q.at(0), layer.keys.at(0), layer.values.at(0), s.attended.at(0)];
            let args = [position, layer.capacity, layer.window].map(|x| x as u32);
            let threads = 32 * (position + 1).min(layer.window).div_ceil(8).clamp(1, 32);
            e.bind(&p.attention, &buffers, args).groups([HEADS, 1, 1], threads);
            e.barrier("draft attention");
            product(layer.o, &s.attended, &s.projected, [ATTN, HIDDEN]);
            e.barrier("draft out");
            residual_norm(&s.projected, layer.post_norm, false);
            for (w, y) in layer.gate_up.iter().zip(&s.gate_up) {
                product(*w, &s.normed, y, [HIDDEN, FFN]);
            }
            e.barrier("draft up");
            e.bind(&p.swiglu, &[s.gate_up[0].at(0), s.gate_up[1].at(0), s.act.at(0)], ())
                .threads([FFN / 4, 1, 1], [256, 1, 1]);
            e.barrier("draft swiglu");
            product(layer.down, &s.act, &s.projected, [FFN, HIDDEN]);
            e.barrier("draft down");
        }
        // Only the sum is needed here; the final norm also has to be rotated.
        residual_norm(&s.projected, self.final_norm, false);
        let norm = self.w(self.final_norm);
        let [signs, q9] = head.rotation;
        let buffers =
            [s.hidden.at(0), norm, norm, norm, signs, q9, s.final_normed.at(0), s.rotated.at(0)];
        e.bind(&p.norm_rotate, &buffers, [1u32, 1]).groups([1, 1, 1], 256);
        e.barrier("draft norm");
        self.nf4(e, head.nf4, s.rotated.at(0), s.rows.at(0), [HIDDEN, ROWS[0]], 1);
        for (pipeline, w, y, outs) in [
            (&p.dense_f16, head.raw, s.rows.at(ROWS[0] * F32), ROWS[1]),
            (&p.dense_f32, self.conf_hidden.at(0), s.conf.at(0), CONF_HIDDEN),
        ] {
            e.bind(pipeline, &[w, s.final_normed.at(0), y], [HIDDEN as u32 / 4, outs as u32])
                .groups([outs.div_ceil(8), 1, 1], 256);
        }
        e.barrier("draft head");
        e.bind(&p.choose, &[s.rows.at(0), s.choice.at(0)], (ROWS[0] + ROWS[1]) as u32)
            .groups([1, 1, 1], 1024);
    }

    fn window(layer: &Layer, position: usize) -> Range<usize> {
        position - position.min(layer.window)..position
    }

    pub(crate) fn snapshot(&self, position: usize) -> DraftSnapshot {
        let windows = self.layers.iter().map(|layer| {
            [&layer.keys, &layer.values].map(|cache| {
                let cache = cache.read::<f16>();
                let rows = ring_rows(layer.capacity, Self::window(layer, position));
                rows.flat_map(|at| &cache[at..at + HEAD_DIM]).copied().collect()
            })
        });
        let first = &self.scratch.first_input.read::<f32>()[self.last_row * HIDDEN..][..HIDDEN];
        DraftSnapshot { windows: windows.collect(), first_input: first.to_vec() }
    }

    pub(crate) fn restore(&mut self, snapshot: &DraftSnapshot, position: usize) {
        for (layer, saved) in self.layers.iter_mut().zip(&snapshot.windows) {
            let window = Self::window(layer, position);
            for (cache, saved) in [&mut layer.keys, &mut layer.values].into_iter().zip(saved) {
                let cache = cache.write::<f16>();
                let rows = ring_rows(layer.capacity, window.clone());
                for (at, row) in rows.zip(saved.chunks_exact(HEAD_DIM)) {
                    cache[at..at + HEAD_DIM].copy_from_slice(row);
                }
            }
        }
        self.scratch.first_input.write::<f32>()[..HIDDEN].copy_from_slice(&snapshot.first_input);
        self.set_rows(1);
    }
}
