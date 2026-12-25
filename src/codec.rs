//! Weight codecs of the `FV51MAC1` format.
//!
//! All matrices act on *rotated* inputs (see [`Rotation`]) and are tiled 32 rows at a time so one
//! SIMD group decodes one row per lane.
//!
//! * NF4 / NF3 / NF5: scalar normal-float levels times a per-row, per-column-group fp16 scale.
//! * Trellis: 4-vectors from a 16-bit-state codebook. Each row of a 576-column tile is a
//!   tail-biting MSB-first bitstream of 144 `rate`-bit symbols; the state of symbol `i` is the 16
//!   bits ending with it. A per-row scale applies on top.

use half::f16;
use rayon::prelude::*;

pub const NF4: [f32; 16] = mirror([
    -2.732_421_9,
    -2.068_359_4,
    -1.618_164_1,
    -1.255_859_4,
    -0.942_382_8,
    -0.656_738_3,
    -0.387_939_45,
    -0.128_417_97,
]);
pub const NF3: [f32; 8] = mirror([-2.152_343_8, -1.343_75, -0.755_859_4, -0.245_117_19]);
pub const NF5: [f32; 32] = mirror([
    -3.261_718_8,
    -2.691_406_3,
    -2.318_359_4,
    -2.029_296_9,
    -1.788_085_9,
    -1.577_148_4,
    -1.387_695_3,
    -1.212_890_6,
    -1.049_804_7,
    -0.895_507_8,
    -0.748_046_9,
    -0.605_468_75,
    -0.467_285_16,
    -0.331_787_1,
    -0.198_364_26,
    -0.065_979_004,
]);

/// Extends the negative half of a symmetric level table with its mirrored positive half.
const fn mirror<const H: usize, const N: usize>(half: [f32; H]) -> [f32; N] {
    assert!(N == 2 * H);
    let mut out = [0.0; N];
    let mut i = 0;
    while i < H {
        out[i] = half[i];
        out[N - 1 - i] = -half[i];
        i += 1;
    }
    out
}

pub const TILE_ROWS: usize = 32;
const TRELLIS_COLS: usize = 576;
const SYMBOLS: usize = TRELLIS_COLS / 4;
/// Global gain of the trellis codebooks.
const TRELLIS_GAIN: f32 = 8.0 / 9.0;

/// Encodings of the dense (non-expert) projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalFloat {
    Nf4G128,
    Nf3G128,
    Nf5G64,
}

impl NormalFloat {
    pub const fn group_cols(self) -> usize {
        match self {
            Self::Nf4G128 | Self::Nf3G128 => 128,
            Self::Nf5G64 => 64,
        }
    }

    /// Bytes of one 32-row x `group_cols` tile.
    pub const fn tile_bytes(self) -> usize {
        match self {
            Self::Nf4G128 => 2048,
            Self::Nf3G128 => 1536,
            Self::Nf5G64 => 1280,
        }
    }
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]])
}

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

/// Decodes one row of a normal-float tile to unscaled levels.
fn decode_nf_row(format: NormalFloat, tile: &[u8], lane: usize, out: &mut [f32]) {
    match format {
        NormalFloat::Nf4G128 => {
            for (w, cols) in out.chunks_exact_mut(8).enumerate() {
                let word = u32_at(tile, ((w / 4) * 32 + lane) * 16 + (w % 4) * 4);
                for (n, v) in cols.iter_mut().enumerate() {
                    *v = NF4[(word >> (4 * n) & 15) as usize];
                }
            }
        }
        NormalFloat::Nf3G128 => {
            for (w, cols) in out.chunks_exact_mut(16).enumerate() {
                let low = u32_at(tile, ((w / 4) * 32 + lane) * 16 + (w % 4) * 4);
                let high = u32_at(tile, 1024 + lane * 16 + (w / 2) * 4) >> ((w % 2) * 16);
                for (n, v) in cols.iter_mut().enumerate() {
                    let index = (low >> (2 * n) & 3) | (high >> n & 1) << 2;
                    *v = NF3[index as usize];
                }
            }
        }
        NormalFloat::Nf5G64 => {
            for (w, cols) in out.chunks_exact_mut(8).enumerate() {
                let low = u32_at(tile, ((w / 4) * 32 + lane) * 16 + (w % 4) * 4);
                let high = u32_at(tile, 1024 + lane * 8 + (w / 4) * 4) >> ((w % 4) * 8);
                for (n, v) in cols.iter_mut().enumerate() {
                    let index = (low >> (4 * n) & 15) | (high >> n & 1) << 4;
                    *v = NF5[index as usize];
                }
            }
        }
    }
}

/// `out = W x` for a normal-float matrix with `out.len()` rows and `x.len()` columns.
pub fn nf_matvec(format: NormalFloat, payload: &[u8], scales: &[f16], x: &[f32], out: &mut [f32]) {
    let group = format.group_cols();
    let groups = x.len() / group;
    assert_eq!(payload.len(), out.len() / TILE_ROWS * groups * format.tile_bytes());
    assert_eq!(scales.len(), out.len() * groups);
    out.par_chunks_mut(TILE_ROWS).enumerate().for_each(|(t, rows)| {
        let mut levels = [0.0f32; 128];
        let levels = &mut levels[..group];
        for (g, xg) in x.chunks_exact(group).enumerate() {
            let tile = t * groups + g;
            let bytes = &payload[tile * format.tile_bytes()..][..format.tile_bytes()];
            for (lane, y) in rows.iter_mut().enumerate() {
                decode_nf_row(format, bytes, lane, levels);
                *y += dot(levels, xg) * scales[tile * TILE_ROWS + lane].to_f32();
            }
        }
    });
}

/// 4-vector codebook expanded over all 65536 trellis states, with [`TRELLIS_GAIN`] applied.
#[derive(Debug)]
pub struct Codebook(Vec<[f32; 4]>);

impl Codebook {
    /// `base` holds 16384 fp16 4-vectors.
    pub fn new(base: &[f16]) -> Self {
        assert_eq!(base.len(), 16384 * 4);
        let expand = |state: u16| {
            let mut h = state ^ (state >> 8);
            h = h.wrapping_mul(0x88B5);
            h ^= h >> 7;
            h = h.wrapping_mul(0xDB2D);
            let index = usize::from((h ^ (h >> 9)) & 0xFFF) | usize::from(h >> 14) << 12;
            let mut v: [f32; 4] =
                std::array::from_fn(|i| base[index * 4 + i].to_f32() * TRELLIS_GAIN);
            if h & 0x1000 != 0 {
                v[2] = -v[2];
            }
            if h & 0x2000 != 0 {
                v[3] = -v[3];
            }
            v
        };
        Self((0..=u16::MAX).map(expand).collect())
    }

    /// Decodes one row of a trellis tile, as stored for the experts and LM-head tier 3.
    fn dot_row(&self, tile: &[u8], rate: usize, lane: usize, x: &[f32]) -> f32 {
        // Per 16 symbols the row's `rate * 16` bits are split into lane-interleaved planes.
        let chunk_bytes = 64 * rate;
        let load = |chunk: usize| -> u128 {
            let c = &tile[chunk * chunk_bytes..][..chunk_bytes];
            if rate == 8 {
                (0..4).fold(0, |acc, w| acc << 32 | u128::from(u32_at(c, lane * 16 + w * 4)))
            } else {
                let mut bits =
                    u128::from(u32_at(c, lane * 8)) << 32 | u128::from(u32_at(c, lane * 8 + 4));
                if rate >= 6 {
                    bits = bits << 32 | u128::from(u32_at(c, 256 + lane * 4));
                }
                if rate == 5 {
                    bits = bits << 16 | u128::from(u16_at(c, 256 + lane * 2));
                } else if rate == 7 {
                    bits = bits << 16 | u128::from(u16_at(c, 384 + lane * 2));
                }
                bits
            }
        };
        let mut acc = [0.0f32; 4];
        let mut history = load(SYMBOLS / 16 - 1) as u16;
        for (chunk, xc) in x.chunks_exact(64).enumerate() {
            let bits = load(chunk);
            for (i, xs) in xc.chunks_exact(4).enumerate() {
                let end = (i + 1) * rate;
                // The state is the 16 bits ending at `end`, reaching into the previous chunk.
                let mut state = (bits >> (16 * rate - end)) as u16;
                if end < 16 {
                    state |= history << end;
                }
                let w = &self.0[usize::from(state)];
                for k in 0..4 {
                    acc[k] += w[k] * xs[k];
                }
            }
            history = bits as u16;
        }
        acc.iter().sum()
    }

    /// `out = diag(scales) W x` for a trellis matrix with `x.len()` columns.
    pub fn matvec(&self, payload: &[u8], rate: usize, scales: &[f16], x: &[f32], out: &mut [f32]) {
        let col_tiles = x.len() / TRELLIS_COLS;
        let tile_bytes = trellis_tile_bytes(rate);
        out.par_chunks_mut(TILE_ROWS).enumerate().for_each(|(t, rows)| {
            for (lane, y) in rows.iter_mut().enumerate() {
                let sum: f32 = x
                    .chunks_exact(TRELLIS_COLS)
                    .enumerate()
                    .map(|(c, xc)| {
                        let tile = &payload[(t * col_tiles + c) * tile_bytes..][..tile_bytes];
                        self.dot_row(tile, rate, lane, xc)
                    })
                    .sum();
                *y = sum * scales[t * TILE_ROWS + lane].to_f32();
            }
        });
    }

    /// Decodes 576 columns of an embedding tail row: the same trellis, stored as plain bytes.
    pub fn decode_bytes(&self, bytes: &[u8], rate: usize, out: &mut [f32]) {
        let symbol = |i: usize| -> u32 {
            let bit = i * rate;
            let pair = u32::from(bytes[bit / 8]) << 8
                | u32::from(bytes.get(bit / 8 + 1).copied().unwrap_or(0));
            pair >> (16 - bit % 8 - rate) & ((1 << rate) - 1)
        };
        let mut state = 0u32;
        for i in SYMBOLS - 16usize.div_ceil(rate)..SYMBOLS {
            state = state << rate | symbol(i);
        }
        for (i, v) in out.chunks_exact_mut(4).enumerate() {
            state = state << rate | symbol(i);
            v.copy_from_slice(&self.0[usize::from(state as u16)]);
        }
    }
}

/// Bytes of one 32-row x 576-column trellis tile.
pub const fn trellis_tile_bytes(rate: usize) -> usize {
    TILE_ROWS * SYMBOLS * rate / 8
}

/// Decodes an NF4 embedding row (two low-first nibbles per byte, 128-column scales).
pub fn decode_embed_nf4(row: &[u8], scales: &[f16], out: &mut [f32]) {
    for (i, v) in out.iter_mut().enumerate() {
        let nibble = row[i / 2] >> (4 * (i % 2)) & 15;
        *v = NF4[usize::from(nibble)] * scales[i / 128].to_f32();
    }
}

/// Decodes an NF3 embedding row (eight little-endian 3-bit levels per 3 bytes).
pub fn decode_embed_nf3(row: &[u8], scales: &[f16], out: &mut [f32]) {
    for (i, v) in out.iter_mut().enumerate() {
        let b = &row[i / 8 * 3..][..3];
        let word = u32::from(b[0]) | u32::from(b[1]) << 8 | u32::from(b[2]) << 16;
        *v = NF3[(word >> (3 * (i % 8)) & 7) as usize] * scales[i / 128].to_f32();
    }
}

/// Orthogonal input rotation `y = (Q ⊗ H) diag(signs) x`, with `H` a normalised Walsh-Hadamard
/// transform inside each of the `Q`-mixed blocks.
#[derive(Debug, Clone)]
pub struct Rotation {
    pub signs: Vec<f32>,
    pub q: Vec<f32>,
}

impl Rotation {
    fn blocks(&self) -> usize {
        self.q.len().isqrt()
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let blocks = self.blocks();
        let width = x.len() / blocks;
        let mut out = vec![0.0; x.len()];
        for (b, y) in out.chunks_exact_mut(width).enumerate() {
            for k in 0..blocks {
                let q = self.q[b * blocks + k];
                for i in 0..width {
                    y[i] += q * self.signs[k * width + i] * x[k * width + i];
                }
            }
            hadamard(y);
        }
        out
    }

    /// Inverse of [`Self::apply`].
    pub fn invert(&self, x: &[f32]) -> Vec<f32> {
        let blocks = self.blocks();
        let width = x.len() / blocks;
        let mut out = vec![0.0; x.len()];
        for (b, y) in out.chunks_exact_mut(width).enumerate() {
            for k in 0..blocks {
                let q = self.q[k * blocks + b];
                for i in 0..width {
                    y[i] += q * x[k * width + i];
                }
            }
            hadamard(y);
            for i in 0..width {
                y[i] *= self.signs[b * width + i];
            }
        }
        out
    }
}

fn hadamard(v: &mut [f32]) {
    let mut half = 1;
    while half < v.len() {
        for block in v.chunks_exact_mut(2 * half) {
            let (a, b) = block.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    let scale = 1.0 / (v.len() as f32).sqrt();
    v.iter_mut().for_each(|x| *x *= scale);
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let (ac, bc) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(x, y)| x * y).sum();
    for (a, b) in ac.zip(bc) {
        for i in 0..16 {
            acc[i] += a[i] * b[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_round_trips() {
        let c = std::f32::consts::FRAC_1_SQRT_2;
        let signs = (0..512).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let r = Rotation { signs, q: vec![c, c, c, -c] };
        let x: Vec<f32> = (0..512).map(|i| (i as f32 * 0.37).sin()).collect();
        let back = r.invert(&r.apply(&x));
        assert!(x.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn level_tables_are_antisymmetric() {
        assert!((0..16).all(|i| NF4[i] == -NF4[15 - i]));
        assert!((0..32).all(|i| NF5[i] == -NF5[31 - i]));
        assert!(NF3.is_sorted() && NF4.is_sorted() && NF5.is_sorted());
    }
}
