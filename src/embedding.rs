//! Token embeddings, decoded on the CPU from their four frequency tiers.

use anyhow::Result;
use half::f16;

use crate::{
    codec::{self, Codebook, Rotation},
    container::Container,
    cpu::rms_norm,
};

const HIDDEN: usize = 2304;
/// Row counts of the NF4, NF3 and trellis tiers.
const TIER_ROWS: [usize; 3] = [16384, 32768, 150_848];

#[derive(Debug)]
pub struct Embedding<'a> {
    tier: &'a [u8],
    row: &'a [u32],
    nf4: (&'a [u8], &'a [f16]),
    nf3: (&'a [u8], &'a [f16]),
    tail: (&'a [u8], &'a [f16]),
    raw: &'a [f32],
    rot: Rotation,
    norm: &'a [f32],
    codebook: Codebook,
    eps: f32,
}

impl<'a> Embedding<'a> {
    pub fn new(c: &'a Container) -> Result<Self> {
        let vocab = c.config.unpadded_vocab_size;
        let [n4, n3, nt] = TIER_ROWS;
        Ok(Self {
            tier: c.tensor("embed.tier_of_tok", vocab)?,
            row: c.tensor("embed.row_of_tok", vocab)?,
            nf4: (c.tensor("embed.q4_q", n4 * 1152)?, c.tensor("embed.q4_sc", n4 * 18)?),
            nf3: (c.tensor("embed.q3_q", n3 * 864)?, c.tensor("embed.q3_sc", n3 * 18)?),
            tail: (c.tensor("embed.tail_p", nt * 504)?, c.tensor("embed.tail_al", nt)?),
            raw: c.tensor("embed.t0_w", c.head_meta.n0 * HIDDEN)?,
            rot: Rotation {
                signs: c.tensor("embed.sg", HIDDEN)?.to_vec(),
                q: c.tensor("embed.Q", 81)?.to_vec(),
            },
            norm: c.tensor("side.embed_tokens.embed_norm.weight", HIDDEN)?,
            codebook: Codebook::new(c.tensor("vocab_cb128k", 16384 * 4)?),
            eps: c.config.rms_norm_eps,
        })
    }

    /// Normalised embedding of `token`, which must be below the vocabulary size.
    pub fn embed(&self, token: u32) -> Vec<f32> {
        let row = self.row[token as usize] as usize;
        let mut coded = vec![0.0; HIDDEN];
        match self.tier[token as usize] {
            0 => codec::decode_embed_nf4(
                &self.nf4.0[row * 1152..],
                &self.nf4.1[row * 18..],
                &mut coded,
            ),
            1 => codec::decode_embed_nf3(
                &self.nf3.0[row * 864..],
                &self.nf3.1[row * 18..],
                &mut coded,
            ),
            2 => {
                for (t, out) in coded.chunks_exact_mut(576).enumerate() {
                    self.codebook.decode_bytes(&self.tail.0[row * 504 + t * 126..][..126], 7, out);
                }
                let scale = self.tail.1[row].to_f32();
                coded.iter_mut().for_each(|x| *x *= scale);
            }
            _ => return rms_norm(&self.raw[row * HIDDEN..][..HIDDEN], Some(self.norm), self.eps),
        }
        rms_norm(&self.rot.invert(&coded), Some(self.norm), self.eps)
    }
}
