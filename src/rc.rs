//! LZMA-style binary range coder and the adaptive residual model.

use crate::params::Params;

const PROB_BITS: u32 = 12;
const PROB_ONE: u16 = 1 << PROB_BITS;
const TOP: u32 = 1 << 24;

#[derive(Clone, Copy)]
pub(crate) struct Prob(u16);

impl Default for Prob {
    fn default() -> Self {
        Prob(PROB_ONE / 2)
    }
}

#[cfg(feature = "encode")]
pub(crate) struct Encoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
    rate: u32,
}

#[cfg(feature = "encode")]
impl Encoder {
    pub fn new(rate: u32) -> Self {
        Encoder {
            low: 0,
            range: u32::MAX,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
            rate,
        }
    }

    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    fn normalize(&mut self) {
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    pub fn bit(&mut self, p: &mut Prob, bit: bool) {
        let bound = (self.range >> PROB_BITS) * p.0 as u32;
        if bit {
            self.low += bound as u64;
            self.range -= bound;
            p.0 -= p.0 >> self.rate;
        } else {
            self.range = bound;
            p.0 += (PROB_ONE - p.0) >> self.rate;
        }
        self.normalize();
    }

    pub fn direct(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            self.range >>= 1;
            if (v >> i) & 1 != 0 {
                self.low += self.range as u64;
            }
            self.normalize();
        }
    }

    pub fn tree(&mut self, probs: &mut [Prob], nbits: u32, v: u32) {
        let mut node = 1;
        for i in (0..nbits).rev() {
            let b = (v >> i) & 1 != 0;
            self.bit(&mut probs[node], b);
            node = (node << 1) | b as usize;
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        // The first byte is always zero, and the decoder never reads it.
        self.out.remove(0);
        self.out
    }
}

pub(crate) struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
    rate: u32,
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8], rate: u32) -> Self {
        let mut d = Decoder {
            data,
            pos: 0,
            range: u32::MAX,
            code: 0,
            rate,
        };
        for _ in 0..4 {
            d.code = (d.code << 8) | d.next() as u32;
        }
        d
    }

    fn next(&mut self) -> u8 {
        // Reading past the end yields zeros. Corruption is caught by the checksum,
        // and a long overrun by `overrun`.
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    /// Whether decoding has read well past the end of the payload, which a
    /// stream the encoder wrote never does.
    pub fn overrun(&self) -> bool {
        self.pos > self.data.len() + 4
    }

    fn normalize(&mut self) {
        while self.range < TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next() as u32;
        }
    }

    pub fn bit(&mut self, p: &mut Prob) -> bool {
        let bound = (self.range >> PROB_BITS) * p.0 as u32;
        let bit = self.code >= bound;
        if bit {
            self.code -= bound;
            self.range -= bound;
            p.0 -= p.0 >> self.rate;
        } else {
            self.range = bound;
            p.0 += (PROB_ONE - p.0) >> self.rate;
        }
        self.normalize();
        bit
    }

    pub fn direct(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            self.range >>= 1;
            let b = self.code >= self.range;
            if b {
                self.code -= self.range;
            }
            v = (v << 1) | b as u32;
            self.normalize();
        }
        v
    }

    pub fn tree(&mut self, probs: &mut [Prob], nbits: u32) -> u32 {
        let mut node = 1;
        for _ in 0..nbits {
            node = (node << 1) | self.bit(&mut probs[node]) as usize;
        }
        (node - (1 << nbits)) as u32
    }
}

/// Magnitude contexts (octaves of the running mean |residual|).
const NCTX: usize = 24;
const LEN_BITS: u32 = 5;
/// Largest `Params::mantissa_bits`.
const MAX_MODELED: usize = 3;

/// Residual model: bit-length of |r| through a binary tree selected by
/// (magnitude context, tap region), top mantissa bits modeled, the rest
/// direct, then the sign conditioned on the previous sign.
pub(crate) struct Model {
    len_tree: Vec<[Prob; 1 << LEN_BITS]>,
    mant: [[Prob; 1 << MAX_MODELED]; 32],
    sign: [Prob; 3],
    regions: usize,
    avg_shift: u32,
    modeled: u32,
    avg: u32,
    last_sign: usize,
}

fn bitlen(v: u32) -> u32 {
    32 - v.leading_zeros()
}

impl Model {
    pub fn new(p: &Params, regions: usize) -> Self {
        Model {
            len_tree: vec![[Prob::default(); 1 << LEN_BITS]; NCTX * regions],
            mant: [[Prob::default(); 1 << MAX_MODELED]; 32],
            sign: [Prob::default(); 3],
            regions,
            avg_shift: p.avg_shift,
            modeled: p.mantissa_bits,
            avg: 0,
            last_sign: 0,
        }
    }

    fn ctx(&self, region: usize) -> usize {
        (bitlen(self.avg >> 2) as usize).min(NCTX - 1) * self.regions + region
    }

    fn update(&mut self, r: i32) {
        // avg tracks 16 * mean |r|.
        let m = r.unsigned_abs().min(1 << 24);
        self.avg = self.avg - (self.avg >> self.avg_shift) + ((m << 4) >> self.avg_shift);
        self.last_sign = (r > 0) as usize + 2 * (r < 0) as usize;
    }

    #[cfg(feature = "encode")]
    pub fn encode(&mut self, e: &mut Encoder, region: usize, r: i32) {
        let m = r.unsigned_abs();
        let len = bitlen(m);
        let c = self.ctx(region);
        e.tree(&mut self.len_tree[c], LEN_BITS, len);
        if len >= 2 {
            let nm = len - 1;
            let modeled = nm.min(self.modeled);
            let mut node = 1;
            for i in 0..modeled {
                let b = (m >> (nm - 1 - i)) & 1 != 0;
                e.bit(&mut self.mant[len as usize][node], b);
                node = (node << 1) | b as usize;
            }
            let rest = nm - modeled;
            e.direct(m & ((1 << rest) - 1), rest);
        }
        if m != 0 {
            e.bit(&mut self.sign[self.last_sign], r < 0);
        }
        self.update(r);
    }

    pub fn decode(&mut self, d: &mut Decoder, region: usize) -> i32 {
        let c = self.ctx(region);
        let len = d.tree(&mut self.len_tree[c], LEN_BITS);
        let mut m = (len != 0) as u32;
        if len >= 2 {
            let nm = len - 1;
            let modeled = nm.min(self.modeled);
            let mut node = 1;
            for _ in 0..modeled {
                let b = d.bit(&mut self.mant[len as usize][node]);
                node = (node << 1) | b as usize;
                m = (m << 1) | b as u32;
            }
            let rest = nm - modeled;
            m = (m << rest) | d.direct(rest);
        }
        let mut r = m as i32;
        if m != 0 && d.bit(&mut self.sign[self.last_sign]) {
            r = -r;
        }
        self.update(r);
        r
    }
}
