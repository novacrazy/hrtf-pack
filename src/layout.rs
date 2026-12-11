//! Measurement grid: elevation rings with uniformly spaced azimuths, in SOFA
//! order (ring by ring, azimuth ascending from 0).

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ring {
    /// Elevation in degrees.
    pub elevation: f32,
    /// Number of azimuths, spaced `360 / count` degrees apart starting at 0.
    pub count: usize,
}

/// Ascending tap boundaries splitting each IR into regions.
pub(crate) struct Bounds(pub Vec<usize>);

impl Bounds {
    pub fn valid(b: &[usize], taps: usize) -> bool {
        b.len() <= u8::MAX as usize
            && b.windows(2).all(|w| w[0] < w[1])
            && b.last().is_none_or(|&v| v < taps)
    }

    pub fn regions(&self) -> usize {
        self.0.len() + 1
    }

    pub fn region(&self, n: usize) -> usize {
        self.0.iter().filter(|&&b| n >= b).count()
    }
}

pub(crate) struct Layout {
    pub taps: usize,
    pub rings: Vec<Ring>,
    pub ring_start: Vec<usize>,
    /// Regions with separate predictor models.
    pub pred: Bounds,
    /// Regions with separate entropy-coder contexts.
    pub ctx: Bounds,
    len: usize,
}

impl Layout {
    pub fn new(taps: usize, rings: Vec<Ring>, pred: Bounds, ctx: Bounds) -> Layout {
        let mut ring_start = Vec::with_capacity(rings.len());
        let mut len = 0;
        for r in &rings {
            ring_start.push(len);
            len += r.count;
        }
        Layout {
            taps,
            rings,
            ring_start,
            pred,
            ctx,
            len,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn ring_of(&self, m: usize) -> (usize, usize) {
        let r = self
            .ring_start
            .iter()
            .rposition(|&s| s <= m)
            .expect("ring_start[0] == 0");
        (r, m - self.ring_start[r])
    }

    /// Index of the measurement at the mirrored azimuth (360 - az).
    pub fn mirror(&self, m: usize) -> usize {
        let (r, k) = self.ring_of(m);
        let n = self.rings[r].count;
        self.ring_start[r] + (n - k) % n
    }

    /// Coding order: per ring, even azimuths first, then odd ones (which then
    /// have both azimuth neighbours available).
    pub fn order(&self) -> Vec<usize> {
        let mut o = Vec::with_capacity(self.len);
        for (r, ring) in self.rings.iter().enumerate() {
            let s = self.ring_start[r];
            o.extend((0..ring.count).step_by(2).map(|k| s + k));
            o.extend((1..ring.count).step_by(2).map(|k| s + k));
        }
        o
    }

    /// Already-coded neighbours used as prediction sources. Even azimuth:
    /// [k-2, below floor, below ceil]. Odd azimuth: [k-1, k+1, below nearest].
    pub fn sources(&self, m: usize) -> [Option<usize>; 3] {
        let (r, k) = self.ring_of(m);
        let n = self.rings[r].count;
        let s = self.ring_start[r];
        let (lo, hi, near) = if r > 0 {
            let nb = self.rings[r - 1].count;
            let sb = self.ring_start[r - 1];
            let a = k * nb;
            let fl = a / n;
            let lo = sb + fl % nb;
            let hi = sb + a.div_ceil(n) % nb;
            // Keep the two below-sources distinct when the azimuth lands exactly.
            let hi = if hi == lo { sb + (fl + 1) % nb } else { hi };
            (Some(lo), Some(hi), Some(sb + ((2 * a + n) / (2 * n)) % nb))
        } else {
            (None, None, None)
        };
        if k % 2 == 0 {
            [(k >= 2).then(|| s + k - 2).or(hi), lo, hi]
        } else {
            // k + 1 is even (or wraps to 0), so it is already coded.
            [Some(s + k - 1), Some(s + (k + 1) % n), near]
        }
    }

    /// Pass index for model selection: even or odd azimuth.
    pub fn pass(&self, m: usize) -> usize {
        self.ring_of(m).1 % 2
    }
}
