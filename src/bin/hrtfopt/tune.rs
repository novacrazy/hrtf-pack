//! Parallel local search over codec parameters, scored by packed size.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use hrtf_pack::Params;

const LAMBDA: &[f64] = &[0.98, 0.985, 0.99, 0.992, 0.995, 0.997, 0.998, 0.999, 0.9995];
const OWN: &[usize] = &[2, 4, 6, 8, 10, 12, 16];
const WINDOW: &[usize] = &[1, 2, 3, 4, 5];
const MANTISSA: &[u32] = &[0, 1, 2, 3];
const RATE: &[u32] = &[4, 5, 6, 7];
const AVG_SHIFT: &[u32] = &[2, 3, 4, 5];
const STAGE2: &[usize] = &[0, 4, 8, 16, 32];
/// First region boundary, in taps relative to the early-onset estimate.
const START: &[i32] = &[-32, -24, -16, -12, -8, -4, 0, 4, 8, 12, 16];
/// Boundary growth: bounds sit at start + c * (2^i - 1).
const GROWTH: &[usize] = &[4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64];

/// Ladder lengths, in `Knobs` order.
const LADDERS: [usize; 10] = [
    LAMBDA.len(),
    OWN.len(),
    WINDOW.len(),
    MANTISSA.len(),
    RATE.len(),
    AVG_SHIFT.len(),
    STAGE2.len(),
    START.len(),
    GROWTH.len(),
    GROWTH.len(),
];

/// Ladder indices: lambda, own, window, mantissa, rate, avg_shift, stage2,
/// start, pred growth, ctx growth.
pub type Knobs = [usize; 10];

/// The MIT KEMAR defaults on the ladders, with bounds from the onset estimate.
pub const START_KNOBS: Knobs = [3, 2, 2, 2, 1, 1, 3, 6, 4, 2];

/// Knobs searched at each level. Level 1 covers the ones that matter most.
fn searched(level: u8) -> &'static [usize] {
    match level {
        0 => &[],
        1 => &[0, 7, 8, 9],
        _ => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    }
}

fn bounds(start: i32, c: usize, taps: usize) -> Vec<usize> {
    let start = start.max(1) as usize;
    let mut b = Vec::new();
    let mut i = 0u32;
    while let Some(v) = (c << i).checked_sub(c).map(|d| start + d)
        && v < taps
        && b.len() < 16
    {
        b.push(v);
        i += 1;
    }
    b
}

pub fn params(k: &Knobs, onset: i32, taps: usize) -> Params {
    let start = onset + START[k[7]];
    Params {
        lambda: LAMBDA[k[0]],
        own: OWN[k[1]],
        window: WINDOW[k[2]],
        mantissa_bits: MANTISSA[k[3]],
        rate: RATE[k[4]],
        avg_shift: AVG_SHIFT[k[5]],
        stage2_order: STAGE2[k[6]],
        pred_bounds: bounds(start, GROWTH[k[8]], taps),
        ctx_bounds: bounds(start, GROWTH[k[9]], taps),
        ..Params::default()
    }
}

/// Runs `f` over `items` on `jobs` threads, results in item order.
pub fn par_map<T: Sync, R: Send>(items: &[T], jobs: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<R>>> = Mutex::new((0..items.len()).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..jobs.min(items.len()).max(1) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    let r = f(item);
                    out.lock().expect("no panics while held")[i] = Some(r);
                }
            });
        }
    });
    out.into_inner()
        .expect("no panics while held")
        .into_iter()
        .map(|r| r.expect("every item ran"))
        .collect()
}

pub struct Search {
    pub best: Knobs,
    pub best_size: usize,
    pub evaluated: usize,
    pub rounds: usize,
}

/// Best-improvement local search: each round scores every one- (and at level 3,
/// two-) step move of every searched knob in parallel and takes the best.
/// `first` is the packed size at [`START_KNOBS`].
pub fn search(
    level: u8,
    jobs: usize,
    first: usize,
    eval: impl Fn(&Knobs) -> Option<usize> + Sync,
    mut log: impl FnMut(usize, usize, &Knobs),
) -> Search {
    let mut seen: HashMap<Knobs, Option<usize>> = HashMap::new();
    let start = START_KNOBS;
    seen.insert(start, Some(first));
    let (mut best, mut best_size) = (start, first);
    // Level 3 follows the level-2 path, then tries two-step moves whenever
    // single steps stall, returning to single steps after each gain.
    let mut wide = false;
    let mut rounds = 0;
    loop {
        let reach: &[isize] = if wide { &[-2, 2] } else { &[-1, 1] };
        let mut moves = Vec::new();
        for &d in searched(level) {
            for &step in reach {
                let i = best[d] as isize + step;
                if (0..LADDERS[d] as isize).contains(&i) {
                    let mut k = best;
                    k[d] = i as usize;
                    if !seen.contains_key(&k) && !moves.contains(&k) {
                        moves.push(k);
                    }
                }
            }
        }
        if moves.is_empty() {
            if level >= 3 && !wide {
                wide = true;
                continue;
            }
            break;
        }
        rounds += 1;
        let sizes = par_map(&moves, jobs, &eval);
        let mut improved = false;
        for (k, size) in moves.into_iter().zip(sizes) {
            seen.insert(k, size);
            if let Some(s) = size
                && s < best_size
            {
                (best, best_size, improved) = (k, s, true);
            }
        }
        log(rounds, best_size, &best);
        if improved {
            wide = false;
        } else if level >= 3 && !wide {
            wide = true;
        } else {
            break;
        }
    }
    Search {
        best,
        best_size,
        evaluated: seen.len(),
        rounds,
    }
}
