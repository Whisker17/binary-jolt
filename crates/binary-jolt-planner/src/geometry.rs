//! Level geometries `(k, c, d)` of an opening.

/// One level's lanes `k`, message variables `c` and domain variables `d`.
pub type Shape = (u32, u32, u32);

/// `k_0`: the largest `k <= min(5, mu - 2)` with `2^(mu-k) + k < 2^(mu-k+r0)` (a Johnson
/// fold round needs `K + k < n`).
fn level0_lanes(mu: u32, r0: u32) -> u32 {
    let mut k = mu.saturating_sub(2).min(5);
    while k > 0 && (1_u64 << (mu - k)) + u64::from(k) >= 1_u64 << (mu - k + r0) {
        k -= 1;
    }
    k
}

/// Level 0's `(k, c, d)`.
pub fn level0_layout(mu: u32, r0: u32) -> Shape {
    let k0 = level0_lanes(mu, r0);
    (k0, mu - k0, mu - k0 + r0)
}

/// Successors satisfying the shrinking domain and codeword hypotheses.
pub(crate) fn successors(
    (k, c, d): Shape,
    reset_rate: Option<u32>,
    step: u32,
) -> impl Iterator<Item = Shape> {
    let lanes = if c <= 2 { 0 } else { (c - 2).min(8) };
    (2..=lanes).filter_map(move |kn| {
        let cn = c - kn;
        let dn = match reset_rate {
            Some(r1) => cn + r1,
            None => d.checked_sub(step)?,
        };
        (dn > cn && dn < d && dn + kn < d + k && (1_u64 << cn) + u64::from(kn) < 1_u64 << dn)
            .then_some((kn, cn, dn))
    })
}
