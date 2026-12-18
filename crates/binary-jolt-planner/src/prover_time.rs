//! Prover picoseconds for reporting opening work on the reference machine.

use binary_jolt_verifier::whir::params::LevelKind;

use crate::levels::Level;

const FIRST_FOLD_PS: u128 = 472;
const LEVEL_PS: u128 = 1_260_000_000;
const ENCODE_PS: u128 = 290;
const LEAF_PS: u128 = 10_123;
const ROUND_PS: u128 = 35_168_000;
const OOD_PS: u128 = 388;
const QUERY_PS: u128 = 396_000;
const SITE_PS: u128 = 2_000_000;
const HASH_PS: u128 = 27_113;
const COMMIT_SAMPLE_PS: u128 = 152;

fn bridge_ps(kind: LevelKind) -> u128 {
    match kind {
        LevelKind::Johnson => 2684,
        LevelKind::Exact => 1702,
        LevelKind::Static0 => 1086,
    }
}

fn l0_fold_ps(kind: LevelKind) -> u128 {
    match kind {
        LevelKind::Johnson => 2463,
        LevelKind::Exact | LevelKind::Static0 => 883,
    }
}

fn later_fold_ps(kind: LevelKind) -> u128 {
    match kind {
        LevelKind::Johnson => 298,
        LevelKind::Exact | LevelKind::Static0 => 0,
    }
}

/// Input elements of fold rounds `first..stop` of an `m`-variable message.
fn fold_elements(m: u32, first: u32, stop: u32) -> u128 {
    (first..stop).map(|j| 1_u128 << (m - j)).sum()
}

/// Level 0 opened from a committed root: the bridge pass and the `k` fold rounds.
fn bridged_level_ps(kind: LevelKind, k: u32, c: u32) -> u128 {
    let m = c + k;
    let mut ps = bridge_ps(kind) << m;
    if kind != LevelKind::Johnson {
        ps += FIRST_FOLD_PS << m;
    }
    ps + l0_fold_ps(kind) * fold_elements(m, 1, k)
}

/// A level whose codeword the opening encodes: later levels and the join root.
fn encoded_level_ps(kind: LevelKind, k: u32, c: u32, d: u32) -> u128 {
    let m = c + k;
    let mut ps = LEVEL_PS
        + ENCODE_PS * (u128::from(d) << (k + d))
        + (LEAF_PS << d)
        + ROUND_PS * u128::from(k);
    ps += later_fold_ps(kind) * fold_elements(m, 0, k);
    if kind == LevelKind::Johnson {
        ps += OOD_PS * (2_u128 << m);
    }
    ps
}

/// Work of one level opening `q` positions, queries included; `bridged` when it is a
/// level 0 opened from a committed root.
pub fn level_ps(v: &Level, q: u64, bridged: bool) -> u128 {
    let work = if bridged {
        bridged_level_ps(v.kind, v.k, v.c)
    } else {
        encoded_level_ps(v.kind, v.k, v.c, v.d)
    };
    work + QUERY_PS * u128::from(q)
}

/// One grinding site of `bits` bits on the bench's four threads.
pub fn grind_ps(bits: u32) -> u128 {
    if bits == 0 {
        0
    } else {
        SITE_PS + (HASH_PS << bits)
    }
}

/// The commit samples of a Johnson level 0 (commit stage, once per root).
pub fn commit_ps(kind: LevelKind, mu: u32, samples: u32) -> u128 {
    if kind == LevelKind::Johnson {
        COMMIT_SAMPLE_PS * (u128::from(samples) << mu)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand values of the Python model: a Johnson level 0 with (k, c) = (2, 18) bridges
    /// 2684 2^20 ps and folds round 1 over 2^19 elements at 2463 ps.
    #[test]
    fn bridged_johnson_level_hand_value() {
        assert_eq!(
            bridged_level_ps(LevelKind::Johnson, 2, 18),
            2684 * (1 << 20) + 2463 * (1 << 19)
        );
        assert_eq!(bridged_level_ps(LevelKind::Exact, 1, 3), (1702 + 472) * 16);
        assert_eq!(grind_ps(0), 0);
        assert_eq!(grind_ps(3), 2_000_000 + 8 * 27_113);
    }
}
