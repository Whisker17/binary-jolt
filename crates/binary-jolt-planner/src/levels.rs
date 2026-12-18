//! One WHIR level: its fold rounds, position count, bytes and grinding, and the candidate
//! levels the search chooses from.

use binary_jolt_verifier::grinding::policy::DEFAULT_MAX_BITS;
use binary_jolt_verifier::whir::params::LevelKind;
use std::sync::{Arc, OnceLock};

use crate::bounds::{affine_mca, affine_mca_at, isqrt, johnson};
use crate::cost::{nonce_bytes, query_bytes, query_count, Seconds, MAX_BITS};
use crate::exact::{bits_for, Bytes, Dyadic};

/// The kinds a level may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kinds {
    JohnsonExact,
    /// A fixed kind for the snapshot commitment regime.
    Only(LevelKind),
    Static0,
}

impl Kinds {
    fn kinds(&self) -> &[LevelKind] {
        match self {
            Kinds::JohnsonExact => &[LevelKind::Johnson, LevelKind::Exact],
            Kinds::Only(kind) => std::slice::from_ref(kind),
            Kinds::Static0 => &[LevelKind::Static0],
        }
    }
}

/// A witness `(m, D, B)` of Theorem 4.10: interpolation parameters and the free
/// intermediate threshold.
pub type Witness = (u64, u64, u64);

/// The recorded decisions of one level.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Level {
    pub kind: LevelKind,
    pub k: u32,
    pub c: u32,
    pub d: u32,
    /// Starting agreement of a Johnson level.
    pub a0: Option<u64>,
    pub gq: u32,
    pub q: u64,
    pub all: bool,
    pub gf: Vec<u32>,
    /// Theorem 4.10 witness of each Johnson fold round.
    pub mca: Vec<Witness>,
}

impl Level {
    pub fn n(&self) -> u64 {
        1 << self.d
    }

    pub fn big_k(&self) -> u64 {
        1 << self.c
    }

    /// Checks that the level's sizes are defined (`0 < c < d <= 32`, `k <= 8`, one fold
    /// bit per lane), that every grinding site is priced (`gq` and each fold bit at most
    /// `MAX_BITS`), that `Q` is the domain size `n` when the level opens every position
    /// and in `1..n` otherwise (the ledgers' only query bound), that `A0 < n`, and that it
    /// records exactly the state its kind carries: a Johnson level samples positions and
    /// has `A0` and one witness per round, and an exact level opens every position. Every
    /// other level computation assumes this.
    pub fn well_formed(&self) -> Result<(), String> {
        let k = self.k as usize;
        if !(self.k <= 8 && 0 < self.c && self.c < self.d && self.d <= 32 && self.gf.len() == k) {
            return Err(format!("level shape {self:?}"));
        }
        if self.gq > MAX_BITS || self.gf.iter().any(|&g| g > MAX_BITS) {
            return Err(format!("grinding bits above {MAX_BITS} at {self:?}"));
        }
        let n = self.n();
        if !(if self.all {
            self.q == n
        } else {
            0 < self.q && self.q < n
        }) {
            return Err(format!("query count of {self:?}"));
        }
        if self.a0.is_some_and(|a0| a0 >= n) {
            return Err(format!("A0 out of range at {self:?}"));
        }
        let (a0, mca) = (self.a0.is_some(), self.mca.len());
        let state = match self.kind {
            LevelKind::Johnson => a0 && !self.all && mca == k,
            LevelKind::Exact => !a0 && self.all && mca == 0,
            LevelKind::Static0 => !a0 && mca == 0,
        };
        if state {
            Ok(())
        } else {
            Err(format!("{} level state {self:?}", self.kind.name()))
        }
    }

    /// The largest agreement of a word the positions phase must reject.
    pub fn far_agreement(&self) -> Option<u64> {
        far_agreement(self.kind, self.k, self.c, self.a0)
    }

    /// `ell_i`: the tuples of degree at most `K + k - 1` with agreement at least `A0` with
    /// the level's word; their projected messages are the level's candidates.
    #[expect(
        clippy::expect_used,
        reason = "a Johnson level records A0 with A0^2 > n (K + k - 1)"
    )]
    pub fn entry_list(&self) -> u64 {
        match self.kind {
            LevelKind::Johnson => johnson(
                self.n(),
                final_degree(self.k, self.c),
                self.a0.expect("Johnson A0"),
            )
            .expect("A0^2 > n (K + k - 1)"),
            _ => 1,
        }
    }
}

/// A level with its bytes and grinding, without its entry phases.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Body {
    pub level: Level,
    pub seconds: Seconds,
    pub qbytes: u64,
    pub bytes: Bytes,
}

/// One fold round: its exact error, grinding bits and interpolation witness.
#[derive(Clone, Debug)]
pub struct FoldRow {
    pub error: Dyadic,
    pub bits: u32,
    pub witness: Option<Witness>,
}

/// The degree bound of a Johnson level's folds and lists: `K + k - 1`.
pub fn final_degree(k: u32, c: u32) -> u64 {
    (1_u64 << c) + u64::from(k) - 1
}

/// The fold rounds of a level. Round `j` draws `(a_j, b_j)`. Every round
/// of a Johnson level is analysed at the level's final degree `K + k - 1`, and round `j`'s
/// candidates have agreement `A0 + j + 1`. With `witnesses = None` a Johnson round
/// searches for its witness; otherwise round `j` uses `witnesses[j]`.
pub fn fold_rows(
    k: u32,
    c: u32,
    d: u32,
    a0: Option<u64>,
    kind: LevelKind,
    witnesses: Option<&[Witness]>,
) -> Option<Vec<FoldRow>> {
    let n = 1_u64 << d;
    let mut rows = Vec::with_capacity(k as usize);
    for j in 0..u64::from(k) {
        let (error, witness) = match kind {
            LevelKind::Johnson => {
                let (degree, agree) = (final_degree(k, c), a0? + j + 1);
                let mca = match witnesses {
                    None => affine_mca(n, degree, agree),
                    Some(w) => {
                        let (m, big_d, b) = *w.get(j as usize)?;
                        affine_mca_at(n, degree, agree, m, big_d, b)
                    }
                }?;
                let parent = johnson(n, degree, agree - 1)?;
                // Johnson fold round: MCA with B free + the reparameterization line c = 1 + a = 0
                // (1/q) + a degree-2 claim residual per parent-list element.
                let error = &mca.error + &Dyadic::units(1 + 2 * parent);
                (error, Some((mca.m, mca.big_d, mca.b)))
            }
            // Exact and static fold rounds: the scalar fold (b = 0); max(2 residual, 1 bad a) = 2.
            LevelKind::Exact | LevelKind::Static0 => (Dyadic::units(2u32), None),
        };
        let bits = bits_for(&error);
        if bits > MAX_BITS {
            return None;
        }
        rows.push(FoldRow {
            error,
            bits,
            witness,
        });
    }
    Some(rows)
}

fn far_agreement(kind: LevelKind, k: u32, c: u32, a0: Option<u64>) -> Option<u64> {
    match kind {
        LevelKind::Johnson => Some(a0? + u64::from(k) - 1),
        // The scalar fold keeps degree below K.
        LevelKind::Static0 => Some((1 << c) - 1),
        LevelKind::Exact => None,
    }
}

/// A level's bytes and grinding, or `None` when a hypothesis or a site bound fails.
/// `rows` are the level's fold rounds from [`fold_rows`].
fn body_from_rows(
    k: u32,
    c: u32,
    d: u32,
    a0: Option<u64>,
    kind: LevelKind,
    gq: u32,
    rows: &[FoldRow],
) -> Option<Body> {
    let n = 1_u64 << d;
    let (q, all, gq) = if kind == LevelKind::Exact {
        if n >= 1 << 32 {
            return None;
        }
        (n, true, 0)
    } else {
        let q = query_count(d, far_agreement(kind, k, c, a0)?, gq);
        if q >= n && kind == LevelKind::Static0 {
            // Small static domains: open every position.
            (n, true, 0)
        } else if q >= n {
            return None;
        } else {
            (q, false, gq)
        }
    };
    let qbytes = query_bytes(d, k, q, all);
    let seconds = rows
        .iter()
        .map(|r| Seconds::grinding(r.bits))
        .sum::<Seconds>()
        + Seconds::grinding(gq);
    let nonces = rows.iter().map(|r| nonce_bytes(r.bits)).sum::<Bytes>() + nonce_bytes(gq);
    // An affine fold round sends two extra elements (e_0, e_1) and one overflow coefficient.
    let extra = if kind == LevelKind::Johnson {
        48 * u64::from(k)
    } else {
        0
    };
    Some(Body {
        level: Level {
            kind,
            k,
            c,
            d,
            a0,
            gq,
            q,
            all,
            gf: rows.iter().map(|r| r.bits).collect(),
            mca: rows.iter().filter_map(|r| r.witness).collect(),
        },
        seconds,
        qbytes,
        bytes: Bytes::whole(qbytes + extra) + nonces,
    })
}

/// A Johnson fold round and the overflow need the folded degree `K + k - 1` below `n - 1`,
/// and the overflow shortcut `X_{K+t} = W_c X_t` needs every overflow offset `t < k` below
/// `K`.
fn johnson_shape(k: u32, c: u32, d: u32) -> bool {
    let (n, big_k) = (1_u64 << d, 1_u64 << c);
    big_k + u64::from(k) < n && u64::from(k) <= big_k
}

/// The level of recorded decisions, rebuilt with its recorded interpolation witnesses.
pub fn level_body(
    k: u32,
    c: u32,
    d: u32,
    a0: Option<u64>,
    kind: LevelKind,
    gq: u32,
    witnesses: Option<&[Witness]>,
) -> Option<Body> {
    if kind == LevelKind::Johnson && !johnson_shape(k, c, d) {
        return None;
    }
    let rows = fold_rows(k, c, d, a0, kind, witnesses)?;
    body_from_rows(k, c, d, a0, kind, gq, &rows)
}

/// The agreement grid `eta`: `i/3200 (i < 8)`, `i/400 (i <= 40)`, `i/100 (11 <= i <= 20)`,
/// ascending.
fn etas() -> &'static [(u64, u64)] {
    static ETAS: OnceLock<Vec<(u64, u64)>> = OnceLock::new();
    ETAS.get_or_init(|| {
        let mut out: Vec<(u64, u64)> = (1..8)
            .map(|i| (i, 3200))
            .chain((1..=40).map(|i| (i, 400)))
            .chain((11..=20).map(|i| (i, 100)))
            .collect();
        out.sort_by(|a, b| (a.0 * b.1).cmp(&(b.0 * a.1)));
        out.dedup_by(|a, b| a.0 * b.1 == b.0 * a.1);
        out
    })
}

/// Every candidate level of geometry `(k, c, d)` with kinds `kinds`, in the ledger's order.
pub fn level_options(k: u32, c: u32, d: u32, kinds: Kinds) -> Vec<Arc<Body>> {
    let n = 1_u64 << d;
    let mut out = Vec::new();
    for &kind in kinds.kinds() {
        match kind {
            LevelKind::Exact => out.extend(level_body(k, c, d, None, kind, 0, None)),
            LevelKind::Static0 => {
                for gq in 0..=DEFAULT_MAX_BITS {
                    out.extend(level_body(k, c, d, None, kind, gq, None));
                }
            }
            LevelKind::Johnson => {
                if !johnson_shape(k, c, d) {
                    continue;
                }
                let base = isqrt(u128::from(n) * u128::from((1_u64 << c) + u64::from(k))) as u64;
                let mut seen = Vec::new();
                for &(num, den) in etas() {
                    let a0 = base
                        + 1.max((u128::from(num) * u128::from(n)).div_ceil(u128::from(den)) as u64);
                    if seen.contains(&a0) || a0 + u64::from(k) >= n {
                        continue;
                    }
                    seen.push(a0);
                    let Some(rows) = fold_rows(k, c, d, Some(a0), kind, None) else {
                        continue;
                    };
                    for gq in 0..=DEFAULT_MAX_BITS {
                        out.extend(body_from_rows(k, c, d, Some(a0), kind, gq, &rows));
                    }
                }
            }
        }
    }
    out.into_iter().map(Arc::new).collect()
}
