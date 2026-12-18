//! Squeeze phases and their challenge groups (`docs/book/src/07-soundness.md`).
//! A phase is a run of squeezes that no absorb interrupts. Each
//! group of challenges it draws has a kind and the relations its values
//! enter, and the loss rule prices the phase from them.

use super::GrindBits;
use crate::error::ProofDecodeError;
use jolt_transcript::{grind_bits_for_loss, ChallengeSetSize, SECURITY_BITS};

/// A grinding site, one per squeeze phase that grinds. It never appears on
/// the wire, since the nonce block is positional.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseSite {
    /// `tau` of batch `spartan.outer`, of `6 + log T` coordinates.
    F2,
    /// `τ_out` of `RamOutputCheck`, absent when the role has an output snapshot.
    Output,
    BigintRegistration,
    KeccakLow,
    KeccakTop,
    Membership,
    BinaryGather,
    StraddleValue(usize),
    StraddleGather(usize),
    /// The link phase opening batch `router.cycles`.
    Link,
    BigintRecord,
    PointerCertificate,
    /// The register-read coefficients of `memory.read`, three more with Xgf128.
    RegisterRead,
    /// The `memory.read` phase after the `RamProtect` tag.
    RamProtect,
    BinaryRecords,
    KeccakRecords,
    /// The `reduce.ports` parameter phase.
    Ports,
}

/// How a group's values enter its relations, which fixes the group's loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKind {
    /// A point at which a multilinear identity is tested; loss `len`.
    Point { len: usize },
    /// A point used by two error events, with total loss twice its length.
    DoublePoint { len: usize },
    /// Coefficients that enter the relation linearly and jointly; loss 1.
    Linear { len: usize },
    /// One γ whose powers weight `degree + 1` claims; loss `degree`.
    Powers { degree: usize },
    /// A commitment column point; loss 1.
    ColumnPoint { len: usize },
}

impl GroupKind {
    /// The field elements the group draws.
    pub const fn len(self) -> usize {
        match self {
            Self::Point { len }
            | Self::DoublePoint { len }
            | Self::Linear { len }
            | Self::ColumnPoint { len } => len,
            Self::Powers { .. } => 1,
        }
    }

    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// The Schwartz–Zippel loss of the group alone.
    pub const fn loss(self) -> u64 {
        match self {
            Self::Point { len } => len as u64,
            Self::DoublePoint { len } => (len as u64).saturating_mul(2),
            Self::Powers { degree } => degree as u64,
            Self::Linear { .. } | Self::ColumnPoint { .. } => 1,
        }
    }
}

/// A set of relation tags local to one phase. Tags from 63 up share the top
/// bit, which can only raise the phase loss.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RelationSet(u64);

impl RelationSet {
    pub const fn of(tag: usize) -> Self {
        let bit = if tag < 63 { tag } else { 63 };
        Self(1 << bit)
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn meets(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

/// A run of challenges drawn together, with the relations they enter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChallengeGroup {
    pub kind: GroupKind,
    pub relations: RelationSet,
}

/// The challenge groups of one phase, in the order the phase squeezes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseGroups {
    pub site: PhaseSite,
    pub groups: Vec<ChallengeGroup>,
}

impl PhaseGroups {
    pub const fn new(site: PhaseSite) -> Self {
        Self {
            site,
            groups: Vec::new(),
        }
    }

    pub fn binary_gather(rounds: usize, slot_mix: bool) -> Self {
        let mut phase = Self::new(PhaseSite::BinaryGather);
        phase.push(GroupKind::Point { len: rounds }, 0);
        phase.gather(5, slot_mix);
        phase
    }

    pub fn straddle_gather(slot: usize, last: bool) -> Self {
        let mut phase = Self::new(PhaseSite::StraddleGather(slot));
        phase.gather(3, last);
        phase
    }

    /// The final gather shares a squeeze with the native lane pair. The two
    /// slot multipliers scale those linear combinations in the same relation.
    fn gather(&mut self, claims: usize, slot_mix: bool) {
        self.push(
            GroupKind::Linear {
                len: claims + 2 * usize::from(slot_mix),
            },
            0,
        );
        if slot_mix {
            self.push(GroupKind::Linear { len: 2 }, 0);
        }
    }

    /// Appends a group entering `relation`. An empty group squeezes nothing
    /// and is left out.
    pub fn push(&mut self, kind: GroupKind, relation: usize) {
        if !kind.is_empty() {
            self.groups.push(ChallengeGroup {
                kind,
                relations: RelationSet::of(relation),
            });
        }
    }

    /// The field elements the phase draws.
    pub fn elements(&self) -> usize {
        elements(&self.groups)
    }

    /// The least relation tag that no group enters yet.
    pub fn next_relation(&self) -> usize {
        let used = (self.groups.iter()).fold(RelationSet::default(), |set, group| {
            set.union(group.relations)
        });
        used.0.trailing_ones() as usize
    }
}

/// Appends `other` to `groups` with every relation tag moved past the tags
/// `groups` uses, so no group of `other` shares a relation with `groups`.
pub fn append_disjoint(groups: &mut Vec<ChallengeGroup>, other: Vec<ChallengeGroup>) {
    let used = (groups.iter()).fold(RelationSet::default(), |set, group| {
        set.union(group.relations)
    });
    let offset = used.0.bit_width() as usize;
    groups.extend(other.into_iter().map(|group| {
        ChallengeGroup {
            kind: group.kind,
            relations: (0..u64::BITS as usize)
                .filter(|&tag| group.relations.meets(RelationSet::of(tag)))
                .fold(RelationSet::default(), |set, tag| {
                    set.union(RelationSet::of(tag + offset))
                }),
        }
    }));
}

/// The field elements `groups` draw.
pub fn elements(groups: &[ChallengeGroup]) -> usize {
    groups.iter().map(|group| group.kind.len()).sum()
}

/// The loss of a phase drawing `groups` is the largest sum of group
/// losses for any relation. A phase without groups has loss 1.
pub fn loss(groups: &[ChallengeGroup]) -> u64 {
    let mut tags = groups
        .iter()
        .fold(0, |tags, group| tags | group.relations.0);
    let mut max_loss = None;
    while tags != 0 {
        let relation = RelationSet(1 << tags.trailing_zeros());
        let relation_loss = groups
            .iter()
            .filter(|group| group.relations.meets(relation))
            .map(|group| group.kind.loss())
            .fold(0, u64::saturating_add);
        max_loss = max_loss.max(Some(relation_loss));
        tags &= tags - 1;
    }
    max_loss.unwrap_or(1)
}

/// The bits of a phase of loss `loss` over the given challenge set.
pub fn price(
    loss: u64,
    challenges: ChallengeSetSize,
) -> Result<Option<GrindBits>, ProofDecodeError> {
    let unattainable = ProofDecodeError::GrindingDifficulty {
        bits: loss.saturating_sub(1).bit_width(),
    };
    let bits =
        grind_bits_for_loss(loss.max(1), challenges, SECURITY_BITS).map_err(|_| unattainable)?;
    if bits == 0 {
        return Ok(None);
    }
    GrindBits::new(bits)
        .map(Some)
        .ok_or(ProofDecodeError::GrindingDifficulty { bits })
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed loss fixtures")]
mod tests {
    use super::*;

    // keep: (c) a shared group contributes to each of its relations
    #[test]
    fn loss_is_the_largest_relation_sum() {
        let group = |kind, tags: &[usize]| ChallengeGroup {
            kind,
            relations: tags.iter().fold(RelationSet::default(), |set, &tag| {
                set.union(RelationSet::of(tag))
            }),
        };
        let point = |len| GroupKind::Point { len };
        let linear = GroupKind::Linear { len: 3 };
        assert_eq!(loss(&[]), 1);
        // τ_out and the register coefficients enter separate relations: loss k.
        assert_eq!(loss(&[group(point(20), &[0]), group(linear, &[1])]), 20);
        let bridged = [
            group(point(5), &[0]),
            group(point(7), &[1]),
            group(linear, &[0, 1]),
        ];
        assert_eq!(loss(&bridged), 8);
        assert_eq!(loss(&[group(point(4), &[63]), group(point(6), &[90])]), 10);
        assert_eq!(
            price(loss(&bridged), ChallengeSetSize::power_of_two(128))
                .unwrap()
                .unwrap()
                .get(),
            3
        );
        let mut merged = vec![group(point(20), &[0]), group(linear, &[2])];
        append_disjoint(
            &mut merged,
            vec![group(point(9), &[0]), group(linear, &[0])],
        );
        assert_eq!(merged.last().unwrap().relations, RelationSet::of(3));
        assert_eq!(loss(&merged), 20);
        let mut bridged = bridged.to_vec();
        append_disjoint(&mut bridged, vec![group(point(14), &[0, 1])]);
        assert_eq!(loss(&bridged), 14);
    }
}
