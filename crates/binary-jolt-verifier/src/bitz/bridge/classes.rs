#[cfg(feature = "prover")]
use super::claims::SourceGather;
use super::claims::{SourceId, VirtualBitClaim};
use super::failure;
#[cfg(feature = "prover")]
use super::gather::SourceIndex;
use super::weights::{prefix_mass, weighted_tile_mass, Omega, OmegaTensor};
use crate::error::BinaryJoltVerifierError;
use crate::grinding::{PhaseSite, VectorChallenges};
use crate::points::eq_index;
use binary_jolt_arith::family::capacity::{ranges, RecordEntries, RecordType};
use binary_jolt_arith::family::dyadic_tiles::DyadicTile;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::{FamilyKind, Mode};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

pub(crate) const MEMBERSHIP_SOURCES: [SourceId; 2] = [SourceId::Advice, SourceId::Imm];

pub(crate) fn draw_membership<T: FieldTranscript<F128>>(
    placement: &RecordPlacement,
    log_records: u32,
    (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
) -> Result<[VirtualBitClaim; 2], BinaryJoltVerifierError> {
    let tau = vectors.phase(transcript, PhaseSite::Membership, |draws| {
        draws.point_scalars(log_records as usize)
    })?;
    Ok(membership_at(placement, &tau)?)
}

fn membership_at(
    placement: &RecordPlacement,
    tau: &[F128],
) -> Result<[VirtualBitClaim; 2], VerifierError> {
    if placement.log_records().map(|m| m as usize) != Some(tau.len()) {
        return Err(failure("membership point disagrees with reserved ranks"));
    }
    membership(placement.tiles(), placement.live(), tau, |op| {
        Ok(Mode::Mul(op))
    })
}

/// Public call and instruction-code claims over one binary family.
pub fn binary_membership(
    records: &RecordEntries,
    family: FamilyKind,
    tau: &[F128],
) -> Result<[VirtualBitClaim; 2], VerifierError> {
    if !matches!(
        family,
        FamilyKind::GfMultiply | FamilyKind::CarrylessMultiply
    ) || records
        .family_capacity(family)
        .checked_sub(1)
        .map(|n| n.bit_width() as usize)
        != Some(tau.len())
    {
        return Err(failure(
            "binary membership point disagrees with the family reservation",
        ));
    }
    let table = records
        .class_tiles(family)
        .map_err(|e| failure(e.to_string()))?;
    membership(table.tiles(), table.live(), tau, |ty| match ty {
        RecordType::GfMultiply(i) => Ok(Mode::Gf(i)),
        RecordType::CarrylessMultiply(i) => Ok(Mode::Cl(i)),
        RecordType::M(_)
        | RecordType::Bigint(_)
        | RecordType::Keccak(_)
        | RecordType::StraddleLoad(_)
        | RecordType::StraddleStore(_) => Err(failure("non-binary membership class")),
    })
}

/// Extension of the pointwise product of a class selector and an equality weight.
pub fn class_mass(
    tiles: &[DyadicTile<RecordType>],
    class: RecordType,
    tau: &[F128],
    rho: &[F128],
) -> Result<F128, VerifierError> {
    tiles
        .iter()
        .filter(|tile| tile.class_id == class)
        .try_fold(F128::default(), |sum, tile| {
            Ok(sum
                + weighted_tile_mass(tau, rho, tile.global_start as usize, tile.log_size as usize)?)
        })
}

fn membership<Id: Copy>(
    tiles: &[DyadicTile<Id>],
    live: u64,
    tau: &[F128],
    mode: impl Fn(Id) -> Result<Mode, VerifierError>,
) -> Result<[VirtualBitClaim; 2], VerifierError> {
    let eq =
        |point: &[F128], index| eq_index(point, index).map_err(|error| failure(error.to_string()));
    let mut code = F128::default();
    for tile in tiles {
        let (_, high) = tau
            .split_at_checked(tile.log_size as usize)
            .ok_or_else(|| failure("membership point is shorter than a live tile"))?;
        let word_code = F128::from_raw(u128::from(mode(tile.class_id)?.code()));
        code += word_code * eq(high, (tile.global_start >> tile.log_size) as usize)?;
    }
    let mut windows = Vec::with_capacity(live.count_ones() as usize);
    for (start, log) in ranges(live) {
        let (start, log) = (start as usize, log as usize);
        let (low, high) = tau
            .split_at_checked(log)
            .ok_or_else(|| failure("membership prefix exceeds reserved ranks"))?;
        windows.push((eq(high, start >> log)?, start, low));
    }
    let [advice, imm] = membership_weights(&windows)?;
    let [advice_source, imm_source] = MEMBERSHIP_SOURCES;
    Ok([
        VirtualBitClaim {
            source: advice_source,
            omega: advice,
            value: prefix_mass(tau, live as usize)?,
        },
        VirtualBitClaim {
            source: imm_source,
            omega: imm,
            value: code,
        },
    ])
}

/// The `Advice` and `Imm` membership weights on the same record windows
/// `(coefficient, start, point)`: the bit-zero selector for advice,
/// `X^b` for the immediate.
pub(crate) fn membership_weights(
    windows: &[(F128, usize, &[F128])],
) -> Result<[Omega; 2], VerifierError> {
    let weight = |lift: fn(usize, Vec<F128>) -> Result<OmegaTensor, VerifierError>| {
        let tensors = windows
            .iter()
            .map(
                |&(coefficient, start, point)| Ok(lift(start, point.to_vec())?.scaled(coefficient)),
            )
            .collect::<Result<_, VerifierError>>()?;
        Omega::tensors(tensors)
    };
    Ok([
        weight(OmegaTensor::scalar_window)?,
        weight(OmegaTensor::packed_word_window)?,
    ])
}

/// The two membership claims share the low rank point of each live window.
/// The high rank selector and the two claim coefficients are already folded in.
#[cfg(feature = "prover")]
pub struct MembershipWindow<'a> {
    pub start: usize,
    pub point: &'a [F128],
    pub coefficients: [F128; 2],
}

#[cfg(feature = "prover")]
pub struct Membership<'a> {
    pub gathers: [usize; 2],
    pub windows: Vec<MembershipWindow<'a>>,
}

#[cfg(feature = "prover")]
impl<'a> Membership<'a> {
    pub fn folded(
        gathers: &'a [SourceGather],
        wire: &SourceIndex,
        live: usize,
        bits: &[F128],
    ) -> Result<Option<Self>, VerifierError> {
        let [Some(a), Some(b)] = MEMBERSHIP_SOURCES.map(|source| wire.lookup(source)) else {
            return Ok(None);
        };
        let [advice, imm] = [a, b].map(|i| gathers.get(i));
        let (Some(advice), Some(imm)) = (advice, imm) else {
            return Err(failure("membership source outside the wire"));
        };
        if [advice.source, imm.source] != MEMBERSHIP_SOURCES {
            return Err(failure("membership source order mismatch"));
        }
        let advice = advice.omega.table_tensors();
        let imm = imm.omega.table_tensors();
        if advice.len() != live.count_ones() as usize || imm.len() != advice.len() {
            // An additional claim on either source needs the general projection.
            return Ok(None);
        }
        let mut windows = Vec::with_capacity(advice.len());
        for ((a, b), (start, log)) in advice.iter().zip(imm).zip(ranges(live as u64)) {
            if a.start() != start as usize
                || a.start() != b.start()
                || a.low_log() != 0
                || b.low_log() != 0
                || a.point().len() != log as usize
                || a.point() != b.point()
            {
                return Ok(None);
            }
            windows.push(MembershipWindow {
                start: a.start(),
                point: a.point(),
                coefficients: [a.membership_factor(bits)?, b.membership_factor(bits)?],
            });
        }
        Ok(Some(Self {
            gathers: [a, b],
            windows,
        }))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "the test admits two placements")]
mod tests {
    use super::*;
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::{Addon, Configuration, Layout};

    // keep: (c) the public selector and instruction code use the same global tile ranks
    #[test]
    fn sparse_binary_tiles() {
        use binary_jolt_arith::family::capacity::RecordEntry;
        let first = RecordType::GfMultiply(0);
        let last = RecordType::GfMultiply(2);
        let records = RecordEntries::new([
            RecordEntry::new(first, 2, Some(1)).unwrap(),
            RecordEntry::new(last, 4, Some(2)).unwrap(),
        ])
        .unwrap();
        let family = FamilyKind::GfMultiply;
        let table = records.class_tiles(family).unwrap();
        assert_eq!(table.live(), 3);
        let tau = [F128::default(); 3];
        let [call, code] = binary_membership(&records, family, &tau).unwrap();
        assert_eq!(call.value, F128::from_raw(1));
        assert_eq!(code.value, F128::from_raw(u128::from(Mode::Gf(2).code())));
        for (ty, expected) in [(first, 0), (RecordType::GfMultiply(1), 0), (last, 1)] {
            assert_eq!(
                class_mass(table.tiles(), ty, &tau, &tau).unwrap(),
                F128::from_raw(expected)
            );
        }
    }

    // keep: (c) the public packing embeds each word bit at a distinct polynomial degree
    #[test]
    fn packed_word_weights_are_linearly_independent() {
        let tensor = OmegaTensor::packed_word_window(0, Vec::new()).unwrap();
        let weights = tensor.table();
        assert_eq!(weights.len(), u64::BITS as usize);
        for (bit, weight) in weights.iter().enumerate() {
            assert_eq!(weight.to_raw(), 1 << bit);
        }
    }

    // keep: (e) a live record's opcode binds its native immediate independently of advice membership.
    #[test]
    fn a_class_relabel_changes_the_membership_claims() {
        let layout =
            Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
        let claims = |opcode| {
            let counts = MOpcode::ALL.map(|class| if class == opcode { 3 } else { 0 });
            let placement = RecordPlacement::new(&layout, 8, &counts, &[]).unwrap();
            membership_at(&placement, &[F128::from_raw(17), F128::from_raw(9)]).unwrap()
        };
        let [div_advice, div_imm] = claims(MOpcode::DIV);
        let [divu_advice, divu_imm] = claims(MOpcode::DIVU);
        assert_eq!(div_advice, divu_advice);
        assert_eq!(div_imm.omega, divu_imm.omega);
        assert_ne!(div_imm.value, divu_imm.value);
    }
}
