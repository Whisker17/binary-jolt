//! Public binary instruction tiles assign each virtual word to its product endpoint.

use super::claims::{MixedClaim, SourceGather, SourceId};
use super::classes::binary_membership;
use super::failure;
use super::weights::{Omega, OmegaTensor};
use crate::points::eq_index;
use binary_jolt_arith::family::capacity::{RecordEntries, RecordType};
use binary_jolt_arith::FamilyKind;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// Wire order, independent of which instruction classes are live.
pub const SOURCES: [SourceId; 9] = [
    SourceId::Rs1Value,
    SourceId::Rs2Value,
    SourceId::RdPreValue,
    SourceId::RdOut,
    SourceId::Advice,
    SourceId::Imm,
    SourceId::Rs1Hi,
    SourceId::Rs2Hi,
    SourceId::RdPreHi,
];

pub const ZBC_SOURCES: [SourceId; 5] = [
    SourceId::Rs1Value,
    SourceId::Rs2Value,
    SourceId::RdOut,
    SourceId::Advice,
    SourceId::Imm,
];

pub fn sources(family: FamilyKind) -> &'static [SourceId] {
    if family == FamilyKind::GfMultiply {
        &SOURCES
    } else {
        &ZBC_SOURCES
    }
}

/// A, B and the virtual part of P. Each term shifts a word by its polynomial degree.
pub type Roles = [&'static [(SourceId, u32)]; 3];

pub fn roles(class: RecordType) -> Result<Roles, VerifierError> {
    const A: &[(SourceId, u32)] = &[(SourceId::Rs1Value, 0), (SourceId::Rs1Hi, 64)];
    const B: &[(SourceId, u32)] = &[(SourceId::Rs2Value, 0), (SourceId::Rs2Hi, 64)];
    const D: &[(SourceId, u32)] = &[(SourceId::RdPreValue, 0), (SourceId::RdPreHi, 64)];
    const OUT: (SourceId, u32) = (SourceId::RdOut, 0);
    const OLD_HIGH: (SourceId, u32) = (SourceId::RdPreHi, 64);
    const LEFT: &[(SourceId, u32)] = &[(SourceId::Rs1Value, 0)];
    const RIGHT: &[(SourceId, u32)] = &[(SourceId::Rs2Value, 0)];
    Ok(match class {
        RecordType::GfMultiply(0) => [A, B, &[OUT, OLD_HIGH]],
        RecordType::GfMultiply(1) => [A, B, &[OUT, (SourceId::RdPreValue, 0)]],
        RecordType::GfMultiply(2) => [
            D,
            A,
            &[
                OUT,
                OLD_HIGH,
                (SourceId::Rs2Value, 0),
                (SourceId::Rs2Hi, 64),
            ],
        ],
        RecordType::CarrylessMultiply(0) => [LEFT, RIGHT, &[OUT]],
        RecordType::CarrylessMultiply(1) => [LEFT, RIGHT, &[(SourceId::RdOut, 64)]],
        RecordType::CarrylessMultiply(2) => [LEFT, RIGHT, &[(SourceId::RdOut, 63)]],
        RecordType::GfMultiply(_)
        | RecordType::CarrylessMultiply(_)
        | RecordType::M(_)
        | RecordType::Keccak(_)
        | RecordType::Bigint(_)
        | RecordType::StraddleLoad(_)
        | RecordType::StraddleStore(_) => return Err(failure("unknown binary product class")),
    })
}

/// Fix the virtual parts of the three product claims, then the two membership
/// claims. The separate committed summand of P goes directly to reduction.
pub fn register(
    family: FamilyKind,
    records: &RecordEntries,
    rho: &[F128],
    values: [F128; 3],
    tau: &[F128],
    transcript: &mut impl FieldTranscript<F128>,
) -> Result<Vec<SourceGather>, VerifierError> {
    register_with(family, records, rho, values, tau, || {
        super::draw(transcript)
    })
}

pub(super) fn register_with(
    family: FamilyKind,
    records: &RecordEntries,
    rho: &[F128],
    values: [F128; 3],
    tau: &[F128],
    coefficient: impl FnMut() -> Result<F128, VerifierError>,
) -> Result<Vec<SourceGather>, VerifierError> {
    if rho.len() != tau.len() {
        return Err(failure("binary membership and product domains differ"));
    }
    let membership = binary_membership(records, family, tau)?;
    let table = records
        .class_tiles(family)
        .map_err(|e| failure(e.to_string()))?;
    let mut claims = values.map(|trace_value| MixedClaim {
        trace: Vec::new(),
        trace_value,
        committed: Vec::new(),
    });
    // A class can disappear at rebind. Empty weights preserve source order
    // and give each claim a target share even when the whole table is empty.
    let [a, b, p] = &mut claims;
    a.trace.extend(
        sources(family)
            .iter()
            .map(|&source| (source, Omega::default())),
    );
    b.trace.push((SourceId::Rs2Value, Omega::default()));
    p.trace.push((SourceId::RdOut, Omega::default()));
    for tile in table.tiles() {
        let (low, high) = rho
            .split_at_checked(tile.log_size as usize)
            .ok_or_else(|| failure("binary tile exceeds product domain"))?;
        let weight = eq_index(high, (tile.global_start >> tile.log_size) as usize)
            .map_err(|e| failure(e.to_string()))?;
        let word = OmegaTensor::packed_word_window(tile.global_start as usize, low.to_vec())?
            .scaled(weight);
        for (claim, terms) in claims.iter_mut().zip(roles(tile.class_id)?) {
            for &(source, shift) in terms {
                let tensor = word.clone().scaled(F128::from_raw(1 << shift));
                claim.trace.push((source, Omega::tensors(vec![tensor])?));
            }
        }
    }
    let claims = claims
        .into_iter()
        .chain(membership.map(|claim| MixedClaim {
            trace: vec![(claim.source, claim.omega)],
            trace_value: claim.value,
            committed: Vec::new(),
        }))
        .collect();
    let (gathers, _) = MixedClaim::register_with(claims, rho.len(), coefficient)?;
    Ok(gathers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::recorded_fixture;
    use binary_jolt_arith::family::capacity::RecordEntry;
    use jolt_transcript::ScriptedTranscript;

    // keep: (c) product coefficients distinguish the accumulator cancellation and the Horner operand swap
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "literal one-row Xgf128 instruction tables"
    )]
    fn product_roles_at_a_single_record() {
        let z = F128::default();
        let x = F128::from_raw(1 << 64);
        let [a, b, p, call, code] = [2, 3, 5, 7, 11].map(F128::from_raw);
        for (class, expected) in [
            (0, [a, b, z, p, call, code, x * a, x * b, x * p]),
            (1, [a, b, p, p, call, code, x * a, x * b, z]),
            (2, [b, p, a, p, call, code, x * b, x * p, x * (a + p)]),
        ] {
            let entry = RecordEntry::new(RecordType::GfMultiply(class), 1, Some(1)).unwrap();
            let records = RecordEntries::new([entry]).unwrap();
            let mut transcript = ScriptedTranscript::with_script(
                recorded_fixture(b"gf roles"),
                vec![a, b, p, call, code],
            );
            let gathers = register(
                FamilyKind::GfMultiply,
                &records,
                &[],
                [z; 3],
                &[],
                &mut transcript,
            )
            .unwrap();
            assert!(gathers.iter().map(|gather| gather.source).eq(SOURCES));
            for (gather, weight) in gathers.iter().zip(expected) {
                assert_eq!(gather.omega.evaluate(&[], &[z; 6]).unwrap(), weight);
            }
        }
    }
}
