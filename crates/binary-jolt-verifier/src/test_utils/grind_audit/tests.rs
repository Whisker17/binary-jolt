use super::*;
use crate::bitz::{piop::RecordCounts, sparse::SparseGeometry};
use crate::proof::geometry_for_role;
use crate::stages::{
    hosted::{boolean_rounds, HostSchedule},
    link::binary::descriptor::PointerLayout,
    spartan::lane::SpartanLaneBatchSumchecks,
};
use crate::transcript::recorded_fixture;
use crate::whir::challenge::draw_element;
use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_arith::FamilyKind;

// keep: (c) a nonce protects every logical site until the next absorb
#[test]
fn merged_draws_share_one_grind() -> Result<(), Box<dyn Error>> {
    let mut tape = recorded_fixture(b"merged-draws");
    let _: F128 = tape.challenge()?;
    let _ = draw_element(&mut tape)?;
    let _: F128 = tape.challenge()?;
    let sites = native::logical_sites(SqueezePhase {
        bits: 3,
        draws: tape.draws().iter().collect(),
        ..SqueezePhase::default()
    });
    let counts: Vec<_> = sites
        .iter()
        .map(|site| {
            let count = site.inventory(F128::NUM_BYTES);
            (count.protection_bits, count.grind_check_bytes)
        })
        .collect();
    if counts != [(3, WORD_BYTES), (3, 0), (3, 0)] {
        return Err(format!("unexpected merged grind inventory {counts:?}").into());
    }
    Ok(())
}

// keep: (c) the sparse projection merges comparison and wider decoder record suffixes
#[test]
fn joint_sparse_domain_keeps_both_record_heights() -> Result<(), Box<dyn Error>> {
    let axes = MOpcode::ALL.map(|opcode| {
        if opcode == MOpcode::DIV {
            vec![Some(1)]
        } else if opcode == MOpcode::REMW {
            vec![Some(2)]
        } else {
            vec![None]
        }
    });
    let mut counts = RecordCounts::default();
    *counts.get_mut(MOpcode::DIV as usize).ok_or("missing DIV")? = 2;
    *counts
        .get_mut(MOpcode::REMW as usize)
        .ok_or("missing REMW")? = 4;
    let layout = IntegerLayout::new(&counts)?;
    let sparse = SparseGeometry::new(&layout, 0, None)?;
    let native = SpartanLaneBatchSumchecks::for_geometry(3)?.geometry()?;
    let native = boolean_rounds(native.degree_schedule());
    let members = sparse.degrees().collect::<Vec<_>>();
    let schedule = HostSchedule::new(&native, &members)?;
    let mut compared = 0;
    let mut mismatch = false;
    let _ = visit_sparse_domain(&axes, 3, &[], |batch, phases| {
        if batch == RoundBatch::Outer {
            compared += 1;
            mismatch |= phases
                .iter()
                .skip(3)
                .map(|round| round.loss)
                .ne(schedule.degrees().iter().map(|&degree| degree as u64));
        }
    })?;
    if compared == 0 || mismatch {
        return Err("factorized Outer widths disagree with the joint verifier schedule".into());
    }
    Ok(())
}

// keep: (c) B2's Outer separates membership from the sparse prologue at both nonce widths
#[test]
fn sparse_prologue_and_membership_are_separate() -> Result<(), Box<dyn Error>> {
    for (rank, bits) in [(1, 0), (2, 1)] {
        let axes = MOpcode::ALL.map(|opcode| vec![(opcode == MOpcode::MULW).then_some(rank)]);
        let mut outer = Vec::new();
        let mut membership = Vec::new();
        let _ = visit_sparse_domain(&axes, rank, &[], |batch, phases| {
            if batch == RoundBatch::Outer {
                outer.extend_from_slice(phases);
            } else {
                membership.extend_from_slice(phases);
            }
        })?;
        let [prologue, _, _, native @ ..] = outer.as_slice() else {
            return Err("missing charged Outer runs".into());
        };
        let [membership] = membership.as_slice() else {
            return Err("missing membership squeeze".into());
        };
        if prologue.bits == 0
            || native.len() != rank + 6
            || native
                .iter()
                .any(|round| round.loss != 3 || round.bits != 2)
            || (membership.loss, membership.bits) != (rank as u64, bits)
        {
            return Err(format!("unexpected Outer or membership at M rank {rank}").into());
        }
    }
    Ok(())
}

// keep: (c) a scalar M record adds Bytecode endpoints and mixing but no rounds
#[test]
fn m_record_domain_keeps_zero_round_members() -> Result<(), Box<dyn Error>> {
    let configuration = Configuration::RV64I.with(Addon::M);
    let pointer = Pointer::balanced(10, 2)?;
    let native = m_record_batches(configuration, 10, 2, None)?;
    let scalar = m_record_batches(configuration, 10, 2, Some((0, &pointer)))?;
    let hosted = m_record_batches(configuration, 10, 2, Some((8, &pointer)))?;
    if scalar.len() != native.len()
        || scalar.len() >= hosted.len()
        || scalar.get(2).map(|p| p.absorbed_blocks) != Some(0)
        || native.get(2).map(|p| p.absorbed_blocks) != Some(0)
        || BinaryPhase::bytecode_mixing(1, 0, true).1
            != BinaryPhase::bytecode_mixing(1, 0, false).1 + 1
        || scalar.last().map(|p| p.absorbed_blocks)
            != native
                .last()
                .map(|p| p.absorbed_blocks + PointerCertificate::reads_for_pointer(&pointer))
    {
        return Err("M record phases disagree with Bytecode framing".into());
    }
    Ok(())
}

// keep: (c) independent flag partitions contribute to the shared Link price
#[test]
fn shared_link_prices_all_present_families() -> Result<(), Box<dyn Error>> {
    for (keccak, straddle, price) in [
        ([None, None], 1, (2, 1)),
        ([None, None], 7, (8, 3)),
        ([Some(13), None], 1, (14, 4)),
        ([None, Some(13)], 1, (14, 4)),
        ([Some(13), Some(13)], 1, (14, 4)),
    ] {
        let ports =
            retained_port_links(Some([Some(straddle), None]), keccak, [None; BIGINT_CLASSES])?;
        let phase = retained_link_phase(&ports)?.ok_or("missing shared router Link phase")?;
        if (phase.loss, phase.bits) != price {
            return Err(format!(
                "unexpected Link price {} at {} bits",
                phase.loss, phase.bits
            )
            .into());
        }
    }
    Ok(())
}

// keep: (c) the virtual store folds into RAM protection after each role’s register reads
#[test]
fn straddle_ports_follow_the_role_read_prelude() -> Result<(), Box<dyn Error>> {
    use crate::{key::FamilyEntry, statement::FamilyDescriptor};

    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let layout = Layout::new_with_configuration(8, 10, 0, configuration)?;
    let bytecode = BytecodeBatch::new(10, &layout, Role::Single, false)?;
    let single = project_straddle(10, &layout, Role::Single, [None, Some(1)])?;
    let first = project_straddle(10, &layout, Role::First, [None, Some(1)])?;
    let empty = project_straddle(10, &layout, Role::Single, [None, None])?;
    let mut single_ports = Vec::new();
    let mut first_ports = Vec::new();
    let mut empty_ports = Vec::new();
    bytecode.widths(Some(&single), &mut single_ports)?;
    bytecode.widths(Some(&first), &mut first_ports)?;
    bytecode.widths(Some(&empty), &mut empty_ports)?;
    let families = FamilyEntry::of(configuration);
    let exponents = families
        .iter()
        .map(|entry| {
            if entry.kind == StraddleFamily::StraddleStore.kind() {
                2
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    let descriptor = FamilyDescriptor::new(&layout, 10, &families, &exponents)?;
    let (_, _, actual_ports) = descriptor.staged_ports()?;
    let actual_ports = actual_ports.schedule();
    let hosting = Hosting::of_descriptor(&descriptor)?.with_port_schedule(actual_ports);
    let native = geometry_for_role(10, &layout, None, Role::Single, false)?;
    let actual = hosting.widths(RoundBatch::Bytecode, &native.memory_bytecode)?;
    let [_, parameters, _, endpoints] = bytecode.framing(Some(&single), None);
    let [_, empty_parameters, empty_mixing, _] = bytecode.framing(Some(&empty), None);
    let prices = |phases: Vec<PricedEvent>| {
        phases
            .into_iter()
            .filter_map(|phase| phase.price)
            .map(|price| (price.loss, price.checked_bits))
            .collect::<Vec<_>>()
    };
    let single = prices(single.read);
    let first = prices(first.read);
    if single != [(10, 4), (12, 4)]
        || first != [(1, 0), (12, 4)]
        || empty_parameters != BinaryPhase::default()
        || (empty_mixing.loss, empty_mixing.bits) != (1, 0)
        || !empty_ports.iter().any(|&degree| degree > 1)
        || parameters.bits == 0
        || single_ports != actual
        || endpoints.absorbed_blocks
            != BytecodeAddressValues::elements(false) + actual_ports.fields.iter().sum::<usize>()
        || single_ports != first_ports
    {
        return Err("projected port prices disagree with the role's read and port windows".into());
    }
    Ok(())
}

// keep: (b) a one-record Zbc table draws its gather and coverage coefficients without a point
#[test]
fn one_record_carryless_keeps_its_coefficients() -> Result<(), Box<dyn Error>> {
    use crate::bitz::bridge::coverage::gf_record_phase;
    use crate::stages::link::binary::BinaryRecordShape;
    let pointer = PointerLayout::new(6)?;
    let family = BinaryRecordShape::new(FamilyKind::CarrylessMultiply.code(), 0, pointer)?;
    let phase = gf_record_phase(&family);
    let expected = [
        GroupKind::Linear { len: 6 },
        GroupKind::Linear {
            len: MirrorCoefficients::draws(family.pointer()),
        },
    ];
    if !phase.groups.iter().map(|group| group.kind).eq(expected) {
        return Err(format!("unexpected singleton Zbc record groups {phase:?}").into());
    }
    Ok(())
}

// keep: (d) routing and GKR nonce counts use one native floor across the 256/257 boundary
#[test]
fn projected_keccak_nonces_follow_the_joint_batch() -> Result<(), Box<dyn Error>> {
    let mut rows = Vec::new();
    for (keccak, low, nonces) in [
        (None, None, 0),
        (Some((0, false)), Some((18, 5)), 247),
        (Some((0, true)), Some((16, 4)), 248),
        (Some((8, true)), Some((16, 4)), 248),
        (Some((9, true)), Some((18, 5)), 260),
    ] {
        let mut first = None;
        let mut count = 0;
        visit_exponent_phases(&Levels::absent(), keccak, &mut rows, |phase, _| {
            if phase.bits != 0 {
                let _ = first.get_or_insert((phase.loss, phase.bits));
                count += 1;
            }
        })?;
        if first != low || count != nonces {
            return Err(format!("{keccak:?} starts with {first:?} and has {count} nonces").into());
        }
    }
    Ok(())
}

// keep: (b) only the final uninterrupted gather includes the slot multipliers
#[test]
fn binary_gather_physical_prices() -> Result<(), Box<dyn Error>> {
    use crate::{key::FamilyEntry, statement::FamilyDescriptor};

    let gf = Configuration::RV64I.with(Addon::Xgf128);
    let cl = Configuration::RV64I.with(Addon::Zbc);
    for binary in [gf, cl, gf.with(Addon::Zbc)] {
        for config in [binary, binary.with(Addon::Zicclsm)] {
            let layout = Layout::new_with_configuration(8, 10, 0, config)?;
            let entries = FamilyEntry::of(config);
            let products = usize::from(config.xgf128()) + usize::from(config.zbc());
            for m in 0..=2u8 {
                let exponents = vec![m + 1; FamilyEntry::exponent_entries(&entries).count()];
                let families = FamilyDescriptor::new(&layout, 10, &entries, &exponents)?;
                let hosting = Hosting::for_staged_descriptor(&families)?;
                let table =
                    PhaseTable::for_statement(10, &layout, None, false, Role::Single, &hosting)?;
                let mut phases = table
                    .phases()
                    .filter(|(site, _, _)| *site == Some(PhaseSite::BinaryGather));
                for i in 0..products {
                    let (_, groups, bits) = phases.next().ok_or("missing binary gather")?;
                    let last = i + 1 == products && !config.zicclsm();
                    let loss = u64::from(m) + 1 + u64::from(last);
                    let applied = u32::from(bits.ok_or("unprotected binary gather")?.get());
                    let projected = binary_bridge_phases(usize::from(m), last)?;
                    if phase::loss(&groups) != loss
                        || phase::elements(&groups) != usize::from(m) + if last { 9 } else { 5 }
                        || applied != (loss - 1).bit_width().max(1)
                        || (projected.loss, projected.bits) != (loss, applied)
                    {
                        return Err(format!("incorrect gather {i} for {config:?} at m={m}: {groups:?}, {applied} bits").into());
                    }
                }
                if phases.next().is_some() {
                    return Err("unexpected extra binary gather".into());
                }
            }
        }
    }
    Ok(())
}
