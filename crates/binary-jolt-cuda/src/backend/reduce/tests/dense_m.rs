use std::error::Error;

use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::integer::{placement::RecordPlacement, MOpcode};
use binary_jolt_arith::{Addon, BitsRow, Configuration, Layout};
use binary_jolt_verifier::stages::reduce::cycles::bits_reduction::BitsColumnClaim;
use binary_jolt_verifier::stages::reduce::cycles::verify::Inputs;
use binary_jolt_verifier::stages::reduce::cycles::{
    BytecodeReadCycleInputClaims, RamRaProductInputClaims, ReduceCyclesBatchInputClaims,
    ReduceCyclesBatchInputPoints, ReduceCyclesBatchSumchecks,
};
use jolt_field::F128;

use super::super::layout::scratch_transcript;
use crate::device::schedule::reduce_family::{BankInput, FamilyCapacity, FamilyProgram};
use crate::device::Shape;

#[path = "../../../../examples/gpu_stage_audit/reducer.rs"]
mod reducer;
use reducer::{declare_reducer, AuditFamily};

const LOG_T: u8 = 26;

fn family_program() -> Result<FamilyProgram, Box<dyn Error>> {
    // The CPU probe for real_dense_m/rv64im/T26 reads word 3 of one sheet.
    // Its bank geometry depends on the row rectangles and slot widths.
    let mut banks = vec![(0, 24, 2)];
    let mut row = 1 << 24;
    for log_rows in (1..=18).rev() {
        let slots = log_rows.min(3) as usize;
        let advice_slots = log_rows.min(2) as usize;
        for (offset, slot_bits) in
            [0, 1, 2, 3, 3, 4]
                .into_iter()
                .zip([slots, slots, slots, 0, advice_slots, 0])
        {
            banks.push((row + (offset << log_rows), log_rows, slot_bits));
        }
        row += 5 << log_rows;
    }
    banks.extend((row..row + 5).map(|row| (row, 0, 0)));
    row = 20 << 20;
    for log_rows in (18..=22).rev() {
        banks.push((row, log_rows, 0));
        row += 1 << log_rows;
    }

    const WORD: usize = 3;
    let phi = [[F128::default(); 64]; 8];
    let point = [F128::default(); LOG_T as usize];
    let banks = banks
        .into_iter()
        .map(|(row, log_rows, slot_bits)| BankInput {
            rect: Rect {
                column: 64 * WORD,
                row,
                log_columns: 6,
                log_rows,
            },
            slot_bits,
            sheet_start: 0,
            word: WORD,
            phi: &phi[..1 << slot_bits],
            point: &point[..log_rows as usize - slot_bits],
        });
    Ok(FamilyProgram::from_banks(LOG_T.into(), banks)?)
}

// keep: (b) the exact T26 dense-M placement and its live family fit the device reducer
#[test]
fn real_dense_m_t26_admits_device_reduce_cycles() -> Result<(), Box<dyn Error>> {
    let base = Layout::new_with_configuration(9, 9, 0, Configuration::RV64I.with(Addon::M))?;
    let mut counts = [0; MOpcode::ALL.len()];
    for opcode in [
        MOpcode::MUL,
        MOpcode::MULH,
        MOpcode::MULHU,
        MOpcode::DIV,
        MOpcode::REM,
    ] {
        counts[opcode as usize] = (1 << (LOG_T - 7)) - 1;
    }
    let (layout, placement) =
        RecordPlacement::with_native_layout(&base, LOG_T.into(), &counts, &[])?;
    assert_eq!(placement.live(), 2_621_435);
    assert_eq!(placement.log_records(), Some(22));
    assert_eq!(placement.geometry().committed_sheets(), 1);
    assert_eq!((layout.bytecode_ra().len(), layout.ram_ra().len()), (2, 2));

    let program = family_program()?;
    let measured = FamilyCapacity::for_program(&program);
    assert_eq!(
        measured,
        FamilyCapacity {
            job_fields: 101_272,
            const_fields: 36_312,
            work_fields: 22_241_543,
        }
    );
    let sheets = usize::try_from(placement.geometry().committed_sheets())?;
    let row_fields = sheets * ((size_of::<BitsRow>() / size_of::<F128>()) << LOG_T);
    let mut shape = Shape::new(LOG_T.into(), 1, vec![22]);
    assert!(
        declare_reducer(
            &mut shape,
            &layout,
            AuditFamily::RealWorkload {
                has_records: true,
                measured: None,
            },
        )
        .is_err(),
        "an occupied real workload must supply its measured family capacity"
    );
    let selected = declare_reducer(
        &mut shape,
        &layout,
        AuditFamily::RealWorkload {
            has_records: true,
            measured: Some(measured),
        },
    )?
    .ok_or("missing planned dense-M family capacity")?;
    assert!(
        selected.job_fields >= 101_272,
        "dense-M T26 cycle-family reservation is too small: {selected:?}"
    );
    let declared = shape
        .reduce_layouts()
        .cycles
        .as_ref()
        .ok_or("missing dense-M cycle layout")?;
    let family = declared
        .family
        .as_ref()
        .ok_or("missing dense-M cycle family")?;
    assert!(declared.admits(&layout, LOG_T.into(), true));
    assert!(family.tables.admits(&program, row_fields));

    let mut reference_shape = Shape::new(LOG_T.into(), 1, vec![22]);
    let reference = declare_reducer(&mut reference_shape, &layout, AuditFamily::Reference)?
        .ok_or("missing planned reference capacity")?;
    assert_eq!(reference.job_fields, 65_536);
    let reference_family = reference_shape
        .reduce_layouts()
        .cycles
        .as_ref()
        .and_then(|cycles| cycles.family.as_ref())
        .ok_or("missing reference cycle family")?;
    assert!(!reference_family.tables.admits(&program, row_fields));

    let batch = ReduceCyclesBatchSumchecks::for_geometry(LOG_T.into(), &layout)?;
    let inputs = Inputs {
        points: ReduceCyclesBatchInputPoints {
            bytecode_read_cycle: batch.bytecode_read_cycle.input_points(),
            ram_ra_product: batch.ram_ra_product.input_points(),
            bits_reduction: batch.bits_reduction.input_points(),
            chunk_mirror: batch.chunk_mirror.input_points(),
        },
        batch,
        claims: ReduceCyclesBatchInputClaims {
            bytecode_read_cycle: BytecodeReadCycleInputClaims {
                address_claim: F128::default(),
            },
            ram_ra_product: RamRaProductInputClaims {
                ram_ra_read: F128::default(),
                ram_ra_val: F128::default(),
            },
            bits_reduction: Default::default(),
            chunk_mirror: Default::default(),
        },
    }
    .with_bridge(Some(BitsColumnClaim {
        support: vec![(0, F128::from_raw(1))],
        value: F128::default(),
    }));
    let challenges = inputs
        .batch
        .draw_challenges(&mut scratch_transcript(None))?;
    assert!(declared.admit_inputs(&inputs, &challenges).is_some());
    Ok(())
}
