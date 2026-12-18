//! Rust expressions for the typed data emitted by the trusted capsule build.

use super::PinnedArithmetic;
use crate::bitz::plan::{BitzPlan, ExpectedBytes, IntegerClass, Part, Placement, Schedule};
use crate::bitz::{leaves::PieceClass, piop::IntegerLayout};
use binary_jolt_arith::integer::MOpcode;
use std::fmt::{Error, Write};

impl PinnedArithmetic {
    pub(crate) fn image_source_for(&self, bigint_envelope: bool) -> Result<String, Error> {
        let plan = &self.plan;
        let layout = &self.layout;
        let mut source = String::from(
            "Some(|| {
                use binary_jolt_arith::integer::MOpcode;
                use binary_jolt_verifier::bitz::{bridge::claims, exponent, leaves, piop, plan::{self, BitzPlan, Levels, Ratio}, prepared::PinnedArithmetic};
                let arithmetic_plan = ",
        );
        plan.image_source(&mut source)?;
        source.push_str("; Ok(PinnedArithmetic { layout: ");
        if bigint_envelope || layout.is_bigint() || plan.shared_width.is_some() {
            let m = MOpcode::ALL
                .map(|op| u64::from(layout.class_capacity(IntegerClass::of_opcode(op))));
            let big = IntegerClass::BIGINT.map(|class| u64::from(layout.class_capacity(class)));
            let live_m = record_counts(layout)?;
            let live_big = layout.bigint_counts().ok_or(Error)?;
            let rebind = (live_m, live_big) != (m, big);
            if rebind {
                source.push_str("{ let mut layout = ");
            }
            if let Some(width) = plan.shared_width {
                write!(
                    source,
                    "piop::IntegerLayout::from_shared(&{m:?}, {}, {width})",
                    layout.log_slots()
                )?;
            } else {
                write!(source,"piop::IntegerLayout::from_bigint_plan(&{m:?}, &{big:?}, &arithmetic_plan.layout)")?;
            }
            source.push_str(".map_err(|_| plan::PlanError::NoSchedule)?");
            if rebind {
                write!(source,"; layout.bind_bigint_counts(&{live_m:?}, &{live_big:?}).map_err(|_| plan::PlanError::NoSchedule)?; layout }}")?;
            }
        } else {
            layout_source(&mut source, layout)?;
        }
        write!(
            source,
            ", plan: arithmetic_plan, leaves: leaves::LeafSchedule {{ split_count: {}, decoder_count: {}, \
             native_endpoints: Vec::new(), combined_classes: vec![",
            self.leaves.split_count, self.leaves.decoder_count,
        )?;
        for class in &self.leaves.combined_classes {
            write!(source, "{},", class_source(*class))?;
        }
        write!(
            source,
            "] }}, exponent: {}, endpoints: vec![",
            self.exponent.image_source(),
        )?;
        for (opcode, source_id) in &self.endpoints {
            write!(
                source,
                "(MOpcode::{opcode:?}, {}),",
                source_id.image_source()
            )?;
        }
        source.push_str("] }) })");
        Ok(source)
    }
}

fn class_source(class: PieceClass) -> String {
    let fields = match class {
        PieceClass::Native { opcode, source } => {
            format!("Native {{ opcode: MOpcode::{opcode:?}, source: {} }}", source.image_source())
        }
        PieceClass::Advice(opcode) => format!("Advice(MOpcode::{opcode:?})"),
        PieceClass::Quotient(opcode) => format!("Quotient(MOpcode::{opcode:?})"),
        PieceClass::Gap(opcode) => format!("Gap(MOpcode::{opcode:?})"),
        PieceClass::Auxiliary(table) => format!("Auxiliary({table})"),
        PieceClass::BigintAdvice { ordinal, first_bit, bits } => format!(
            "BigintAdvice {{ ordinal: {ordinal}, first_bit: {first_bit}, bits: binary_jolt_verifier::bitz::bridge::weights::TableBits::{bits:?} }}"
        ),
        PieceClass::BigintNative { ordinal, source } => {
            format!("BigintNative {{ ordinal: {ordinal}, source: {} }}", source.image_source())
        }
    };
    format!("leaves::PieceClass::{fields}")
}

impl BitzPlan {
    pub(crate) fn image_source(&self, source: &mut String) -> Result<(), Error> {
        let plan = self;
        write!(
            source,
            "BitzPlan {{layout: plan::Layout {{ log_N: {}, rectangles: vec![",
            plan.layout.log_N,
        )?;
        for rect in &plan.layout.rectangles {
            let part = match rect.part {
                Part::Whole => String::from("plan::Part::Whole"),
                Part::Bit(bit) => format!("plan::Part::Bit({bit})"),
            };
            write!(
                source,
                "plan::Rectangle {{ class: plan::IntegerClass::{:?}, part: {part}, size: {}, offset: {} }},",
                rect.class, rect.size, rect.offset,
            )?;
        }
        write!(
            source,
            "] }}, log_records: {}, shared_width: {:?}, defect_bits: {}, fq_rows: {}, fq_multiplications: {}, \
             guards: {}, pointer_chunks: {:?}, committed_bits: {}, late: {}, schedule: ",
            plan.log_records,
            plan.shared_width,
            plan.defect_bits,
            plan.fq_rows,
            plan.fq_multiplications,
            plan.guards,
            plan.pointer_chunks,
            plan.committed_bits,
            late_source(plan.late),
        )?;
        schedule_source(&plan.schedule, source)?;
        source.push('}');
        Ok(())
    }
}

fn record_counts(layout: &IntegerLayout) -> Result<[u64; MOpcode::ALL.len()], Error> {
    let mut counts = [0; MOpcode::ALL.len()];
    for (opcode, block) in layout.m_blocks() {
        let index = MOpcode::ALL
            .iter()
            .position(|&candidate| candidate == opcode)
            .ok_or(Error)?;
        *counts.get_mut(index).ok_or(Error)? = block.records;
    }
    Ok(counts)
}

fn layout_source(source: &mut String, layout: &IntegerLayout) -> Result<(), Error> {
    write!(
        source,
        "piop::IntegerLayout::from_schedule({}, {}, {}, &[",
        layout.log_slots(),
        layout.log_bits(),
        layout.equation_slots(),
    )?;
    for block in layout.blocks() {
        let opcode = block.opcode().ok_or(Error)?;
        write!(
                source,
                "piop::Block {{ kind: piop::ClassKind::M(MOpcode::{opcode:?}), records: {}, log_capacity: {}, offset: {} }},",
                block.records, block.log_capacity, block.offset,
            )?;
    }
    source.push_str("], &[");
    for rect in layout.rectangles() {
        write!(
                source,
                "piop::Rectangle {{ block: {}, first_bit: {}, log_width: {}, log_size: {}, offset: {} }},",
                rect.block, rect.first_bit, rect.log_width, rect.log_size, rect.offset,
            )?;
    }
    source.push_str("])");
    Ok(())
}

fn schedule_source(schedule: &Schedule, source: &mut String) -> Result<(), Error> {
    let Schedule {
        prime,
        sites,
        expected_grind,
        sampler_work,
        levels,
        aux,
        plain_bytes,
        bytes,
        work,
        exponentiations,
    } = schedule;
    let rows: Vec<_> = levels.as_slice().iter().map(|level| level.r()).collect();
    let n = levels.first().map_or(0, |level| level.n());
    let aux = aux.map_or_else(
        || String::from("None"),
        |aux| {
            format!(
                "Some(plan::AuxRoot {{ live_bits: {}, log_capacity: {}, rate_log: {}, \
                 closing: {}, symbol_bytes: {} }})",
                aux.live_bits,
                aux.log_capacity,
                aux.rate_log,
                bytes_source(aux.closing),
                aux.symbol_bytes,
            )
        },
    );
    write!(
        source,
        "plan::Schedule {{ prime: plan::PrimeSource::{prime:?}, sites: plan::{sites:?}, \
         expected_grind: const {{ Ratio::new({}, {}) }}?, sampler_work: {sampler_work}, \
         levels: Levels::try_from(({n}, vec!{rows:?}))?, aux: {aux}, plain_bytes: {plain_bytes}, \
         bytes: {}, work: {work}, exponentiations: {exponentiations} }}",
        expected_grind.numerator(),
        expected_grind.denominator(),
        bytes_source(*bytes),
    )
}

fn bytes_source(bytes: ExpectedBytes) -> String {
    format!(
        "plan::ExpectedBytes::new({}, {})",
        bytes.whole(),
        bytes.fraction(),
    )
}

fn late_source(late: Option<Placement>) -> String {
    late.map_or_else(
        || String::from("None"),
        |late| {
            format!("Some(plan::Placement::{late:?})").replace("SparseDims {", "plan::SparseDims {")
        },
    )
}
