use std::error::Error;

use binary_jolt_arith::{LOG_ROW_WORDS, SHEET_COLUMNS};
use binary_jolt_verifier::{
    admission::{
        bounds::{MAX_FRONTEND_ELEMENTS, MAX_FRONTEND_NONCE_BYTES},
        descriptor::RegistrationDescriptor,
    },
    commitment::StaticGeometry,
    grinding::{phase::elements, PhaseTable, PlanEntry},
    whir::params::Schedule,
};
use serde_json::{json, Value};

use super::whir::exponents;

pub(super) fn inventory(rows: &[RegistrationDescriptor]) -> Result<Value, Box<dyn Error>> {
    let mut maxima = [0; 4];
    for row in rows {
        for (maximum, value) in maxima.iter_mut().zip(inventory_for_row(row)?) {
            *maximum = (*maximum).max(value);
        }
    }
    let [absorbed, squeezed, longest, outside] = maxima;
    Ok(json!({
        "boundary": "native_inventory",
        "entries": ["statement", "native_frontend", "program_and_key_setup"],
        "rule": {"kind": "bound", "argument": "native_proof_caps_and_per_batch_preludes"},
        "absorbed_blocks": absorbed,
        "squeezed_blocks": squeezed,
        "max_phase_blocks": longest,
        "other_queries": outside,
    }))
}

fn inventory_for_row(row: &RegistrationDescriptor) -> Result<[usize; 4], Box<dyn Error>> {
    let fields = row.fields();
    let sizes = fields.sizes;
    let maximum = |mask| exponents(mask).last().ok_or("empty native size mask");
    let trace = maximum(sizes.trace_bits)?;
    let ram = maximum(sizes.ram_bits)?;
    let bytecode = maximum(sizes.bytecode_bits)?;
    let committed = fields.program_modes == 2;
    let image = maximum(sizes.image_bits)?;
    let plan = PhaseTable::new(trace, bytecode, ram, committed.then_some(image))?;
    let mut batches = 0;
    let mut vectors = 0;
    for entry in plan.entries() {
        match entry {
            PlanEntry::Phase { groups, .. } => vectors += elements(groups),
            PlanEntry::Rounds { .. } => batches += 1,
        }
    }
    // Each product point fits inside F2's trace width and has its own relation,
    // so only the squeeze length grows. The batch prelude covers member mixing.
    let config = fields.configuration;
    vectors += trace * (usize::from(config.xgf128()) + usize::from(config.zbc()));
    let digest_bytes = 32;
    let word_bytes = size_of::<u64>();
    let io_words = fields.statement_caps.public_io_words_max as usize;
    // The statement's fixed words, session and digests fit in 32 words
    // and four digests. Variable I/O uses two length words and padded bodies.
    let statement = (34 + io_words) * word_bytes + 4 * digest_bytes;
    // The native batches each absorb their input claims and draw batch/member
    // coefficients. One trace sheet per batch covers both, including the
    // chunk-mirror coefficients. Each wire element and expanded nonce costs
    // at most one block, even at an absorb boundary.
    let prelude = batches * SHEET_COLUMNS;
    let front = MAX_FRONTEND_ELEMENTS + MAX_FRONTEND_NONCE_BYTES as usize;
    let (static_samples, static_setup) = if committed {
        let mut samples = 0;
        for static_rows in exponents(sizes.static_row_bits) {
            let geometry = StaticGeometry::new(static_rows - 1, LOG_ROW_WORDS)?;
            samples = samples.max(Schedule::static_opening(geometry)?.commit_samples());
        }
        // Session, registration, metadata, program digest, root and samples.
        (samples, 32 * word_bytes + 4 * digest_bytes + 16 * samples)
    } else {
        (0, 0)
    };
    // Each source instruction contributes a PC, opcode/registers and immediate.
    // Each nonzero image word contributes its address and value.
    let program_bytes = (3 * (1usize << bytecode) + 2 * (1usize << image)) * word_bytes;
    let descriptor_bytes = row.encode().len();
    let hash_bytes = program_bytes + static_setup + descriptor_bytes + statement;
    Ok([
        statement + front + prelude + static_setup,
        front + vectors + prelude + static_samples,
        vectors + prelude + static_samples + 1,
        hash_bytes,
    ])
}
