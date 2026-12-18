use std::error::Error;

use binary_jolt_arith::{LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use binary_jolt_verifier::{
    admission::descriptor::RegistrationDescriptor,
    advice::{reduction::DEGREE, AdviceRegion},
    continuation::Role,
    test_utils::{
        grind_audit::BinaryPhase,
        snapshot_inventory::{chunk_seal_inventory, snapshot_inventories},
    },
};
use serde_json::{json, Value};

use super::{whir::WhirRecords, Envelope};

pub(super) struct Advice {
    refs: Vec<String>,
    reductions: Vec<Value>,
    identity_bytes: usize,
}

impl Advice {
    pub(super) fn new(whir: &mut WhirRecords<'_>) -> Result<Self, Box<dyn Error>> {
        let mut refs = Vec::new();
        let mut reductions = Vec::new();
        let mut identity_bytes = 0;
        let round = BinaryPhase::round(DEGREE)?;
        for region in AdviceRegion::opening_domain() {
            refs.push(whir.single_record(region.geometry(), region.parameters()?, "advice")?);
            identity_bytes = identity_bytes.max(region.identity_bytes()?);
            let words = usize::from(region.log_words());
            let mut phases = vec![round; words];
            // The initial evaluation precedes the compressed rounds.
            phases
                .first_mut()
                .ok_or("empty advice reduction")?
                .absorbed_blocks += 1;
            phases.push(column(SHEET_COLUMNS));
            reductions.push(Envelope::of(&phases).record(
                "advice.reduction",
                &["Rounds", "ColumnPoint"],
                json!({"log_words": words}),
                json!({"degree": DEGREE, "round_bits": round.bits, "column_bits": 0}),
            ));
        }
        Ok(Self {
            refs,
            reductions,
            identity_bytes,
        })
    }

    pub(super) fn bind(&self, rows: &[RegistrationDescriptor]) -> Value {
        let io = rows
            .iter()
            .map(|row| row.fields().statement_caps.public_io_words_max)
            .max()
            .unwrap_or_default();
        let digest = 32;
        let word = size_of::<u64>();
        let identity = word + self.identity_bytes.next_multiple_of(word);
        // The execution digest precedes the padded identity.
        // The execution digest hashes a tag, two digests, 27 header and layout
        // words, two lengths, two flags, the I/O bodies and the same identity.
        json!({
            "boundary": "advice.bind", "entries": ["AdvisedChunk", "AdviceIdentity"],
            "absorbed_blocks": digest + identity,
            "other_queries": 3 * digest + (31 + io as usize) * word + identity + 1,
            "max_phase_blocks": 0, "squeezed_blocks": 0,
        })
    }

    pub(super) fn commitment(&self) -> Value {
        // The separate commit session binds its ID and padded metadata.
        // The full identity bounds the metadata and commit samples together.
        json!({
            "boundary": "advice.commit", "whir_refs": self.refs,
            "absorbed_blocks": 32
                + size_of::<u64>() + self.identity_bytes.next_multiple_of(size_of::<u64>()),
        })
    }

    pub(super) fn reduction(&self, optional: bool) -> impl Iterator<Item = Value> + '_ {
        self.reductions.iter().cloned().map(move |mut record| {
            record["allow_absent"] = json!(optional);
            record
        })
    }

    pub(super) fn opening(&self, optional: bool) -> Value {
        json!({"boundary": "advice.open", "whir_refs": self.refs, "allow_absent": optional})
    }
}

// Each column claim uses only the top coordinate. Charging the point separately
// also covers a last point sharing its zero-bit squeeze with Value coefficients.
fn column(absorbed: usize) -> BinaryPhase {
    BinaryPhase::scheduled(1, 0, LOG_SHEET_COLUMNS, absorbed)
}

pub(super) fn requests(role: Role, bits: u8) -> Result<Vec<Value>, Box<dyn Error>> {
    if role == Role::Single {
        return Ok(Vec::new());
    }
    // A First chunk has exactly one endpoint. Charge its header (root, exponent
    // and samples) and request once per direction. The seal has its own record.
    let mut largest = None;
    for row in snapshot_inventories(Role::First, bits) {
        let bytes = row?.chunk.absorb_bytes - chunk_seal_inventory().absorb_bytes;
        largest = largest.max(Some(bytes));
    }
    let price = Envelope::of(&[column(largest.ok_or("no admitted snapshot geometry")?)]);
    Ok([
        (role.has_input(), "snapshot.in"),
        (role.has_output(), "snapshot.out"),
    ]
    .into_iter()
    .filter(|&(present, _)| present)
    .map(|(_, name)| {
        price.clone().record(
            name,
            &["ColumnPoint"],
            json!({"snapshot_bits_max": bits}),
            json!("one_snapshot_endpoint"),
        )
    })
    .collect())
}
