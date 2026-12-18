use super::{load_guest, NodeImage, NodeRelease, NodeResult};
use crate::{aggregator, ledger::NodeProfile, provenance::sha256, recursion_union::Phase};
use binary_jolt_verifier::admission::{
    descriptor::admission::CONTINUATION_ADVICE_CHUNK_CAP, DescriptorPolicy,
};
use binary_jolt_verifier::join::{
    group::NodeKind,
    union::{encode_output, ChildKind, NodeContext, NodePublicInput, NODE_PHASE_WORD},
};
use jolt_riscv::RamAccess;
use serde_json::json;
use std::{
    collections::BTreeMap,
    env::{self, VarError},
    fs,
    path::Path,
};

pub(crate) fn check_node(
    elf: &Path,
    traps: &Path,
    public: &Path,
    advice: &Path,
    pc_counts: Option<&Path>,
    stage_sites: Option<&Path>,
) -> NodeResult<()> {
    let public = fs::read(public)?;
    let advice = fs::read(advice)?;
    let elf = fs::read(elf)?;
    let guest = load_guest(&elf, traps)?;
    NodeRelease::require_node(guest.node_release)?;
    let chunk_cap = match env::var("BINARY_JOLT_NODE_CHUNK_CAP") {
        Ok(value) => value.parse::<u32>()?,
        Err(VarError::NotPresent) => CONTINUATION_ADVICE_CHUNK_CAP,
        Err(error) => return Err(error.into()),
    };
    if !(2..=CONTINUATION_ADVICE_CHUNK_CAP).contains(&chunk_cap) {
        return Err("invalid experimental Node chunk cap".into());
    }
    let mut expected_markers = Vec::new();
    let receipt = aggregator::verify(
        &public,
        &advice,
        DescriptorPolicy::with_continuations(chunk_cap),
        |phase| {
            expected_markers.push(phase);
        },
    )
    .map_err(|code| format!("native node ({code})"))?;
    let children = match receipt.children.kind() {
        ChildKind::Base => "base",
        ChildKind::Recursive => "recursive",
    };
    let keys = NodeContext::from_bytes(NodePublicInput::parse(&public)?.context)?.keys();
    let advice_bytes = advice.len();
    let mut profile = pc_counts
        .map(|_| NodeProfile::new(&guest, &elf, stage_sites))
        .transpose()?;
    let input_digests = profile.as_ref().map(|_| (sha256(&public), sha256(&advice)));
    let origins = guest
        .image
        .instructions
        .iter()
        .map(|instruction| instruction.row().address as u64)
        .collect::<Vec<_>>();
    let image_bytes = elf.len();
    let (image, program) = NodeImage::from_guest(elf, guest, NodeKind::Upper)?;
    let phase_address = image.layout.output_start + NODE_PHASE_WORD as u64 * 8;
    let mut phase = None;
    let mut rows = BTreeMap::new();
    let mut markers = Vec::new();
    let mut cycles = 0_u64;
    let preflight = image
        .execution(&program.bytecode, &public, advice)?
        .check(None, |row| {
            let index = row.instruction_index() as usize;
            cycles += u64::from(origins.get(index) == Some(&row.pc()));
            if let Some(profile) = &mut profile {
                profile.observe(
                    index,
                    row.pc(),
                    phase,
                    row.registers()
                        .rd
                        .map(|write| (write.register, write.post_value)),
                );
            }
            *rows.entry(phase).or_insert(0_u64) += 1;
            if let RamAccess::Write(write) = row.ram_access() {
                if write.address == phase_address {
                    phase = Phase::from_marker(write.post_value);
                    markers.push(phase);
                }
            }
        });
    let observed_rows: u64 = rows.values().sum();
    let phases = rows
        .into_iter()
        .map(|(phase, rows)| json!({"phase":format!("{phase:?}"),"rows":rows}))
        .collect::<Vec<_>>();
    let mut report = json!({
        "kind": "node_census",
        "accepts": false,
        "children": children,
        "node_key": hex::encode(keys.node),
        "child_count": receipt.children.get(),
        "chunk_cap": chunk_cap,
        "advice_bytes": advice_bytes,
        "cycles": cycles,
        "expanded_rows": observed_rows,
        "image_bytes": image_bytes,
        "phases": phases,
    });
    if let Some((profile, path)) = profile.as_ref().zip(pc_counts) {
        report["profile"] = profile.finish(observed_rows, path)?;
        report["profile"]["input_sha256"] = json!(input_digests);
    }
    let preflight = match preflight {
        Ok(preflight) => preflight,
        Err(error) => {
            report["refusal"] = json!(error.to_string());
            println!("{report}");
            return Err(error);
        }
    };
    if preflight.statement.device.outputs != encode_output(receipt.receipt())?
        || markers
            .into_iter()
            .ne(expected_markers.into_iter().map(Some))
    {
        return Err(format!("node guest differs from native verification at {phase:?}").into());
    }
    report["accepts"] = json!(true);
    report["interval"] = json!([preflight.receipt.start, preflight.receipt.end]);
    report["padded_rows"] = json!(preflight.log_T.cycles());
    report["log_K_ram"] = json!(preflight.log_K_ram);
    println!("{report}");
    Ok(())
}
