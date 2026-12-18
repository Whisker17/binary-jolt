use super::{load_guest, NodeImage, NodeRelease, NodeResult};
use crate::{
    aggregator::{self, AdviceChild},
    continuation::Request,
    continuation_fixture::{chunk_count, read_requests},
    envelope::Reader,
    node_rows::host_row_cap,
    outer::OUTER_SUCCESS,
    recursion_nodes::{node_digest, node_input},
    recursion_union::{blob, padded_blob, Phase, Status},
};
use binary_jolt_verifier::{
    admission::DescriptorPolicy,
    format::PREFIX_BYTES,
    join::{
        group::NodeKind,
        union::{NodePublicInput, MAX_CHUNK_CHILDREN, NODE_ADVICE_BYTES, NODE_PHASE_WORD},
    },
    proof::stream::list::{self, List},
};
use jolt_program::execution::{TraceError, TraceInputs};
use jolt_riscv::RamAccess;
use serde_json::json;
use std::{fs, path::Path};

pub(crate) fn check_node_refusals(
    elf: &Path,
    traps: &Path,
    export: &Path,
    key: &Path,
) -> NodeResult<()> {
    let elf = fs::read(elf)?;
    let guest = load_guest(&elf, traps)?;
    NodeRelease::require_node(guest.node_release)?;
    let (image, _) = NodeImage::from_guest(elf, guest, NodeKind::Upper)?;
    let node_key = node_digest(key)?;
    let requests = read_requests(export, 0..chunk_count(export)?)?;
    for (index, (_, raw)) in requests.iter().enumerate() {
        let (public, advice) = node_input(node_key, &[AdviceChild::Base(raw)])?;
        let gamma = NodePublicInput::parse(&public)?.context;
        let mut items = List::read(&advice, 0, 1, NODE_ADVICE_BYTES)?;
        let (_, item) = items.item()?;
        items.finish()?;
        let mut reader = Reader::new(item);
        let _ = reader
            .word()
            .map_err(|status| format!("node header ({status})"))?;
        let _ = padded_blob(&mut reader).map_err(|status| format!("base descriptor ({status})"))?;
        let header = &item[..item.len() - reader.remaining()];
        let packed = padded_blob(&mut reader).map_err(|status| format!("child blob ({status})"))?;
        let rest = reader
            .take(reader.remaining())
            .map_err(|status| format!("node prime advice ({status})"))?;
        let request = Request::parse_embedded(packed, |_| Ok(()))
            .map_err(|status| format!("packed request {index} ({status})"))?;
        let replace = |frame: Vec<u8>| {
            let mut item = header.to_vec();
            blob(&mut item, &frame);
            item.extend_from_slice(rest);
            list::encode(&[&item], 1, NODE_ADVICE_BYTES)
        };
        let check = |advice: Vec<u8>, case| {
            let public = NodePublicInput {
                context: gamma,
                advice_bytes: advice.len().try_into()?,
            };
            check_refusal(&image, public, advice, index, case)
        };
        for (name, offset) in [
            ("wrong_role", PREFIX_BYTES),
            ("wrong_index", PREFIX_BYTES + 1),
            ("tampered_chunk", request.proof.len() / 2),
        ] {
            let at = request
                .proof_offset()
                .checked_add(offset)
                .ok_or("proof offset overflow")?;
            let mut frame = packed.to_vec();
            *frame.get_mut(at).ok_or("missing changed proof byte")? ^= 1;
            check(replace(frame)?, name)?;
        }
        let (other_context, _) = requests
            .get((index + 1) % requests.len())
            .ok_or("missing alternate chunk context")?;
        let frame = request
            .replace_context(other_context)
            .map_err(|status| format!("could not replace context ({status})"))?;
        check(replace(frame)?, "wrong_context")?;
        if index != 0 && requests.len() > 2 {
            let (context, wire) = requests
                .get(index % (requests.len() - 1) + 1)
                .ok_or("missing alternate certificate")?;
            let other = Request::parse(wire, context)
                .map_err(|status| format!("could not parse alternate request ({status})"))?;
            let port = other
                .incoming
                .ok_or("alternate request has no certificate")?;
            let frame = request
                .replace_certificate(port.certificate)
                .map_err(|status| format!("could not swap certificate ({status})"))?;
            check(replace(frame)?, "swapped_seam")?;
        }
        if index == 0 {
            let count = MAX_CHUNK_CHILDREN + 1;
            let mut empty_child = item.get(..8).ok_or("missing child tag")?.to_vec();
            blob(&mut empty_child, &[]);
            blob(&mut empty_child, &[]);
            let oversized = list::encode(
                &vec![empty_child.as_slice(); count],
                count,
                NODE_ADVICE_BYTES,
            )?;
            check(oversized, "too_many_chunks")?;
            let mut bytes = advice;
            bytes.extend_from_slice(&0u64.to_le_bytes());
            check(bytes, "trailing_word")?;
            let public = NodePublicInput {
                context: gamma,
                advice_bytes: (NODE_ADVICE_BYTES + size_of::<u64>()).try_into()?,
            };
            check_refusal(&image, public, Vec::new(), index, "over_aperture")?;
        }
    }
    Ok(())
}

fn check_refusal(
    image: &NodeImage,
    input: NodePublicInput<'_>,
    advice: Vec<u8>,
    index: usize,
    case: &str,
) -> NodeResult<()> {
    let public = input.to_bytes()?;
    let mut native_phase = None;
    let Err(status) = aggregator::verify(
        &public,
        &advice,
        DescriptorPolicy::experimental(),
        |phase| {
            native_phase = Some(phase);
        },
    ) else {
        return Err(format!("native node accepted {case} for chunk {index}").into());
    };
    let oversized = case == "too_many_chunks";
    if oversized && (status != Status::Context as u64 || native_phase != Some(Phase::Setup)) {
        return Err(
            format!("oversized node had native status {status} at {native_phase:?}").into(),
        );
    }
    let marker_address = image.layout.output_start + NODE_PHASE_WORD as u64 * 8;
    let mut guest_phase = None;
    let cap = host_row_cap();
    let execution = image.backend.try_execute_keccak_observed_with_ports(
        &image.program,
        TraceInputs::new(public, advice, Vec::new(), image.memory),
        |row, cycle, _| {
            if row >= cap {
                return Err(
                    TraceError::Backend("node refusal exceeds the CPU node row cap").into(),
                );
            }
            if let RamAccess::Write(write) = cycle.ram_access() {
                if write.address == marker_address {
                    guest_phase = Phase::from_marker(write.post_value);
                }
            }
            Ok(())
        },
        |_| {},
    )?;
    let actual = execution
        .device
        .outputs
        .first_chunk()
        .copied()
        .map(u64::from_le_bytes);
    if execution.device.panic
        || status == 0
        || status == OUTER_SUCCESS
        || actual != Some(status)
        || oversized && guest_phase != Some(Phase::Setup)
    {
        return Err(format!(
            "{case} for chunk {index}: guest status {actual:?} at {guest_phase:?}, expected refusal {status}",
        ).into());
    }
    println!(
        "{}",
        json!({"chunk": index, "case": case, "rejected": true,
            "native_status": status, "native_phase": format!("{native_phase:?}"),
            "guest_status": actual, "guest_phase": format!("{guest_phase:?}")})
    );
    Ok(())
}
