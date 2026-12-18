use super::*;
use crate::{
    asm,
    continuation_export::{chunk_directory, Index, INDEX},
    continuation_fixture::{
        generate, generate_chunks, generate_two_mul, recursive_child, RangeError,
    },
};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::admission::descriptor::RegistrationDescriptor;
use common::jolt_device::MemoryConfig;
use std::{env, path::PathBuf, process};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn fixture_key(row: &RegistrationDescriptor) -> NodeResult<Vec<u8>> {
    let elf = build_elf64(
        &[asm::addi(0, 0, 0), asm::jolt_success()],
        &[],
        StrtabOrder::GnuLd,
    );
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let (preprocessing, _) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        MemoryConfig::default(),
        DecodeMode::Strict,
        (),
        false,
        row.fields().configuration,
        &admission,
    )?;
    Ok(preprocessing
        .key()
        .ok_or("missing committed fixture key")?
        .to_bytes())
}

/// A fixture in a directory removed on drop.
struct Export(PathBuf);

impl Export {
    fn new(name: &str) -> Self {
        let path = env::temp_dir().join(format!("{name}-{}", process::id()));
        let _ = fs::remove_dir_all(&path);
        Self(path)
    }

    fn generate(name: &str) -> Self {
        let export = Self::new(name);
        generate_chunks(&export.0, 4).unwrap();
        export
    }

    fn chunk(&self, index: usize) -> PathBuf {
        self.0.join(chunk_directory(index))
    }
}

impl Drop for Export {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn refusal(export: &Path, range: Range<usize>) -> RangeError {
    let error = read_requests(export, range).unwrap_err();
    let Ok(refusal) = error.downcast::<RangeError>() else {
        panic!("expected a range refusal");
    };
    *refusal
}

#[test]
fn export_groups_absolute_ranges_and_joins_adjacent_receipts() {
    let export = Export::generate("chunk-export-ranges");
    let index: Index = serde_json::from_slice(&fs::read(export.0.join(INDEX)).unwrap()).unwrap();
    let indices = index
        .chunks
        .iter()
        .map(|entry| entry.index)
        .collect::<Vec<_>>();
    assert_eq!(indices, [0, 1, 2, 3]);
    assert!((index.first, index.last) == (0, 3) && matches!(index.middle, Some(1 | 2)));
    for (alias, chunk) in [("first", 0), ("last", 3)] {
        assert_eq!(
            fs::read(export.0.join(alias).join("accepted.bin")).unwrap(),
            fs::read(export.chunk(chunk).join("accepted.bin")).unwrap()
        );
    }

    let (_, group) = verify_range(&export.0, 2..4, &[]).unwrap();
    let receipt = group.receipt();
    let [(context, request)] = &read_requests(&export.0, 2..3).unwrap()[..] else {
        panic!("expected one request");
    };
    let incoming = Request::parse(request, context).unwrap().incoming.unwrap();
    assert_eq!((receipt.start, receipt.end), (2, 4));
    assert_eq!(
        receipt.left,
        Port::Interior(Box::new(predecessor_port(&incoming)))
    );
    assert!(matches!(receipt.right, Port::Completion { .. }));
    check_export_range(&export.0, 2..4).unwrap();
    check_export_range(&export.0, 1..3).unwrap();
}

// keep: (a) the two adjacent MUL chunks of the small-child corpus fit one Node
#[test]
fn node_joins_two_mul_pair() {
    let export = Export::new("aggregate-two-mul");
    generate_two_mul(&export.0).unwrap();
    let row = node_descriptor().unwrap();
    assert_eq!(row.fields().configuration.mask(), 63);
    let requests = read_requests(&export.0, 0..2).unwrap();
    let base = aggregator::verify_base(&requests[0].1, [0; 32], POLICY, |_| {}).unwrap();
    let children = [0, 1].map(|i| AdviceChild::Base(&requests[i].1));
    let advice = aggregator::encode_advice(&children, POLICY).unwrap();
    let public = NodePublicInput {
        context: &base.receipt().context,
        advice_bytes: advice.len() as u64,
    };
    let verified =
        aggregator::verify(&public.to_bytes().unwrap(), &advice, POLICY, |_| {}).unwrap();
    assert_eq!((verified.receipt().start, verified.receipt().end), (0, 2));
}

#[test]
fn aggregator_accepts_admitted_m_only_chunk_and_rejects_corrupted_proof() {
    let export = Export::new("aggregate-m-only");
    generate(&export.0).unwrap();
    let row = node_descriptor().unwrap();
    let key = export.0.join("node-key.bin");
    fs::write(&key, fixture_key(&row).unwrap()).unwrap();
    let node_key = node_digest(&key).unwrap();
    let [(chunk_context, request)] = &read_requests(&export.0, 0..1).unwrap()[..] else {
        panic!("expected chunk zero");
    };
    let chunk = aggregator::verify_base(request, node_key, POLICY, |_| {}).unwrap();
    let context = &chunk.receipt().context;
    let verify = |advice: &[u8]| {
        let public = NodePublicInput {
            context,
            advice_bytes: advice.len() as u64,
        }
        .to_bytes()
        .unwrap();
        aggregator::verify(&public, advice, POLICY, |_| {})
    };
    let advice = aggregator::encode_advice(&[AdviceChild::Base(request)], POLICY).unwrap();
    let verified = verify(&advice).unwrap();
    assert_eq!((verified.receipt().start, verified.receipt().end), (0, 1));
    assert_eq!(&verified.receipt().context, context);

    let parsed = Request::parse(request, chunk_context).unwrap();
    assert!(parsed.configuration().m() && !parsed.configuration().xbigint());
    let mut corrupted = request.clone();
    corrupted[parsed.proof_offset() + parsed.proof.len() / 2] ^= 1;
    let _parsed = Request::parse(&corrupted, chunk_context).unwrap();
    let [network, produced] = aggregator::encode_both(&[AdviceChild::Base(&corrupted)], POLICY);
    assert!(network.is_err());
    assert!(verify(&produced.unwrap()).is_err());
}

// keep: (e) network advice packing refuses a recursive child whose proof is wrong
#[test]
fn aggregator_packs_fresh_base_and_recursive_children_and_checks_their_proofs() {
    let export = Export::new("aggregate-recursive");
    generate(&export.0).unwrap();
    let (_, base) = read_requests(&export.0, 0..1)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let recursive = recursive_child().unwrap();
    let chunks = [AdviceChild::Base(base.as_slice())];
    let nodes = [
        AdviceChild::Recursive(recursive.as_slice()),
        AdviceChild::Recursive(recursive.as_slice()),
    ];
    for children in [&chunks[..], &nodes[..]] {
        let [network, produced] = aggregator::encode_both(children, POLICY);
        assert!(network.is_ok());
        assert_eq!(network, produced);
    }

    let row = node_descriptor().unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let proof = Child::parse(&recursive)
        .unwrap()
        .with_node_using(
            &admission,
            |pp| pp,
            |node| {
                let start = node.proof.as_ptr().addr() - recursive.as_ptr().addr();
                Ok(start..start + node.proof.len())
            },
        )
        .unwrap();
    let mut corrupted = recursive.clone();
    corrupted[proof.start + proof.len() / 2] ^= 1;
    let [network, produced] = aggregator::encode_both(
        &[
            AdviceChild::Recursive(recursive.as_slice()),
            AdviceChild::Recursive(corrupted.as_slice()),
        ],
        POLICY,
    );
    assert!(produced.is_ok() && network.is_err());
}

#[test]
fn range_loader_refuses_empty_past_end_and_misplaced_chunks() {
    let export = Export::generate("chunk-export-refusals");
    assert_eq!(refusal(&export.0, 2..2), RangeError::Empty(2..2));
    assert_eq!(
        refusal(&export.0, 3..5),
        RangeError::PastEnd { end: 5, chunks: 4 }
    );
    let path = export.chunk(1).join("accepted.bin");
    let context_path = export.chunk(1).join("context.bin");
    let request = fs::read(&path).unwrap();
    let context = fs::read(&context_path).unwrap();
    let parsed = Request::parse(&request, &context).unwrap();
    let block = parsed.statement.continuation.as_ref().unwrap();
    let seam = [block.t_c().unwrap(), block.pc_out().unwrap()].map(u64::to_le_bytes);
    let at = context
        .windows(16)
        .position(|window| window == seam.as_flattened())
        .unwrap();
    let mut oversized = context.clone();
    oversized[at..at + 8].copy_from_slice(&((1_u64 << 31) + 1).to_le_bytes());
    fs::write(&path, parsed.replace_context(&oversized).unwrap()).unwrap();
    fs::write(&context_path, oversized).unwrap();
    assert!(read_requests(&export.0, 0..4)
        .unwrap_err()
        .to_string()
        .ends_with(" (71)"));
    fs::write(path, request).unwrap();
    fs::write(context_path, context).unwrap();
    fs::rename(export.chunk(2), export.0.join("swap")).unwrap();
    fs::rename(export.chunk(3), export.chunk(2)).unwrap();
    fs::rename(export.0.join("swap"), export.chunk(3)).unwrap();
    assert_eq!(
        refusal(&export.0, 1..3),
        RangeError::Misplaced {
            index: 2,
            held: Some(3),
            count: 4
        }
    );
}
