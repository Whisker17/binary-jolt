use super::*;
use binary_jolt_verifier::{
    advice::AdviceRegion,
    commitment::{BitsWire, StaticGeometry},
    format::{ProofKind, FORMAT_EPOCH, PREFIX_BYTES},
    join::{
        group::{IntervalReceipt, Port},
        union::encode_output,
    },
    key::{FamilyEntry, ProgramMetadata, StaticProfile},
    whir::{params::ParameterSet, wire::WhirCommitment},
};
use jolt_field::{Zero, F128};

const KEY_BYTES: usize = 174;

fn frame(kind: NodeKind, key: &[u8], proof: &[u8]) -> Vec<u8> {
    encode_child(key, &statement(kind, 0), proof).unwrap()
}

fn statement(kind: NodeKind, advice_capacity: u64) -> Statement {
    let receipt = IntervalReceipt {
        context: vec![7; 5],
        start: 0,
        end: 1,
        kind,
        left: Port::Genesis {
            entry_pc: 0x8000_0000,
        },
        right: Port::Completion {
            final_pc: 0x8000_0004,
        },
    };
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 64,
        max_output_size: 4096,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: advice_capacity,
        stack_size: 0,
        heap_size: 0,
        program_size: Some(0),
    })
    .unwrap();
    Statement {
        continuation: None,
        device: JoltDevice {
            inputs: vec![3; 13],
            outputs: encode_output(&receipt).unwrap(),
            trusted_advice: Vec::new(),
            untrusted_advice: Vec::new(),
            panic: false,
            memory_layout,
        },
    }
}

fn advised_prefix(statement: &Statement, digest: &[u8], opening: &[u8]) -> Vec<u8> {
    let mut native = digest.to_vec();
    native.push(20);
    let mut bytes = Vec::new();
    ProofKind::Advised.write(&mut bytes);
    bytes.extend(1_u32.to_le_bytes());
    bytes.extend([3; 32]);
    let region = AdviceRegion::new(&statement.device.memory_layout, 1).unwrap();
    let parameters = region.parameters().unwrap();
    bytes.extend(region.byte_length().to_le_bytes());
    WhirCommitment {
        parameters,
        root: [4; 32],
        samples: vec![F128::zero(); region.schedule().unwrap().commit_samples()],
    }
    .write(&mut bytes);
    for length in [native.len(), 1, opening.len()] {
        bytes.extend(u32::try_from(length).unwrap().to_le_bytes());
    }
    bytes.extend(native);
    bytes.push(0);
    bytes.extend(opening);
    bytes
}

// keep: (e) the union refuses a child whose execution exceeds the trace cap
#[test]
fn child_parse_refuses_an_exponent_above_the_cap() {
    let row = rows::advice_fixture(CONFIGURATION).unwrap();
    let statement = statement(NodeKind::Group, 32);
    let key = fixture_key(&row);
    let mut proof = advised_prefix(&statement, &row.digest().0, &[0]);
    let parse = |proof: &[u8]| {
        let bytes = encode_child(&key, &statement, proof).unwrap();
        Child::parse(&bytes)?.with_node(|_| Ok(()))
    };
    assert_eq!(parse(&proof), Ok(()));
    let log_t = proof.len() - 3;
    assert_eq!(proof[log_t], 20);
    proof[log_t] = u8::try_from(row.fields().sizes.trace_bits.ilog2() + 1).unwrap();
    assert_eq!(parse(&proof), Err(ADMISSION));
    proof[log_t] = 32;
    assert_eq!(parse(&proof), Err(FRAME));
}

// keep: (b) an oversized Node input is rejected using its length before reading its payload
#[test]
fn child_parse_refuses_oversized_node_input_without_a_payload() {
    let mut statement = statement(NodeKind::Upper, 0);
    let oversized = MAX_NODE_PUBLIC_INPUT_BYTES + 1;
    statement.device.memory_layout.max_input_size = oversized as u64;
    statement
        .device
        .inputs
        .resize(MAX_NODE_PUBLIC_INPUT_BYTES, 0);
    let frame = encode_child(&[], &statement, &[]).unwrap();
    assert!(Child::read_frame(&frame).is_ok());

    statement.device.inputs.push(0);
    let mut frame = encode_child(&[], &statement, &[]).unwrap();
    assert_eq!(Child::read_frame(&frame).err(), Some(FRAME));

    frame.truncate(10 * size_of::<u64>());
    assert_eq!(Child::read_frame(&frame).err(), Some(FRAME));
}

#[test]
fn written_frames_parse_with_every_blob_word_aligned() {
    let child = frame(NodeKind::Group, &[5; KEY_BYTES], &[9; 5]);
    let stream = encode_stream(&[&child, &child]).unwrap();
    let mut reader = List::read(&stream, 0, MAX_NODE_CHILDREN, ADVICE_CAPACITY).unwrap();
    assert_eq!(reader.remaining(), 2);
    for index in 0..2 {
        let (at, frame) = reader.item().unwrap();
        assert_eq!(at, 24 + index * child.len());
        assert_eq!(frame, child);
        assert!((frame.as_ptr().addr() - stream.as_ptr().addr()).is_multiple_of(8));
        let mut fields = Reader::new(frame);
        assert_eq!(fields.word().unwrap(), NodeKind::Group as u64);
        let key = padded_blob(&mut fields).unwrap();
        for _ in 0..7 {
            let _ = fields.word().unwrap();
        }
        let blobs = [
            key,
            padded_blob(&mut fields).unwrap(),
            padded_blob(&mut fields).unwrap(),
            padded_blob(&mut fields).unwrap(),
        ];
        assert!(fields.empty());
        for blob in blobs {
            assert!((blob.as_ptr().addr() - stream.as_ptr().addr()).is_multiple_of(8));
        }
        let parsed = Child::parse(frame).unwrap();
        assert_eq!(parsed.key, &[5; KEY_BYTES]);
        assert_eq!(parsed.device.inputs, [3; 13]);
        assert_eq!(parsed.proof, &[9; 5]);
    }
    reader.finish().unwrap();
}

#[test]
fn nonzero_frame_padding_is_rejected() {
    let child = frame(NodeKind::Group, &[5; KEY_BYTES], &[9; 5]);
    let mut padded_key = child.clone();
    padded_key[16 + KEY_BYTES] = 1;
    assert_eq!(Child::parse(&padded_key).err(), Some(PADDING));
    let mut padded_proof = child.clone();
    *padded_proof.last_mut().unwrap() = 1;
    assert_eq!(Child::parse(&padded_proof).err(), Some(PADDING));

    let mut odd = child;
    odd.push(0);
    let mut stream = encode_stream(&[&odd]).unwrap();
    *stream.last_mut().unwrap() = 1;
    let mut reader = List::read(&stream, 0, MAX_NODE_CHILDREN, ADVICE_CAPACITY).unwrap();
    assert_eq!(reader.remaining(), 1);
    assert_eq!(reader.item().map_err(|_| PADDING).err(), Some(PADDING));
}

fn fixture_key(row: &RegistrationDescriptor) -> Vec<u8> {
    let metadata = ProgramMetadata {
        profile: StaticProfile::new(CONFIGURATION),
        geometry: StaticGeometry::configured(CONFIGURATION, 12, 2).unwrap(),
        pc_base: 0x8000_0000,
        entry_pc: 0x8000_0000,
        extent: 1,
        lowest_address: 0x8000_0000,
        image_start: 0,
        families: FamilyEntry::of(CONFIGURATION),
        pad_index: None,
    };
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    ProgramKey::<WhirBits>::new_descriptor(
        &(),
        row.digest(),
        [1; 32],
        metadata,
        WhirCommitment {
            parameters: ParameterSet::default(),
            root: [2; 32],
            samples: Vec::new(),
        },
        &admission,
    )
    .unwrap()
    .to_bytes()
}

fn child_admission(kind: NodeKind, row: &RegistrationDescriptor) -> Result<(), u64> {
    let statement = statement(kind, 32);
    let key = fixture_key(row);
    let proof = advised_prefix(&statement, &row.digest().0, &[0]);
    let bytes = encode_child(&key, &statement, &proof).unwrap();
    Child::parse(&bytes).unwrap().with_node(|node| {
        assert_eq!(node.preprocessing.descriptor_digest(), Some(row.digest()));
        Ok(())
    })
}

// keep: (e) the Upper loader admits its registered row and rejects the configuration's Single key
#[test]
fn canonical_upper_rejects_a_foreign_key() {
    let row = rows::advice_fixture(CONFIGURATION).unwrap();
    assert_eq!(child_admission(NodeKind::Upper, &row), Ok(()));
    let foreign = rows::fixture(CONFIGURATION, 2).unwrap();
    assert_ne!(foreign.digest(), row.digest());
    assert_eq!(child_admission(NodeKind::Upper, &foreign), Err(ADMISSION));
}

// keep: (a) the child loader admits a Group under the scoped Group row
#[test]
fn counted_group_admits_its_own_row() {
    let row = rows::advice_fixture(CONFIGURATION).unwrap();
    assert_eq!(child_admission(NodeKind::Group, &row), Ok(()));
}

// keep: (e) proof framing is checked before replaying a truncated key
#[test]
fn child_admission_checks_key_and_proof_epochs() {
    let row = rows::advice_fixture(CONFIGURATION).unwrap();
    let statement = statement(NodeKind::Upper, 32);
    let native = row.digest().0;
    let current_key = fixture_key(&row);
    let proof = advised_prefix(&statement, &native, &[0]);
    let admit = |key: &[u8], proof: &[u8]| {
        let bytes = encode_child(key, &statement, proof).unwrap();
        Child::parse(&bytes).unwrap().with_node(|_| Ok(()))
    };
    let foreign = (FORMAT_EPOCH ^ 0x0100_0000).to_le_bytes();
    let mut foreign_key = current_key.clone();
    foreign_key[4..8].copy_from_slice(&foreign);
    assert_eq!(admit(&foreign_key, &proof), Err(ADMISSION));
    let mut foreign_proof = proof;
    foreign_proof[4..8].copy_from_slice(&foreign);
    assert_eq!(admit(&current_key, &foreign_proof), Err(FRAME));

    let key_without_body = current_key.get(..PREFIX_BYTES + 32).unwrap();
    for opening in [&[0][..], &[][..]] {
        let current = advised_prefix(&statement, &native, opening);
        assert_eq!(admit(key_without_body, &current), Err(ADMISSION));
        let mut changed = native;
        changed[0] ^= 1;
        let wrong_registration = advised_prefix(&statement, &changed, opening);
        assert_eq!(admit(key_without_body, &wrong_registration), Err(FRAME));
    }
}

// keep: (e) a child frame must end after its padded proof
#[test]
fn trailing_bytes_are_rejected() {
    let mut child = frame(NodeKind::Group, &[5; KEY_BYTES], &[9; 5]);
    assert!(Child::parse(&child).is_ok());
    child.push(0);
    assert_eq!(Child::parse(&child).err(), Some(FRAME));
}
