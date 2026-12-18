use super::*;

mod tamper_matrix {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/tamper_matrix.rs"
    ));
}
use tamper_matrix::{Subject, Tamper};

#[test]
fn fake_resident_whole_proof_rejects_root_sample_and_split_tampering() {
    let (_, device) = fake_device(BUDGET);
    let configuration = RESIDENT_CONFIGURATION;
    let row = rows::fixture(configuration, 1).unwrap();
    let admission =
        RegistrationAdmission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let input = fixture::prepare_elf_padded_with_scheme::<WhirBits>(
        &program(Case::Recursive, -22),
        configuration,
        ProgramMode::Public,
        &[],
        (),
        None,
        &admission,
    );
    let ((proof, _, _), mut logs) = crate::prover::wire_log::capture(|| {
        resident_proof(&device, &input, ResidentProofCase::Success, BUDGET).unwrap()
    });
    let subject = Subject::new(
        input.preprocessing.verifier(),
        &input.statement,
        proof,
        logs.pop().unwrap(),
    );
    for case in Tamper::ALL {
        assert_eq!(subject.check(case), case != Tamper::StaticLeaf, "{case:?}");
    }
}
