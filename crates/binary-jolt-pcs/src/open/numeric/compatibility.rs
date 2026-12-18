#![expect(
    clippy::unwrap_used,
    reason = "wire fixtures require valid registered schedules"
)]
use crate::backend::PcsExecutionError;
use crate::commit::commit_with_parameters;
use crate::open::open;
use crate::opening_search::{GrindSite, OpeningSearch};
use binary_jolt_transcript::{PreparedPow, ScriptedLaneInspection};
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry, BitsOpening, BitsWire};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::error::WhirError;
use binary_jolt_verifier::whir::params::{LevelKind, ParameterSet, Schedule, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Zero, F128};
use jolt_transcript::{FieldTranscript, TranscriptEvent};
use sha3::{Digest, Sha3_256};
use std::convert::Infallible;
use std::fmt::Write;
use std::sync::Arc;

// keep: (b) terminal advice nonce fallback preserves bytes
#[test]
fn terminal_opening_with_positions_search_matches_open_bytes_and_transcript() {
    struct FixtureSearch;

    impl OpeningSearch for FixtureSearch {
        type Error = Infallible;

        fn validate(&self, _: GrindSite) -> Result<(), PcsExecutionError<Self::Error>> {
            Ok(())
        }

        fn search(
            &mut self,
            site: GrindSite,
            snapshot: &PreparedPow,
        ) -> Result<Option<u32>, PcsExecutionError<Self::Error>> {
            Ok(snapshot
                .search(u32::from(site.bits.get()))
                .unwrap()
                .map(|nonce| u32::try_from(nonce).unwrap()))
        }
    }

    let geometry = BitsGeometry { log_rows: 8 };
    let parameters = ParameterSet::new(3).unwrap();
    let mode = TraceOpening::Public;
    let rows = Arc::from(vec![[0; 4]; 1 << geometry.log_rows]);
    let request = BitsOpening {
        geometry,
        row_point: &[F128::zero(); 8],
        column_point: &[F128::zero(); 8],
        columns: &[F128::zero(); 256],
    };
    let mut cpu = recorded_fixture(b"terminal-opening-positions");
    let mut supplied = cpu.fork();
    let (_, state) = commit_with_parameters(geometry, parameters, mode, &rows, &mut cpu).unwrap();
    let (_, search_state) =
        commit_with_parameters(geometry, parameters, mode, &rows, &mut supplied).unwrap();
    let proof = open(state, &request, &mut cpu).unwrap();
    let with_search = search_state
        .open_with_positions_search(&request, &mut supplied, &mut FixtureSearch)
        .unwrap();
    let mut expected = Vec::new();
    let mut actual = Vec::new();
    proof.write_for(&mut expected, mode);
    with_search.write_for(&mut actual, mode);
    assert_ne!(expected, [] as [u8; 0]);
    assert_eq!(actual, expected);
    assert_eq!(supplied.state(), cpu.state());
}

fn fingerprints(log_rows: usize, id: u8) -> Result<([u8; 32], [u8; 32]), WhirError> {
    let geometry = BitsGeometry { log_rows };
    let parameters = ParameterSet::new(id)?;
    let rows: Arc<[[u64; 4]]> = (0..1usize << log_rows)
        .map(|row| {
            std::array::from_fn(|column| {
                (row as u64)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .rotate_left((column * 13) as u32)
                    ^ (column as u64).wrapping_mul(0xd6e8_feb8_6659_fd93)
            })
        })
        .collect::<Vec<_>>()
        .into();
    let initial = recorded_fixture(b"g4-cpu-wire-v1");
    let mut transcript = initial.fork();
    let (commitment, state) = commit_with_parameters(
        geometry,
        parameters,
        TraceOpening::Public,
        &rows,
        &mut transcript,
    )?;
    let row_point = (0..log_rows)
        .map(|_| transcript.challenge().unwrap())
        .collect::<Vec<_>>();
    let column_point = (0..8)
        .map(|_| transcript.challenge().unwrap())
        .collect::<Vec<_>>();
    let row_weights = equality_table(&row_point).unwrap();
    let mut columns = vec![F128::zero(); 256];
    for (row, weight) in rows.iter().zip(row_weights) {
        for (column, sum) in columns.iter_mut().enumerate() {
            if row[column / 64] >> (column % 64) & 1 != 0 {
                *sum += weight;
            }
        }
    }
    let opening = BitsOpening {
        geometry,
        row_point: &row_point,
        column_point: &column_point,
        columns: &columns,
    };
    let proof = open(state, &opening, &mut transcript)?;
    let mut verifier = initial.fork();
    let state = WhirBits::verify_commit(
        &(),
        HashSuite::Sha3_256,
        geometry,
        TraceOpening::Public,
        &commitment,
        &mut verifier,
    )?;
    for _ in 0..log_rows + 8 {
        let _ = verifier.challenge().unwrap();
    }
    WhirBits::verify_opening(&(), state, &opening, &proof, &mut verifier)?;
    assert_eq!(transcript.events(), verifier.events());
    let mut wire = Vec::new();
    commitment.write(&mut wire);
    proof.write(&mut wire);
    let mut events = Sha3_256::new();
    for event in transcript.events() {
        match event {
            TranscriptEvent::Absorb(bytes) => {
                events.update([0]);
                events.update((bytes.len() as u64).to_le_bytes());
                events.update(bytes);
            }
            TranscriptEvent::Squeeze(bytes) => {
                events.update([1]);
                events.update((*bytes as u64).to_le_bytes());
            }
            TranscriptEvent::Challenges(values) => {
                events.update([2]);
                events.update((values.len() as u64).to_le_bytes());
                for value in values {
                    events.update(value.to_raw().to_le_bytes());
                }
            }
        }
    }
    Ok((Sha3_256::digest(wire).into(), events.finalize().into()))
}

const EPOCH_5: &[(usize, u8, &str, &str)] = &[
    (
        6,
        1,
        "d79ab27960589ff3e37ee619c15c3afc60d8d8cd6b08399960a1db0b697178b8",
        "cf6a33f66ff6c844f26cc74542b4d55be1f6a7f6f8426d15e74ffdd64d753418",
    ),
    (
        6,
        2,
        "4522c9061e1af0c253f26b671bb427791ae7195697b24b80277ec3269b3a432f",
        "268b16e7fac1f2e6d1c05c9e925810ed4c1536f9a6c4cb53a71f3a82f250d1f4",
    ),
    (
        6,
        3,
        "82632f5248292362a8b94887acb66e545ce1287ef2c41e11dbf25385f32c7f49",
        "12ef0e8ef5a21857519c9b9ccefa39e94b8ed53dd58bd5a27f6aef022dd4a366",
    ),
    (
        6,
        4,
        "0ff3c890ffc64ad35fb2e46acb1ce828c0f414b0f98f48766991a00b13f7d577",
        "473491168627f15a322793fa14a2b4a3ac479960f9effee6e0a891710210b3cf",
    ),
    (
        6,
        5,
        "9ff33293a52990a50081b078f7c67710760de249b4c9bfc18b3f094f4617f208",
        "cf6a33f66ff6c844f26cc74542b4d55be1f6a7f6f8426d15e74ffdd64d753418",
    ),
    (
        6,
        6,
        "56b6e9e286f3de8f59f33530e693a7bb8eeb25e15b3b450a01dc98ff313e92fe",
        "268b16e7fac1f2e6d1c05c9e925810ed4c1536f9a6c4cb53a71f3a82f250d1f4",
    ),
    (
        6,
        7,
        "51f0576828b0a9e3fc5048812bf377cb02ec6005825ee5bc75ffcd92f00da38b",
        "b260e5dd21a30500eef117a897aa68f9f402084c9c7d6621ceefd011eb79adf9",
    ),
    (
        6,
        8,
        "e629c16ba6a92e462d53bf1cbe8d922e3f8213b74c7e929a9dbba64d778314e0",
        "1cb78ece111a1460c25236ff8d1856a70a31169683ba6dc9520e1e4e77fa77d5",
    ),
    (
        6,
        9,
        "7f32e9bc68000af79a6938e73bc2004a9d57dab59a204679a070f49b1a278998",
        "858c061bfbb2c53933e54d34e4131ccfdbe33c2c454ea65a8b22512eaa13caad",
    ),
    (
        6,
        10,
        "b73c3b1ce45caf341e104f80d65d37ca1e364394e484a9f3ab11336476e66ccb",
        "df34fa3f4b47ce188b0726bbc73d63ffdacc08cdb432d34b8c40622bd7dfdf50",
    ),
    (
        1,
        1,
        "e421492d07f0c33a0f56bcf0cdfbd116a9b14b4306b9b5d8a968b5b88f5f1fa2",
        "db999c52c05b749b1a023c8881c8c9c1526dcf256d253f72bfac0f6b53455be2",
    ),
    (
        1,
        2,
        "fb7487a7f09d0d9f44a044278200c1422198d7c87a1ae012e1a244b97d01a0c6",
        "2f40a180fd7f740c8fe1311dbc799e7f3cc2ec55e09984ebf09933d0552b2c7c",
    ),
    (
        1,
        3,
        "f2b5124b98eb4b324efa3ee7771fff62b54163939c1d1562d7a1fe2404e08138",
        "7fb09f36928b796e1ca67757dd59fed4321a4e5117261cada604142c75caf3f6",
    ),
    (
        1,
        4,
        "bde732be311b28e72d19fd8eda356fd71033859ed10c9e2fc4f2e9fa53aff0df",
        "71ede21e70ed40b472fb8f9d1fe98b8e00f526ed9fc8e24d23cb149fd45152ee",
    ),
    (
        1,
        5,
        "be61d7a487bbb549c2cfd0162ad81c86ce389231425b574f058d14d149914ac8",
        "db999c52c05b749b1a023c8881c8c9c1526dcf256d253f72bfac0f6b53455be2",
    ),
    (
        1,
        6,
        "11be970e4e9329d25fedbbda380704f67e049dccf113f43e6c64dbdf84016627",
        "2f40a180fd7f740c8fe1311dbc799e7f3cc2ec55e09984ebf09933d0552b2c7c",
    ),
    (
        1,
        7,
        "bd794bf6ede4edfd772ea0644621f239e84cb23075fb834437bd3d07a540925e",
        "f1bfc7030490ec1336e9683f596cedafa3cbd7fd26d6c108360d7febed99e85c",
    ),
    (
        2,
        7,
        "c79ef6bcc02d8fd34ee0d8d8617cac1ed952f695ba02e8f938f3a446ff33ebd9",
        "1374694019f29dcc422e14464f05a553655b3eee6905b8146129250a533b570f",
    ),
    (
        2,
        8,
        "97aca3a5bc326c9a15aa9119492d1f7588ce0dbd0e5c3209e5ca8f8fc9cd2c96",
        "3e25f13f53679d350a4e65312a1e9d4c02d4c9ea35b0c6354ccb786c62529d29",
    ),
    (
        2,
        9,
        "6e635b9e66e337b045f003bcf2b34e15be314b453697ed815b42f93ece4cc628",
        "0b19561c58aa93f87a0e19c5d361293787866a3c71aad24688a8c242abfd5bfd",
    ),
    (
        2,
        10,
        "7c2ee8643fd946e6d12091e19a8cb4498d93d7b043c2573807cbbb23d7a6c51b",
        "97843d4cff81c296a7880834c2a24aea3f734cec94d9377ed5e6bcf9d6a21fe1",
    ),
    (
        12,
        7,
        "28c43cb04a6ab9a61d42022f21d58745f18bef6097ec6074560fbf98116cdd15",
        "dbf9826d0e033f8d27dab69e4cbdddf5ea659af178d33d3f14b9949785b2d57f",
    ),
    (
        12,
        8,
        "5636e0c2e61a3b2072a56853e3e51fb974d8353ebf9d788ff9520ff16e7f6145",
        "1fb91cef648289705046696265666b9897e3ea0e2ee5930e1328d7648950b882",
    ),
    (
        12,
        9,
        "f12d1f177af1bdb55188b2b689bbf65cd3790bce47484fb5958f931575af977b",
        "f133eeba2b9cd4482b007cb03bb4199316d014b42eb672c3d686050d286e4151",
    ),
    (
        12,
        10,
        "627a5f7b362f94cd0dc745c472c3dddaa33c5ad1f50229f49fecbee153eb2dc6",
        "7222dbd471f79891c922b3c4ad7b643d1bed5eb342b75774528cf44970437576",
    ),
    (
        15,
        1,
        "a756999115c28a73d87e8dcd6316074fd7c28016e1d639fda9e037a1092441cb",
        "d6ed73337363a290f6c09e3be59a996874748f86c113362920ce1a5e4d89caba",
    ),
    (
        16,
        5,
        "a83b9c27d90f68d1be7dee9faad1d955cda1a3ad37a84fa41f2b87fe0c5518ea",
        "87fd1f6e2670a336eb5c614e7244ba6227a8e91a1911e9ce4c88dcafa1b7a442",
    ),
    (
        16,
        10,
        "3ef28a545d38d359e03f0bd4ed02309ed8e574a17dfcbc77633ecb7d64d71e18",
        "df4150211560443fc893982aad211560cd3962b24dd41cd12aceb177da3228e9",
    ),
];

fn hex(digest: [u8; 32]) -> String {
    let mut text = String::with_capacity(64);
    for byte in digest {
        write!(&mut text, "{byte:02x}").unwrap();
    }
    text
}

// keep: (d) CPU proof wire and transcript fingerprints
#[test]
fn cpu_opening_wire_and_transcript_match_base_schedules() {
    for &(log_rows, id, expected_wire, expected_transcript) in EPOCH_5 {
        let (wire, transcript) = fingerprints(log_rows, id).unwrap();
        assert_eq!(
            hex(wire),
            expected_wire,
            "wire at log_rows={log_rows}, id={id}"
        );
        assert_eq!(
            hex(transcript),
            expected_transcript,
            "transcript at log_rows={log_rows}, id={id}"
        );
    }
}

// keep: (b) zero-fold Johnson rejected valid samples
#[test]
fn two_row_johnson_commit_samples_now_open_and_verify() {
    for id in 8..=10 {
        let geometry = BitsGeometry { log_rows: 1 };
        let schedule = Schedule::public_trace(geometry, ParameterSet::new(id).unwrap()).unwrap();
        assert_eq!(schedule.levels()[0].kind, LevelKind::Johnson);
        assert_eq!(schedule.levels()[0].k, 0);
        assert_eq!(schedule.commit_samples(), 2);
        // The base returned InvalidSchedule here. The shared zero-fold driver
        // now includes the commit samples and completes an accepted opening.
        let _ = fingerprints(1, id).unwrap();
    }
}
