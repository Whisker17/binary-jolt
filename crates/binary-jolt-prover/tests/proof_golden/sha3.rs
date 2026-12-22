//! The SHA3 Single proof-format pins and program modes for the proof corpus.
use super::fixtures::Golden;
use binary_jolt_verifier::{format::FORMAT_EPOCH, program::ProgramMode};

pub(super) const INPUT_LOOP_WHIR: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "62a0a199529ad6c11cc97c1589c152d0b6aa6ea9c78dfd0c665b40119fe8da85",
    sections: None,
};

pub(super) const INPUT_LOOP_TRANSPARENT: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "64a0c557d5658b25e2a3a7c49db8f4ffa3ced09199404b20f16d6ac66ee85442",
    sections: None,
};

pub(super) const RECURSION_WHIR: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "d1658533c193ee69607dc207705090b859e07aa775e1a0a4b16598e105d4523e",
    sections: None,
};

pub(super) const RECURSION_TRANSPARENT: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "e3ccf6a3a2183c123fbf2c0cd9a39149b0462387d91e0b1a752d195df6da0c83",
    sections: None,
};

pub(super) const LARGE_LOOP_WHIR: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "efef05bf4a853de13ecada5fda14959f13f1ea23fd065668b7ef356772a519e5",
    sections: None,
};

pub(super) const LARGE_LOOP_TRANSPARENT: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "bee631ee88b64be13d954e129c84ffb99ccf097d07c3e5ce81b8d9cdaeef3673",
    sections: None,
};

// The bytegate rewind restores FORMAT_EPOCH to select the corresponding proof.
const EPOCH_3_INPUT_LOOP_WHIR_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "e949453635870e73248bffa474a670035abe1fb0285369723dd356b92706de61",
    sections: Some(&[
        ("header", "cba07415407a5e6b"),
        ("bits_commitment", "ff1601c2cae4b036"),
        ("front_end_nonces", "a472a542ab69bd33"),
        ("spartan.outer", "97140b474cd1da5d"),
        ("router.slots", "e15c37de9de6cda5"),
        ("router.cycles", "36e575fbf12bbb9f"),
        ("memory.read", "d23a72b6aa9360fb"),
        ("memory.value", "4542ab444362d4a8"),
        ("memory.bytecode", "744e7e5fcf6b4391"),
        ("reduce.cycles", "5565ca07546c7d11"),
        ("opening", "8c3d1dd7ac53727f"),
    ]),
};

const EPOCH_4_INPUT_LOOP_WHIR_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "abd44f2ad28c57447002fc93446ea4b81a9e74eb3ee9f94b4089d480e9b534a9",
    sections: Some(&[
        ("header", "ca455cd2094f10e7"),
        ("bits_commitment", "ff1601c2cae4b036"),
        ("front_end_nonces", "8ea01f3b404ca4fb"),
        ("spartan.outer", "a54c461ad5444d9a"),
        ("router.slots", "fd80e9081fa77988"),
        ("router.cycles", "3859645150160f21"),
        ("memory.read", "26c17440fd6195b1"),
        ("memory.value", "598adf0fa5f0e55b"),
        ("memory.bytecode", "0cb37f392a148c0b"),
        ("reduce.cycles", "95420eb493176898"),
        ("opening", "a765aef041032300"),
    ]),
};

const EPOCH_5_INPUT_LOOP_WHIR_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "0159c3b085ea95295fc5aedc8f394eba59efef29ebf892a9a24abb4165a30cfe",
    sections: Some(&[
        ("proof.header", "725d61b33bedeade"),
        ("trace.commitment", "086a8393b7ef94be"),
        ("spartan.f2", "f0a0278e4372459c"),
        ("spartan.outer", "2028756409de5648"),
        ("router.slots", "bc4c32a9eace5a64"),
        ("router.cycles", "7e67987cf026fb98"),
        ("memory.read.phase", "280263b8515b99c4"),
        ("memory.read", "00fb0b629631babb"),
        ("memory.value", "2902711336091a00"),
        ("memory.bytecode", "a367e1167c0c674a"),
        ("reduce.cycles", "535063c81e08173e"),
        ("grind", "384b68fc9073f838"),
        ("computed", "f73457d65079007c"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "ead5732a55d49f6b"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "129fe356da76779b"),
        ("grind", "7c9fa136d4413fa6"),
        ("computed", "4e2c25354dc8ef4e"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "30116c4ea9547885"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "12bcdce018f6f3ed"),
        ("whir.leaves", "71b4ee623caaee57"),
        ("computed", "07d286d4106793ee"),
        ("grind", "d86e8112f3c4c444"),
        ("computed", "9594b73c6c61138c"),
        ("grind", "7c9fa136d4413fa6"),
        ("computed", "4bf9406339a64b52"),
        ("grind", "f0a0278e4372459c"),
    ]),
};

const EPOCH_1_INPUT_LOOP_WHIR_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "d85126836707762aece882c55434f8367f2fe5f0f33b1e598a5d14596d970a5e",
    sections: Some(&[
        ("proof.header", "fd8f3b2f4090f2a3"),
        ("trace.commitment", "086a8393b7ef94be"),
        ("spartan.f2", "35e3a6176b50da27"),
        ("spartan.outer", "033b3a05179f1f9e"),
        ("router.slots", "ca2f879d8e71fa13"),
        ("router.cycles", "4b6637bf904db359"),
        ("memory.read.phase", "ed049108bc18f2c6"),
        ("memory.read", "742ff44f691ed106"),
        ("memory.value", "0c1ab252e2f45d2b"),
        ("memory.bytecode", "675c7f2dffbe023d"),
        ("reduce.cycles", "e09b0992e2752c77"),
        ("grind", "370079ca52de8de3"),
        ("computed", "a747196865e1119e"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "70f3a2abc51458e8"),
        ("grind", "d86e8112f3c4c444"),
        ("computed", "2cd3bb31c53b6c0a"),
        ("grind", "f13ee6ed54ea2aae"),
        ("computed", "be68595370845cb7"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "0a5c3e35ae87688f"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "e5caec8a52a00203"),
        ("whir.leaves", "71b4ee623caaee57"),
        ("computed", "a5d9306c537f219e"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "7e10852888fb5542"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "cf5e114f93d70980"),
        ("grind", "35e3a6176b50da27"),
    ]),
};

pub(super) const INPUT_LOOP_WHIR_PUBLIC: Golden = match FORMAT_EPOCH {
    1 => EPOCH_1_INPUT_LOOP_WHIR_PUBLIC,
    3 => EPOCH_3_INPUT_LOOP_WHIR_PUBLIC,
    4 => EPOCH_4_INPUT_LOOP_WHIR_PUBLIC,
    _ => EPOCH_5_INPUT_LOOP_WHIR_PUBLIC,
};

pub(super) const INPUT_LOOP_TRANSPARENT_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "945967871071c934dc4f7dd6ec421a458f2edd597092cc473a146b86a4fc1d49",
    sections: None,
};
