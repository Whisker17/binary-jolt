//! The SHA3 Single proof-format pins and program modes for the proof corpus.
use super::fixtures::Golden;
use binary_jolt_verifier::{format::FORMAT_EPOCH, program::ProgramMode};

pub(super) const INPUT_LOOP_WHIR: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "73fc729d35a0089364a766842a4406a063031c11426e7305340a9a8185e1a075",
    sections: None,
};

pub(super) const INPUT_LOOP_TRANSPARENT: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "ecd7bdef049655b3ffd601d168fe523311a121643b4e66c905d04b5c61786fd8",
    sections: None,
};

pub(super) const RECURSION_WHIR: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "2d8a64f51cb2baf0dc317b0c0ed8ed4d3e4a6458943a5b7feaa70402007f2809",
    sections: None,
};

pub(super) const RECURSION_TRANSPARENT: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "364b458287f182c3d117a097e86397d34d8f037cb8adc2ebb76bc633ffaf56d5",
    sections: None,
};

pub(super) const LARGE_LOOP_WHIR: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "122bc5189f8cca8fa2ad5f202bfb97edd8841dadfd53f0691f300afcf50d98e8",
    sections: None,
};

pub(super) const LARGE_LOOP_TRANSPARENT: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "f3c7c6215680b886a3e8c9b907202e3b89e1a06e849ee7a9b7bf34d155acf8cf",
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
    proof: "c2fc25caef51ad273a4d2d7e48a7e0215235c76510f03d5efd7719ed345a9971",
    sections: Some(&[
        ("proof.header", "4000876316cba568"),
        ("trace.commitment", "086a8393b7ef94be"),
        ("spartan.f2", "debcea1f166010e4"),
        ("spartan.outer", "693c56472437ab17"),
        ("router.slots", "e340ec84c2eed664"),
        ("router.cycles", "e12d8e3e5ed1a805"),
        ("memory.read.phase", "5eb6da0e0e522104"),
        ("memory.read", "0914b1dc0a150ae5"),
        ("memory.value", "77b3b06b214d7b6d"),
        ("memory.bytecode", "0510c0df378612c1"),
        ("reduce.cycles", "f90d3dfe2c7d3c80"),
        ("grind", "cef02365edcb260b"),
        ("computed", "b0d0ca81f69bbb4d"),
        ("grind", "35be322d094f9d15"),
        ("computed", "1886f0cac54c8f77"),
        ("grind", "35be322d094f9d15"),
        ("computed", "5c50f0a78efd11a7"),
        ("grind", "7c9fa136d4413fa6"),
        ("computed", "eea631d8b0e31069"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "bd76075d26122aca"),
        ("grind", "7c9fa136d4413fa6"),
        ("computed", "01c25c8c5e966567"),
        ("whir.leaves", "71b4ee623caaee57"),
        ("computed", "55f2149dafc54d91"),
        ("grind", "d86e8112f3c4c444"),
        ("computed", "1f5cab03f7489383"),
        ("grind", "7c9fa136d4413fa6"),
        ("computed", "d60a919b376b5447"),
        ("grind", "18d8d609947c6b82"),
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
    proof: "02acdd9c04d3dfb122801acefa69f366786383c807955c674eb5c13d5c74d141",
    sections: None,
};
