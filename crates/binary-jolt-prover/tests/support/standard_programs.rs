use common::jolt_device::MemoryConfig;
use postcard::Error as PostcardError;
use sha2::{Digest, Sha256};
use sha3::Keccak256;

pub struct StandardGuest {
    pub name: &'static str,
    pub elf: &'static [u8],
    pub stack: u64,
    pub heap: u64,
}

pub const STANDARD_GUESTS: [StandardGuest; 9] = [
    StandardGuest {
        name: "fibonacci",
        elf: include_bytes!("../fixtures/standard/fibonacci.elf"),
        stack: 8192,
        heap: 32768,
    },
    StandardGuest {
        name: "sha2-chain",
        elf: include_bytes!("../fixtures/standard/sha2-chain.elf"),
        stack: 8192,
        heap: 32768,
    },
    StandardGuest {
        name: "sha3-chain",
        elf: include_bytes!("../fixtures/standard/sha3-chain.elf"),
        stack: 8192,
        heap: 32768,
    },
    StandardGuest {
        name: "btreemap",
        elf: include_bytes!("../fixtures/standard/btreemap.elf"),
        stack: 10_000,
        heap: 10_000_000,
    },
    StandardGuest {
        name: "collatz",
        elf: include_bytes!("../fixtures/standard/collatz.elf"),
        stack: 8192,
        heap: 32768,
    },
    StandardGuest {
        name: "alloc",
        elf: include_bytes!("../fixtures/standard/alloc.elf"),
        stack: 8192,
        heap: 32768,
    },
    StandardGuest {
        name: "memory-ops",
        elf: include_bytes!("../fixtures/standard/memory-ops.elf"),
        stack: 8192,
        heap: 65536,
    },
    StandardGuest {
        name: "software-sha2-chain",
        elf: include_bytes!("../fixtures/standard/software-sha2-chain.elf"),
        stack: 8192,
        heap: 32768,
    },
    StandardGuest {
        name: "software-sha3-chain",
        elf: include_bytes!("../fixtures/standard/software-sha3-chain.elf"),
        stack: 8192,
        heap: 32768,
    },
];

impl StandardGuest {
    pub fn input(&self, count: u32) -> Result<Vec<u8>, PostcardError> {
        match self.name {
            "sha2-chain" | "sha3-chain" | "software-sha2-chain" | "software-sha3-chain" => {
                postcard::to_stdvec(&([5_u8; 32], count))
            }
            "collatz" => postcard::to_stdvec(&(1_u128, u128::from(count))),
            "memory-ops" => Ok(Vec::new()),
            _ => postcard::to_stdvec(&count),
        }
    }

    pub fn expected_output(&self, count: u32) -> Result<Option<Vec<u8>>, PostcardError> {
        let mut hash = [5_u8; 32];
        match self.name {
            "btreemap" => postcard::to_stdvec(&btreemap_guest::btreemap(count)).map(Some),
            "software-sha2-chain" | "software-sha3-chain" => {
                for _ in 0..count {
                    hash = if self.name == "software-sha2-chain" {
                        Sha256::digest(hash).into()
                    } else {
                        Keccak256::digest(hash).into()
                    };
                }
                postcard::to_stdvec(&hash).map(Some)
            }
            _ => Ok(None),
        }
    }

    pub fn config(&self) -> MemoryConfig {
        MemoryConfig {
            stack_size: self.stack,
            heap_size: self.heap,
            ..MemoryConfig::default()
        }
    }
}
