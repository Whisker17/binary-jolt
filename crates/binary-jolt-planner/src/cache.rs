//! A sharded memo table shared by the search workers. Every cached function is pure, so
//! a race that computes one key twice stores the same value.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, RandomState};
use std::sync::Mutex;

const SHARDS: usize = 64;

pub struct Cache<K, V> {
    hasher: RandomState,
    shards: Vec<Mutex<HashMap<K, V>>>,
}

impl<K: Hash + Eq, V: Clone> Cache<K, V> {
    pub fn new() -> Self {
        Self {
            hasher: RandomState::new(),
            shards: (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect(),
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "a poisoned shard means a worker panicked"
    )]
    pub fn get_or_insert(&self, key: K, compute: impl FnOnce() -> V) -> V {
        let shard = &self.shards[self.hasher.hash_one(&key) as usize % SHARDS];
        if let Some(value) = shard.lock().expect("cache shard").get(&key) {
            return value.clone();
        }
        let value = compute();
        shard
            .lock()
            .expect("cache shard")
            .entry(key)
            .or_insert(value)
            .clone()
    }
}
