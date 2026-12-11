// SPDX-License-Identifier: Apache-2.0

use crate::object_key_identity::{ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef};
use hashbrown::HashMap;
use std::cmp::Reverse;
use std::collections::{hash_map::RandomState, BinaryHeap};
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const MAX_PENDING_KEYS: usize = 16_384;
pub(super) type PolicyEvent = (&'static str, Vec<(ObjectKeyIdentity, u64)>);
pub(super) type PolicyRelease = (ObjectKeyIdentity, bool, Option<usize>);

const LRU_SHARDS: usize = 64;

pub(super) enum Eviction {
    Builtin(Box<ShardedLru>),
    Queued(Mutex<EvictionState>),
}

impl Eviction {
    pub(super) fn builtin() -> Self {
        Self::Builtin(Box::new(ShardedLru {
            shards: std::array::from_fn(|_| Mutex::new(EvictionState::new(false))),
            hash: RandomState::new(),
            version: AtomicU64::new(0),
        }))
    }

    pub(super) fn queued() -> Self {
        Self::Queued(Mutex::new(EvictionState::new(true)))
    }

    pub(super) fn record<'a>(
        &self,
        kind: &'static str,
        keys: impl DoubleEndedIterator<Item = ObjectKeyRef<'a>>,
    ) {
        match self {
            Self::Queued(state) => state.lock().unwrap().record(kind, keys),
            Self::Builtin(lru) => {
                // Reverse request order to give earlier chunks newer versions.
                for key in keys.rev() {
                    let mut state = lru.shards[lru.shard(key)].lock().unwrap();
                    let position = state.positions.get(&key).copied();
                    if position.is_none() && kind == "touched" {
                        continue;
                    }
                    // Allocate the version while holding this shard so its
                    // linked list remains sorted even under concurrent touches.
                    let version = lru.version.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some(position) = position {
                        state.move_to_end(position, version);
                    } else {
                        state.insert(key, version);
                    }
                }
            }
        }
    }

    pub(super) fn remove(&self, key: ObjectKeyRef<'_>) {
        match self {
            Self::Builtin(lru) => lru.shards[lru.shard(key)].lock().unwrap().remove(key),
            Self::Queued(state) => state.lock().unwrap().remove(key),
        }
    }

    pub(super) fn reset(&mut self) {
        match self {
            Self::Builtin(lru) => {
                for state in &mut lru.shards {
                    state.get_mut().unwrap().reset();
                }
            }
            Self::Queued(state) => state.get_mut().unwrap().reset(),
        }
    }
}

pub(super) struct ShardedLru {
    shards: [Mutex<EvictionState>; LRU_SHARDS],
    hash: RandomState,
    version: AtomicU64,
}

impl ShardedLru {
    fn shard(&self, key: ObjectKeyRef<'_>) -> usize {
        self.hash.hash_one(key) as usize & (LRU_SHARDS - 1)
    }

    // The caller holds the registry exclusively. Merge one head per shard
    // to preserve global LRU without walking the full resident set.
    pub(super) fn candidates(
        &self,
        ratio: f64,
        eligible: impl Fn(ObjectKeyRef<'_>) -> bool,
    ) -> Vec<ObjectKeyData> {
        let shards = self.shards.each_ref().map(|shard| shard.lock().unwrap());
        let total: usize = shards.iter().map(|shard| shard.positions.len()).sum();
        let target = ((total as f64 * ratio) as usize).max(1);
        let mut order = shards
            .each_ref()
            .map(|shard| shard.in_recency_order().peekable());
        let mut heads =
            BinaryHeap::from_iter(order.iter_mut().enumerate().filter_map(|(index, entries)| {
                entries.peek().map(|entry| Reverse((entry.version, index)))
            }));
        let mut candidates = Vec::new();
        while candidates.len() < target {
            let Some(Reverse((_, index))) = heads.pop() else {
                break;
            };
            let entries = &mut order[index];
            let key = entries.next().unwrap().key.as_key();
            if eligible(key) {
                candidates.push(key.into_owned());
            }
            if let Some(entry) = entries.peek() {
                heads.push(Reverse((entry.version, index)));
            }
        }
        candidates
    }
}

struct RecencyEntry {
    key: ObjectKeyData,
    version: u64,
    previous: Option<usize>,
    next: Option<usize>,
}

pub(super) struct EvictionState {
    positions: HashMap<ObjectKeyData, usize, RandomState>,
    entries: Vec<Option<RecencyEntry>>,
    available: Vec<usize>,
    first: Option<usize>,
    last: Option<usize>,
    next_version: u64,
    queued: bool,
    pending: Option<Vec<PolicyEvent>>,
    pending_keys: usize,
}

impl EvictionState {
    pub(super) fn new(queued: bool) -> Self {
        Self {
            positions: HashMap::default(),
            entries: Vec::new(),
            available: Vec::new(),
            first: None,
            last: None,
            next_version: 0,
            queued,
            pending: Some(Vec::new()),
            pending_keys: 0,
        }
    }

    pub(super) fn version(&self, key: ObjectKeyRef<'_>) -> Option<u64> {
        let position = *self.positions.get(&key)?;
        Some(self.entries[position].as_ref().unwrap().version)
    }

    pub(super) fn record<'a>(
        &mut self,
        kind: &'static str,
        keys: impl DoubleEndedIterator<Item = ObjectKeyRef<'a>>,
    ) {
        let mut event = Vec::new();
        // Within a request retain prefixes longer than later chunks.
        for key in keys.rev() {
            let version = self.next_version + 1;
            if let Some(&position) = self.positions.get(&key) {
                self.move_to_end(position, version);
            } else if kind != "touched" {
                self.insert(key, version);
            } else {
                continue;
            }
            self.next_version = version;
            if self.queued && self.pending.is_some() {
                event.push(key);
                if self.pending_keys + event.len() > MAX_PENDING_KEYS {
                    self.pending = None;
                    event.clear();
                }
            }
        }
        let event = event
            .into_iter()
            .rev()
            .map(|key| {
                (
                    ObjectKeyIdentity::from_data(key.into_owned()),
                    self.version(key).unwrap(),
                )
            })
            .collect();
        self.push(kind, event);
    }

    pub(super) fn remove(&mut self, key: ObjectKeyRef<'_>) {
        if let Some(position) = self.positions.remove(&key) {
            let entry = self.unlink(position);
            self.available.push(position);
            if self.queued && self.pending.is_some() {
                self.push(
                    "removed",
                    vec![(ObjectKeyIdentity::from_data(entry.key), entry.version)],
                );
            }
        }
    }

    pub(super) fn reset(&mut self) {
        self.positions.clear();
        self.entries.clear();
        self.available.clear();
        self.first = None;
        self.last = None;
        self.pending = None;
    }

    pub(super) fn poll(
        &mut self,
        is_resident: impl Fn(ObjectKeyRef<'_>) -> bool,
    ) -> Vec<PolicyEvent> {
        self.pending_keys = 0;
        self.pending.replace(Vec::new()).unwrap_or_else(|| {
            let mut events = vec![("snapshot", Vec::new())];
            // Replay each run in admission order. Policies process each batch backwards.
            for entry in self.in_recency_order() {
                let kind = if is_resident(entry.key.as_key()) {
                    "created"
                } else {
                    "reserved"
                };
                if events.last().unwrap().0 != kind {
                    events.push((kind, Vec::new()));
                }
                events.last_mut().unwrap().1.push((
                    ObjectKeyIdentity::from_data(entry.key.as_key().into_owned()),
                    entry.version,
                ));
            }
            for (_, keys) in &mut events {
                keys.reverse();
            }
            events
        })
    }

    fn in_recency_order(&self) -> impl Iterator<Item = &RecencyEntry> {
        let mut position = self.first;
        std::iter::from_fn(move || {
            let entry = self.entries[position?].as_ref().unwrap();
            position = entry.next;
            Some(entry)
        })
    }

    fn insert(&mut self, key: ObjectKeyRef<'_>, version: u64) {
        let position = self.available.pop().unwrap_or_else(|| {
            self.entries.push(None);
            self.entries.len() - 1
        });
        self.positions.insert(key.into_owned(), position);
        self.append(position, key.into_owned(), version);
    }

    fn move_to_end(&mut self, position: usize, version: u64) {
        if self.last == Some(position) {
            self.entries[position].as_mut().unwrap().version = version;
        } else {
            let entry = self.unlink(position);
            self.append(position, entry.key, version);
        }
    }

    fn append(&mut self, position: usize, key: ObjectKeyData, version: u64) {
        self.entries[position] = Some(RecencyEntry {
            key,
            version,
            previous: self.last,
            next: None,
        });
        if let Some(last) = self.last {
            self.entries[last].as_mut().unwrap().next = Some(position);
        } else {
            self.first = Some(position);
        }
        self.last = Some(position);
    }

    fn unlink(&mut self, position: usize) -> RecencyEntry {
        let entry = self.entries[position].take().unwrap();
        if let Some(previous) = entry.previous {
            self.entries[previous].as_mut().unwrap().next = entry.next;
        } else {
            self.first = entry.next;
        }
        if let Some(next) = entry.next {
            self.entries[next].as_mut().unwrap().previous = entry.previous;
        } else {
            self.last = entry.previous;
        }
        entry
    }

    fn push(&mut self, kind: &'static str, event: Vec<(ObjectKeyIdentity, u64)>) {
        if event.is_empty() {
            return;
        }
        self.pending_keys += event.len();
        if self.pending_keys > MAX_PENDING_KEYS {
            self.pending = None;
        } else if let Some(pending) = self.pending.as_mut() {
            pending.push((kind, event));
        }
    }
}
