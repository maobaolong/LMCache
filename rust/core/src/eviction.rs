// SPDX-License-Identifier: Apache-2.0

use crate::l1_index::{ShardedIndex, SHARDS};
use crate::object_key_identity::{ObjectKeyIdentity, ObjectKeyRef};
use std::array;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

const MAX_PENDING_KEYS: usize = 16_384;
pub(super) type PolicyEvent = (&'static str, Vec<(ObjectKeyIdentity, u64)>);
pub(super) type PolicyRelease = (ObjectKeyIdentity, bool, Option<usize>);

pub(super) struct EvictionState {
    versions: ShardedIndex<u64>,
    // Like the prototype, each shard appends ticks and skips superseded
    // records. The tick also protects against reuse of a freed slot.
    order: [VecDeque<(u64, usize)>; SHARDS],
    next_version: u64,
    queued: bool,
    pending: Option<Vec<PolicyEvent>>,
    pending_keys: usize,
}

impl EvictionState {
    pub(super) fn new(queued: bool) -> Self {
        Self {
            versions: ShardedIndex::default(),
            order: array::from_fn(|_| VecDeque::new()),
            next_version: 0,
            queued,
            pending: Some(Vec::new()),
            pending_keys: 0,
        }
    }

    pub(super) fn version(&self, key: ObjectKeyRef<'_>) -> Option<u64> {
        self.versions.get(&key).copied()
    }

    pub(super) fn len(&self) -> usize {
        self.versions.len()
    }

    /// Merge the live heads of the shard logs in increasing tick order.
    pub(super) fn oldest(&self) -> impl Iterator<Item = (u64, ObjectKeyRef<'_>)> {
        let mut heads = BinaryHeap::new();
        for shard in 0..SHARDS {
            self.push_head(&mut heads, shard, 0);
        }
        std::iter::from_fn(move || {
            let Reverse((tick, shard, position, slot)) = heads.pop()?;
            self.push_head(&mut heads, shard, position + 1);
            let (key, _) = self.versions.at(shard, slot).expect("live LRU head");
            Some((tick, key))
        })
    }

    fn push_head(
        &self,
        heads: &mut BinaryHeap<Reverse<(u64, usize, usize, usize)>>,
        shard: usize,
        start: usize,
    ) {
        for (position, &(tick, slot)) in self.order[shard]
            .range(start..)
            .enumerate()
            .map(|(offset, entry)| (start + offset, entry))
        {
            if self.is_current(shard, slot, tick) {
                heads.push(Reverse((tick, shard, position, slot)));
                break;
            }
        }
    }

    fn is_current(&self, shard: usize, slot: usize, tick: u64) -> bool {
        self.versions
            .at(shard, slot)
            .is_some_and(|(_, version)| *version == tick)
    }

    fn compact(&mut self, shard: usize) {
        let live = self.versions.shard_len(shard);
        if live == 0 {
            self.order[shard].clear();
        } else if self.order[shard].len() > live.saturating_mul(3).saturating_add(64) {
            let versions = &self.versions;
            self.order[shard].retain(|&(tick, slot)| {
                versions
                    .at(shard, slot)
                    .is_some_and(|(_, version)| *version == tick)
            });
        }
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
            if kind == "touched" && !self.versions.contains_key(&key) {
                continue;
            }
            let location = self.versions.insert(key, version);
            self.next_version = version;
            self.order[location.shard].push_back((version, location.slot));
            self.compact(location.shard);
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

    pub(super) fn queues_events(&self) -> bool {
        self.queued
    }

    pub(super) fn remove(&mut self, key: ObjectKeyRef<'_>) {
        if let Some((location, version)) = self.versions.remove(&key) {
            self.compact(location.shard);
            if self.queued && self.pending.is_some() {
                self.push(
                    "removed",
                    vec![(ObjectKeyIdentity::from_data(key.into_owned()), version)],
                );
            }
        }
    }

    pub(super) fn reset(&mut self) {
        self.versions = ShardedIndex::default();
        self.order.iter_mut().for_each(VecDeque::clear);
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
            for (version, key) in self.oldest() {
                let kind = if is_resident(key) {
                    "created"
                } else {
                    "reserved"
                };
                if events.last().unwrap().0 != kind {
                    events.push((kind, Vec::new()));
                }
                events
                    .last_mut()
                    .unwrap()
                    .1
                    .push((ObjectKeyIdentity::from_data(key.into_owned()), version));
            }
            for (_, keys) in &mut events {
                keys.reverse();
            }
            events
        })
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
