// SPDX-License-Identifier: Apache-2.0

use crate::object_key_batch::ObjectKeyBatch;
use crate::object_key_identity::{ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef};
use foldhash::fast::RandomState;
use hashbrown::HashTable;
use std::hash::BuildHasher;
use std::sync::Arc;

const MAX_PENDING_KEYS: usize = 16_384;
pub(super) type PolicyEvent = (&'static str, Vec<(ObjectKeyIdentity, u64)>);
pub(super) type PolicyRelease = (ObjectKeyIdentity, bool, Option<usize>);

struct RecencyEntry {
    // The owner index and policy use the same hash seed until the next reset.
    // A hit still requires a full key comparison in the resident table.
    hash: u64,
    key: ObjectKeyData,
    version: u64,
    previous: Option<usize>,
    next: Option<usize>,
}

/// Positions are valid only for this specific policy and until its next
/// removal. A plan never owns a key, a lease or the policy itself.
pub(super) struct TouchSlots {
    generation: Arc<()>,
    positions: Vec<usize>,
}

pub(super) struct EvictionState {
    generation: Arc<()>,
    // The linked slot owns the key. The table holds only its hash and
    // position, and always checks the full key before using a position.
    positions: HashTable<(u64, usize)>,
    hash: RandomState,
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
    pub(super) fn new(queued: bool, hash: RandomState) -> Self {
        Self {
            generation: Arc::new(()),
            positions: HashTable::new(),
            hash,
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

    fn position(&self, key: ObjectKeyRef<'_>, hash: u64) -> Option<usize> {
        self.positions
            .find(hash, |&(stored, index)| {
                stored == hash && self.entries[index].as_ref().unwrap().key.as_key() == key
            })
            .map(|&(_, index)| index)
    }

    pub(super) fn version(&self, key: ObjectKeyRef<'_>) -> Option<u64> {
        let position = self.position(key, self.hash.hash_one(key))?;
        Some(self.entries[position].as_ref().unwrap().version)
    }

    pub(super) fn len(&self) -> usize {
        self.positions.len()
    }

    pub(super) fn oldest(&self) -> impl Iterator<Item = ObjectKeyRef<'_>> {
        self.in_recency_order().map(|entry| entry.key.as_key())
    }

    /// With no staged writers the oldest eligible slot can be retired
    /// directly. The caller holds the exclusive registry guard throughout.
    pub(super) fn evict_residents(
        &mut self,
        target: usize,
        report: bool,
        mut remove: impl FnMut(ObjectKeyRef<'_>, u64) -> Option<usize>,
    ) -> Vec<PolicyRelease> {
        debug_assert!(!self.queued);
        let mut victims = Vec::new();
        let mut removed = 0;
        let mut cursor = self.first;
        while let Some(position) = cursor {
            let entry = self.entries[position].as_ref().unwrap();
            cursor = entry.next;
            let hash = entry.hash;
            let Some(size) = remove(entry.key.as_key(), hash) else {
                continue;
            };
            self.positions
                .find_entry(hash, |&(_, index)| index == position)
                .expect("linked LRU slot has a mapping")
                .remove();
            let entry = self.unlink(position);
            self.available.push(position);
            if report {
                victims.push((ObjectKeyIdentity::from_data(entry.key), true, Some(size)));
            }
            removed += 1;
            if removed == target {
                break;
            }
        }
        if removed != 0 {
            self.invalidate_positions();
        }
        victims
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
            let hash = self.hash.hash_one(key);
            if let Some(position) = self.position(key, hash) {
                self.move_to_end(position, version);
            } else if kind != "touched" {
                self.insert(key, hash, version);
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

    /// A full commit often immediately follows its reservation. In that case
    /// the keys are already at the tail in reverse batch order. Validate every
    /// identity before updating versions. An intervening touch, eviction or
    /// competing writer must leave the normal record path available.
    pub(super) fn refresh_tail(&mut self, batch: &ObjectKeyBatch) -> bool {
        if self.queued || batch.len() > self.len() {
            return false;
        }
        let mut tail = self.last;
        for key in batch.keys() {
            let Some(position) = tail else {
                return false;
            };
            let entry = self.entries[position].as_ref().unwrap();
            if entry.key.as_key() != key {
                return false;
            }
            tail = entry.previous;
        }
        let mut tail = self.last;
        self.next_version += batch.len() as u64;
        for delta in 0..batch.len() {
            let entry = self.entries[tail.unwrap()].as_mut().unwrap();
            entry.version = self.next_version - delta as u64;
            tail = entry.previous;
        }
        true
    }

    pub(super) fn touch(&mut self, batch: &ObjectKeyBatch) {
        if self.queued || batch.len() > 2048 {
            self.record("touched", batch.keys());
            return;
        }
        if let Some(plan) = batch.recency.get() {
            if Arc::ptr_eq(&self.generation, &plan.generation) {
                for &position in &plan.positions {
                    self.next_version += 1;
                    self.move_to_end(position, self.next_version);
                }
                return;
            }
            self.record("touched", batch.keys());
            return;
        }
        let mut positions = Vec::with_capacity(batch.len());
        for key in batch.keys().rev() {
            if let Some(position) = self.position(key, self.hash.hash_one(key)) {
                self.next_version += 1;
                self.move_to_end(position, self.next_version);
                positions.push(position);
            }
        }
        if positions.len() == batch.len() {
            let _ = batch.recency.set(TouchSlots {
                generation: self.generation.clone(),
                positions,
            });
        }
    }

    fn invalidate_positions(&mut self) {
        if Arc::get_mut(&mut self.generation).is_none() {
            self.generation = Arc::new(());
        }
    }

    pub(super) fn queues_events(&self) -> bool {
        self.queued
    }

    pub(super) fn remove(&mut self, key: ObjectKeyRef<'_>) {
        let hash = self.hash.hash_one(key);
        if let Ok(row) = self.positions.find_entry(hash, |&(stored, index)| {
            stored == hash && self.entries[index].as_ref().unwrap().key.as_key() == key
        }) {
            // Remove the index entry before making the slot reusable.
            let ((_, position), _) = row.remove();
            self.invalidate_positions();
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

    pub(super) fn reset(&mut self, hash: RandomState) {
        self.hash = hash;
        self.invalidate_positions();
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

    fn insert(&mut self, key: ObjectKeyRef<'_>, hash: u64, version: u64) {
        let position = self.available.pop().unwrap_or_else(|| {
            self.entries.push(None);
            self.entries.len() - 1
        });
        self.positions
            .insert_unique(hash, (hash, position), |&(stored, _)| stored);
        self.append(position, key.into_owned(), hash, version);
    }

    fn move_to_end(&mut self, position: usize, version: u64) {
        let entry = self.entries[position].as_mut().unwrap();
        entry.version = version;
        if self.last == Some(position) {
            return;
        }
        // Relink in place. A touch never needs to move the owned digest
        // and matching context out of their slot and back again.
        let (previous, next) = (entry.previous, entry.next);
        entry.previous = self.last;
        entry.next = None;
        self.detach(previous, next);
        self.entries[self.last.unwrap()].as_mut().unwrap().next = Some(position);
        self.last = Some(position);
    }

    fn append(&mut self, position: usize, key: ObjectKeyData, hash: u64, version: u64) {
        self.entries[position] = Some(RecencyEntry {
            hash,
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
        self.detach(entry.previous, entry.next);
        entry
    }

    fn detach(&mut self, previous: Option<usize>, next: Option<usize>) {
        if let Some(previous) = previous {
            self.entries[previous].as_mut().unwrap().next = next;
        } else {
            self.first = next;
        }
        if let Some(next) = next {
            self.entries[next].as_mut().unwrap().previous = previous;
        } else {
            self.last = previous;
        }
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
