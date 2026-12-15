// SPDX-License-Identifier: Apache-2.0

use crate::object_key_batch::ObjectKeyBatch;
use crate::object_key_identity::{ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef};
use foldhash::fast::RandomState;
use hashbrown::HashMap;
use std::sync::Arc;

const MAX_PENDING_KEYS: usize = 16_384;
pub(super) type PolicyEvent = (&'static str, Vec<(ObjectKeyIdentity, u64)>);
pub(super) type PolicyRelease = (ObjectKeyIdentity, bool, Option<usize>);

struct RecencyEntry {
    key: ObjectKeyData,
    version: u64,
    previous: Option<usize>,
    next: Option<usize>,
}

/// Insertion and movement preserve positions. Removal invalidates all
/// plans before a position is recycled. No readers or grants are retained.
pub(super) struct TouchSlots {
    generation: Arc<()>,
    positions: Vec<usize>,
}
pub(super) struct EvictionState {
    generation: Arc<()>,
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
            generation: Arc::new(()),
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

    pub(super) fn len(&self) -> usize {
        self.positions.len()
    }

    pub(super) fn oldest(&self) -> impl Iterator<Item = ObjectKeyRef<'_>> {
        self.in_recency_order().map(|entry| entry.key.as_key())
    }

    /// Record one reservation under the native LRU without a second
    /// identity lookup. The position is only a hint until validated.
    pub(super) fn reserve_position(&mut self, key: ObjectKeyRef<'_>) -> usize {
        debug_assert!(!self.queued);
        self.next_version += 1;
        if let Some(&position) = self.positions.get(&key) {
            self.move_to_end(position, self.next_version);
            position
        } else {
            self.insert(key, self.next_version)
        }
    }

    /// The initial reservation has already found every resident. Recover
    /// its LRU position without probing the separate, large hash table.
    /// Check the full identity for every hint, then protect the interval
    /// between lookup and an explicit touch with the removal generation.
    pub(super) fn remember(&self, batch: &ObjectKeyBatch, hints: impl Iterator<Item = usize>) {
        if self.queued || batch.recency.get().is_some() {
            return;
        }
        let mut positions = Vec::with_capacity(batch.len());
        for (key, position) in batch.keys().zip(hints) {
            let Some(Some(entry)) = self.entries.get(position) else {
                return;
            };
            if entry.key.as_key() != key {
                return;
            }
            positions.push(position);
        }
        if positions.len() == batch.len() {
            positions.reverse();
            let _ = batch.recency.set(TouchSlots {
                generation: self.generation.clone(),
                positions,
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
            if let Some(&position) = self.positions.get(&key) {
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

    pub(super) fn queues_events(&self) -> bool {
        self.queued
    }

    /// Non-queued LRU can walk the list while retiring victims. The caller
    /// holds the index exclusively and checks the resident lock on removal.
    pub(super) fn take_oldest<T>(
        &mut self,
        count: usize,
        mut retire: impl FnMut(ObjectKeyRef<'_>) -> Option<T>,
    ) -> Vec<(ObjectKeyData, T)> {
        debug_assert!(!self.queued);
        let mut result = Vec::with_capacity(count.min(self.positions.len()));
        let mut next = self.first;
        while result.len() < count {
            let Some(pos) = next else { break };
            let row = self.entries[pos].as_ref().unwrap();
            next = row.next;
            if let Some(removed) = retire(row.key.as_key()) {
                Arc::make_mut(&mut self.generation);
                let row = self.unlink(pos);
                self.available.push(pos);
                self.positions.remove(&row.key);
                result.push((row.key, removed));
            }
        }
        result
    }

    pub(super) fn remove(&mut self, key: ObjectKeyRef<'_>) {
        if let Some(position) = self.positions.remove(&key) {
            Arc::make_mut(&mut self.generation);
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
        Arc::make_mut(&mut self.generation);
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

    fn insert(&mut self, key: ObjectKeyRef<'_>, version: u64) -> usize {
        let position = self.available.pop().unwrap_or_else(|| {
            self.entries.push(None);
            self.entries.len() - 1
        });
        self.positions.insert(key.into_owned(), position);
        self.append(position, key.into_owned(), version);
        position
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
