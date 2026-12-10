// SPDX-License-Identifier: Apache-2.0

use crate::object_key_identity::{ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef};
use hashbrown::HashMap;
use std::collections::{hash_map::RandomState, BTreeMap};

const MAX_PENDING_KEYS: usize = 16_384;
pub(super) type PolicyEvent = (&'static str, Vec<(ObjectKeyIdentity, u64)>);
pub(super) type PolicyRelease = (ObjectKeyIdentity, bool, Option<usize>);

pub(super) struct EvictionState {
    versions: HashMap<ObjectKeyData, u64, RandomState>,
    order: BTreeMap<u64, ObjectKeyData>,
    next_version: u64,
    queued: bool,
    pending: Option<Vec<PolicyEvent>>,
    pending_keys: usize,
}

impl EvictionState {
    pub(super) fn new(queued: bool) -> Self {
        Self {
            versions: HashMap::default(),
            order: BTreeMap::new(),
            next_version: 0,
            queued,
            pending: Some(Vec::new()),
            pending_keys: 0,
        }
    }

    pub(super) fn version(&self, key: ObjectKeyRef<'_>) -> Option<u64> {
        self.versions.get(&key).copied()
    }

    pub(super) fn oldest(&self) -> impl ExactSizeIterator<Item = ObjectKeyRef<'_>> {
        self.order.values().map(ObjectKeyData::as_key)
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
            let data = if let Some(previous) = self.versions.get_mut(&key) {
                let data = self.order.remove(previous).unwrap();
                *previous = version;
                data
            } else if kind != "touched" {
                self.versions.insert(key.into_owned(), version);
                key.into_owned()
            } else {
                continue;
            };
            self.next_version = version;
            self.order.insert(version, data);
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
        if let Some(version) = self.versions.remove(&key) {
            self.order.remove(&version);
            if self.queued && self.pending.is_some() {
                self.push(
                    "removed",
                    vec![(ObjectKeyIdentity::from_data(key.into_owned()), version)],
                );
            }
        }
    }

    pub(super) fn reset(&mut self) {
        self.versions.clear();
        self.order.clear();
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
            for (&version, key) in &self.order {
                let kind = if is_resident(key.as_key()) {
                    "created"
                } else {
                    "reserved"
                };
                if events.last().unwrap().0 != kind {
                    events.push((kind, Vec::new()));
                }
                events.last_mut().unwrap().1.push((
                    ObjectKeyIdentity::from_data(key.as_key().into_owned()),
                    version,
                ));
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
