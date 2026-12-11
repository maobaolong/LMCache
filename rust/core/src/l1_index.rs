// SPDX-License-Identifier: Apache-2.0

//! Prehashed shard tables, reusable slots and stable batch grouping adapted
//! from ApostaC's L1 index. The DRAM state machine holds an outer lock across
//! transactions spanning shards, writers, eviction and the buffer arena.

use crate::object_key_identity::{ObjectKeyData, ObjectKeyRef};
use foldhash::fast::RandomState;
use hashbrown::HashTable;
use std::array;
use std::hash::BuildHasher;

pub(super) const SHARDS: usize = 64;

#[derive(Clone, Copy)]
pub(super) struct Location {
    pub(super) shard: usize,
    pub(super) slot: usize,
}

struct Slot<T> {
    key: ObjectKeyData,
    hash: u64,
    value: T,
}

struct Shard<T> {
    table: HashTable<usize>,
    slots: Vec<Option<Slot<T>>>,
    free: Vec<usize>,
}

impl<T> Default for Shard<T> {
    fn default() -> Self {
        Self {
            table: HashTable::new(),
            slots: Vec::new(),
            free: Vec::new(),
        }
    }
}

impl<T> Shard<T> {
    fn find(&self, hash: u64, key: ObjectKeyRef<'_>) -> Option<usize> {
        self.table
            .find(hash, |&index| {
                let slot = self.slots[index].as_ref().unwrap();
                slot.hash == hash && slot.key.as_key() == key
            })
            .copied()
    }

    fn insert(&mut self, hash: u64, key: ObjectKeyData, value: T) -> usize {
        let slot = Slot { hash, key, value };
        let index = if let Some(index) = self.free.pop() {
            self.slots[index] = Some(slot);
            index
        } else {
            self.slots.push(Some(slot));
            self.slots.len() - 1
        };
        self.table
            .insert_unique(hash, index, |&i| self.slots[i].as_ref().unwrap().hash);
        index
    }
}

pub(super) struct ShardedIndex<T> {
    shards: [Shard<T>; SHARDS],
    hasher: RandomState,
    len: usize,
}

impl<T> Default for ShardedIndex<T> {
    fn default() -> Self {
        Self {
            shards: array::from_fn(|_| Shard::default()),
            hasher: RandomState::default(),
            len: 0,
        }
    }
}

fn shard_for(hash: u64) -> usize {
    ((hash >> 32) as usize) & (SHARDS - 1)
}

impl<T> ShardedIndex<T> {
    pub(super) fn get(&self, key: &ObjectKeyRef<'_>) -> Option<&T> {
        let hash = self.hasher.hash_one(key);
        let shard = &self.shards[shard_for(hash)];
        let index = shard.find(hash, *key)?;
        Some(&shard.slots[index].as_ref().unwrap().value)
    }

    pub(super) fn get_mut(&mut self, key: &ObjectKeyRef<'_>) -> Option<&mut T> {
        let hash = self.hasher.hash_one(key);
        let shard = &mut self.shards[shard_for(hash)];
        let index = shard.find(hash, *key)?;
        Some(&mut shard.slots[index].as_mut().unwrap().value)
    }

    pub(super) fn get_or_default(&mut self, key: ObjectKeyRef<'_>) -> &mut T
    where
        T: Default,
    {
        let hash = self.hasher.hash_one(key);
        let shard = &mut self.shards[shard_for(hash)];
        let index = shard.find(hash, key).unwrap_or_else(|| {
            self.len += 1;
            shard.insert(hash, key.into_owned(), T::default())
        });
        &mut shard.slots[index].as_mut().unwrap().value
    }

    /// Insert or update a key, returning the stable slot for its current life.
    pub(super) fn insert(&mut self, key: ObjectKeyRef<'_>, value: T) -> Location {
        let hash = self.hasher.hash_one(key);
        let shard = shard_for(hash);
        let table = &mut self.shards[shard];
        let slot = if let Some(slot) = table.find(hash, key) {
            table.slots[slot].as_mut().unwrap().value = value;
            slot
        } else {
            self.len += 1;
            table.insert(hash, key.into_owned(), value)
        };
        Location { shard, slot }
    }

    pub(super) fn at(&self, shard: usize, slot: usize) -> Option<(ObjectKeyRef<'_>, &T)> {
        let slot = self.shards[shard].slots[slot].as_ref()?;
        Some((slot.key.as_key(), &slot.value))
    }

    pub(super) fn remove(&mut self, key: &ObjectKeyRef<'_>) -> Option<(Location, T)> {
        let hash = self.hasher.hash_one(key);
        let shard_id = shard_for(hash);
        let shard = &mut self.shards[shard_id];
        let (index, _) = shard
            .table
            .find_entry(hash, |&index| {
                let slot = shard.slots[index].as_ref().unwrap();
                slot.hash == hash && slot.key.as_key() == *key
            })
            .ok()?
            .remove();
        self.len -= 1;
        shard.free.push(index);
        Some((
            Location {
                shard: shard_id,
                slot: index,
            },
            shard.slots[index].take().unwrap().value,
        ))
    }

    pub(super) fn contains_key(&self, key: &ObjectKeyRef<'_>) -> bool {
        self.get(key).is_some()
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn shard_len(&self, shard: usize) -> usize {
        self.shards[shard].table.len()
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &T> {
        self.slots().map(|slot| &slot.value)
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &ObjectKeyData> {
        self.slots().map(|slot| &slot.key)
    }

    fn slots(&self) -> impl Iterator<Item = &Slot<T>> {
        self.shards.iter().flat_map(|shard| {
            shard
                .table
                .iter()
                .map(|&index| shard.slots[index].as_ref().unwrap())
        })
    }

    /// Visit each key once. Within a shard preserve input order, including
    /// repeated occurrences. Callers scatter results by original position.
    pub(super) fn visit_batch_mut<'a>(
        &mut self,
        keys: impl Iterator<Item = ObjectKeyRef<'a>>,
        mut visit: impl FnMut(usize, Option<&mut T>),
    ) {
        let mut buckets: [_; SHARDS] = array::from_fn(|_| Vec::new());
        for (position, key) in keys.enumerate() {
            let hash = self.hasher.hash_one(key);
            buckets[shard_for(hash)].push((position, hash, key));
        }
        for (shard, keys) in self.shards.iter_mut().zip(buckets) {
            for (position, hash, key) in keys {
                let slot = shard.find(hash, key);
                visit(
                    position,
                    slot.map(|index| &mut shard.slots[index].as_mut().unwrap().value),
                );
            }
        }
    }
}
