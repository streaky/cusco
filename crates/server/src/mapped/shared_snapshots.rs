use super::state_error;
use crate::Error;
use cusco_executor::{Decode, MappingState};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    mem::size_of,
    path::PathBuf,
    sync::Arc,
};

// Prefix length indexes the checkpoints at which lookup finalizes the rolling digest.
// This stores a fixed-size key per publication, not a token vector per checkpoint.
pub(super) type Key = (usize, [u8; 32]);
type Snapshot = (Arc<MappingState>, Arc<Decode>);

pub(super) struct SharedSnapshots {
    host_capacity: usize,
    spill_capacity: usize,
    directory: Option<PathBuf>,
    // Readers only take `index`. Serialize admissions and demotions separately so that
    // duplicate publishers cannot both export and filesystem/native work doesn't block lookup.
    admission: Mutex<()>,
    index: Mutex<Index>,
}

#[derive(Default)]
struct Index {
    by_length: BTreeMap<usize, HashMap<[u8; 32], Entry>>,
    clock: u64,
    host_bytes: usize,
    spill_bytes: usize,
}

struct Entry {
    payload: Payload,
    bytes: usize,
    last_used: u64,
}

enum Payload {
    Host(Snapshot),
    Spill(Arc<Spill>),
}

struct Spill {
    path: PathBuf,
    mapping_bytes: usize,
    logits_len: usize,
    token: i32,
}

impl Index {
    fn get_mut(&mut self, key: Key) -> Option<&mut Entry> {
        self.by_length.get_mut(&key.0)?.get_mut(&key.1)
    }

    fn insert(&mut self, key: Key, entry: Entry) {
        match &entry.payload {
            Payload::Host(_) => self.host_bytes += entry.bytes,
            Payload::Spill(_) => self.spill_bytes += entry.bytes,
        }
        let old = self
            .by_length
            .entry(key.0)
            .or_default()
            .insert(key.1, entry);
        debug_assert!(old.is_none());
    }

    fn remove(&mut self, key: Key) -> Entry {
        let entries = self.by_length.get_mut(&key.0).unwrap();
        let entry = entries.remove(&key.1).unwrap();
        if entries.is_empty() {
            self.by_length.remove(&key.0);
        }
        match &entry.payload {
            Payload::Host(_) => self.host_bytes -= entry.bytes,
            Payload::Spill(_) => self.spill_bytes -= entry.bytes,
        }
        entry
    }

    fn oldest(&self, eligible: impl Fn(&Payload) -> bool) -> Option<Key> {
        self.by_length
            .iter()
            .flat_map(|(&len, entries)| entries.iter().map(move |(&digest, e)| ((len, digest), e)))
            .filter(|(_, entry)| eligible(&entry.payload))
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| key)
    }
}

fn extend_digest(digest: &mut Sha256, tokens: &[i32]) {
    for token in tokens {
        digest.update(token.to_le_bytes());
    }
}

/// Advances with one append-only request branch, hashing each token only once.
#[derive(Default)]
pub(super) struct SnapshotCursor {
    digest: Sha256,
    position: usize,
}

impl SnapshotCursor {
    pub(super) fn key(&mut self, tokens: &[i32]) -> Key {
        extend_digest(&mut self.digest, &tokens[self.position..]);
        self.position = tokens.len();
        (self.position, self.digest.clone().finalize().into())
    }
}

fn payload_bytes(mapping_bytes: usize, logits_len: usize) -> Option<usize> {
    // Keep even a zero-byte export chargeable; the index and ownership metadata are fixed
    // per entry. Position and sampled token are also metadata, not serialized to disk.
    mapping_bytes
        .checked_add(logits_len.checked_mul(size_of::<f32>())?)
        .map(|n| n.max(1))
}

fn host_unpinned(payload: &Payload) -> bool {
    matches!(payload, Payload::Host((mapping, decode))
        if Arc::strong_count(mapping) == 1 && Arc::strong_count(decode) == 1)
}

impl SharedSnapshots {
    pub(super) fn new(
        host_capacity: usize,
        spill_capacity: usize,
        spill_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            host_capacity,
            spill_capacity,
            directory: spill_dir.map(|parent| parent.join(uuid::Uuid::new_v4().to_string())),
            admission: Mutex::new(()),
            index: Mutex::new(Index::default()),
        }
    }

    pub(super) fn host_bytes(&self) -> usize {
        self.index.lock().host_bytes
    }

    pub(super) fn lookup(&self, tokens: &[i32]) -> Result<Option<Snapshot>, Error> {
        let (key, file) = {
            let mut index = self.index.lock();
            let mut digest = Sha256::new();
            let mut previous = 0;
            let mut matched = None;
            for (&len, entries) in index.by_length.range(..=tokens.len()) {
                extend_digest(&mut digest, &tokens[previous..len]);
                previous = len;
                let hash = digest.clone().finalize().into();
                if entries.contains_key(&hash) {
                    matched = Some((len, hash));
                }
            }
            let Some(key) = matched else { return Ok(None) };
            index.clock += 1;
            let clock = index.clock;
            let entry = index.get_mut(key).unwrap();
            entry.last_used = clock;
            match &entry.payload {
                Payload::Host(snapshot) => return Ok(Some(snapshot.clone())),
                Payload::Spill(file) => (key, Arc::clone(file)),
            }
        };
        file.read(key.0).map(Some)
    }

    pub(super) fn publish(
        &self,
        key: Key,
        serialized_bytes: usize,
        decode: &Decode,
        capture: impl FnOnce() -> Result<MappingState, Error>,
    ) -> Result<bool, Error> {
        let Some(estimate) = payload_bytes(serialized_bytes, decode.logits.len()) else {
            return Ok(false);
        };
        if key.0 == 0 || estimate > self.host_capacity {
            return Ok(false);
        }
        let _admission = self.admission.lock();
        if self.index.lock().get_mut(key).is_some() {
            return Ok(false);
        }
        if !self.make_host_room(estimate)? {
            return Ok(false);
        }
        let mapping = capture()?;
        if mapping.position != key.0 {
            return Err(Error::State(
                "shared snapshot position does not match prefix length".into(),
            ));
        }
        if mapping.bytes.capacity() != serialized_bytes || mapping.bytes.len() != serialized_bytes {
            return Err(Error::State(
                "snapshot export size changed after admission".into(),
            ));
        }
        let payload = Payload::Host((Arc::new(mapping), Arc::new(decode.clone())));
        let mut index = self.index.lock();
        index.clock += 1;
        let last_used = index.clock;
        index.insert(
            key,
            Entry {
                payload,
                bytes: estimate,
                last_used,
            },
        );
        Ok(true)
    }

    fn make_host_room(&self, bytes: usize) -> Result<bool, Error> {
        if bytes > self.host_capacity {
            return Ok(false);
        }
        loop {
            if self.index.lock().host_bytes <= self.host_capacity - bytes {
                return Ok(true);
            }
            if self.demote_one(true)? {
                continue;
            }
            let mut index = self.index.lock();
            let Some(key) = index.oldest(host_unpinned) else {
                return Ok(false);
            };
            // Drop large allocations without holding up readers.
            let evicted = index.remove(key);
            drop(index);
            drop(evicted);
        }
    }

    fn can_spill(&self, bytes: usize) -> bool {
        self.directory.is_some() && bytes <= self.spill_capacity
    }

    fn make_spill_room(&self, bytes: usize) -> Result<bool, Error> {
        debug_assert!(self.can_spill(bytes));
        let mut index = self.index.lock();
        while index.spill_bytes > self.spill_capacity - bytes {
            let Some(key) = index.oldest(
                |payload| matches!(payload, Payload::Spill(file) if Arc::strong_count(file) == 1),
            ) else {
                return Ok(false);
            };
            let evicted = index.remove(key);
            drop(index);
            let Payload::Spill(file) = &evicted.payload else {
                unreachable!()
            };
            let removed = fs::remove_file(&file.path);
            index = self.index.lock();
            if let Err(error) = removed {
                if error.kind() != std::io::ErrorKind::NotFound {
                    index.insert(key, evicted);
                    return Err(state_error(error));
                }
            }
        }
        Ok(true)
    }

    pub(super) fn demote_inactive(&self) -> Result<usize, Error> {
        if !self.can_spill(1) {
            return Ok(0);
        }
        let _admission = self.admission.lock();
        let mut demoted = 0;
        while self.demote_one(false)? {
            demoted += 1;
        }
        Ok(demoted)
    }

    // Explicit demotion does not evict already-spilled entries.
    fn demote_one(&self, replace_spills: bool) -> Result<bool, Error> {
        if !self.can_spill(1) {
            return Ok(false);
        }
        let (key, (mapping, decode), bytes) = {
            let mut index = self.index.lock();
            let available = if replace_spills {
                self.spill_capacity
            } else {
                self.spill_capacity - index.spill_bytes
            };
            let candidate = index.oldest(|payload| {
                host_unpinned(payload)
                    && matches!(payload, Payload::Host((mapping, decode))
                        if payload_bytes(mapping.bytes.len(), decode.logits.len())
                            .is_some_and(|bytes| bytes <= available))
            });
            let Some(key) = candidate else {
                return Ok(false);
            };
            let Payload::Host(snapshot) = &index.get_mut(key).unwrap().payload else {
                unreachable!()
            };
            let bytes = payload_bytes(snapshot.0.bytes.len(), snapshot.1.logits.len()).unwrap();
            (key, snapshot.clone(), bytes)
        };
        if replace_spills && !self.make_spill_room(bytes)? {
            return Ok(false);
        }
        let file = self.write_spill(&mapping, &decode)?;
        drop((mapping, decode));
        let mut index = self.index.lock();
        if !index
            .get_mut(key)
            .is_some_and(|entry| host_unpinned(&entry.payload))
        {
            // A reader may have borrowed the host state during the write.
            drop(index);
            fs::remove_file(file.path).map_err(state_error)?;
            return Ok(false);
        }
        let previous = index.remove(key);
        index.insert(
            key,
            Entry {
                payload: Payload::Spill(Arc::new(file)),
                bytes,
                last_used: previous.last_used,
            },
        );
        drop(index);
        drop(previous);
        Ok(true)
    }

    fn write_spill(&self, mapping: &MappingState, decode: &Decode) -> Result<Spill, Error> {
        let directory = self.directory.as_ref().unwrap();
        fs::create_dir_all(directory).map_err(state_error)?;
        let path = directory.join(uuid::Uuid::new_v4().to_string());
        let handle = File::create_new(&path).map_err(state_error)?;
        let write = || -> std::io::Result<()> {
            let mut writer = BufWriter::new(handle);
            writer.write_all(&mapping.bytes)?;
            for logit in &decode.logits {
                writer.write_all(&logit.to_le_bytes())?;
            }
            writer.flush()
        };
        if let Err(error) = write() {
            let _ = fs::remove_file(&path);
            return Err(state_error(error));
        }
        Ok(Spill {
            path,
            mapping_bytes: mapping.bytes.len(),
            logits_len: decode.logits.len(),
            token: decode.token,
        })
    }
}

impl Spill {
    fn read(&self, position: usize) -> Result<Snapshot, Error> {
        let mut reader = BufReader::new(File::open(&self.path).map_err(state_error)?);
        let mut bytes = vec![0; self.mapping_bytes];
        reader.read_exact(&mut bytes).map_err(state_error)?;
        let mut logits = Vec::with_capacity(self.logits_len);
        let mut bytes4 = [0; size_of::<f32>()];
        for _ in 0..self.logits_len {
            reader.read_exact(&mut bytes4).map_err(state_error)?;
            logits.push(f32::from_le_bytes(bytes4));
        }
        Ok((
            Arc::new(MappingState { bytes, position }),
            Arc::new(Decode {
                logits,
                token: self.token,
            }),
        ))
    }
}

impl Drop for SharedSnapshots {
    fn drop(&mut self) {
        if let Some(directory) = &self.directory {
            let _ = fs::remove_dir_all(directory);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(tokens: &[i32]) -> Key {
        SnapshotCursor::default().key(tokens)
    }

    fn publish(cache: &SharedSnapshots, tokens: &[i32]) -> bool {
        let decode = Decode {
            logits: vec![3.25, -4.0],
            token: 7,
        };
        cache
            .publish(key(tokens), 2, &decode, || {
                Ok(MappingState {
                    bytes: vec![1, 2],
                    position: tokens.len(),
                })
            })
            .unwrap()
    }

    #[test]
    fn longest_prefix_and_host_lru_include_logits() {
        let cache = SharedSnapshots::new(20, 0, None);
        assert!(publish(&cache, &[1]));
        assert!(publish(&cache, &[1, 2]));
        assert_eq!(cache.host_bytes(), 20);
        let (state, decode) = cache.lookup(&[1, 2, 3]).unwrap().unwrap();
        assert_eq!(state.position, 2);
        assert_eq!(decode.logits, [3.25, -4.0]);
        let (other, _) = cache.lookup(&[1, 2]).unwrap().unwrap();
        assert!(Arc::ptr_eq(&state, &other));
        assert!(
            !cache
                .publish(key(&[1, 2]), 2, &decode, || panic!("duplicate export"))
                .unwrap()
        );
        assert!(publish(&cache, &[3]));
        assert!(cache.lookup(&[1, 3]).unwrap().is_none());
        assert!(cache.lookup(&[1, 2, 3]).unwrap().is_some());
        assert_eq!(cache.host_bytes(), 20);
    }

    #[test]
    fn oversized_and_concurrent_duplicate_publications_skip_export() {
        use std::sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        };

        let cache = SharedSnapshots::new(10, 0, None);
        let decode = Decode {
            logits: vec![0.0; 2],
            token: 7,
        };
        assert!(
            !cache
                .publish(key(&[1]), 3, &decode, || panic!("oversized export"))
                .unwrap()
        );
        let barrier = Barrier::new(2);
        let captures = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let publish = || {
                barrier.wait();
                cache
                    .publish(key(&[1]), 2, &decode, || {
                        captures.fetch_add(1, Ordering::Relaxed);
                        Ok(MappingState {
                            bytes: vec![1, 2],
                            position: 1,
                        })
                    })
                    .unwrap()
            };
            let first = scope.spawn(publish);
            assert_ne!(publish(), first.join().unwrap());
        });
        assert_eq!(captures.load(Ordering::Relaxed), 1);
        assert_eq!(cache.host_bytes(), 10);
    }

    #[test]
    fn spills_bound_both_payloads_and_remove_files_on_eviction_and_drop() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir(&root).unwrap();
        let cache = SharedSnapshots::new(10, 10, Some(root.clone()));
        assert!(publish(&cache, &[1]));
        assert_eq!(cache.demote_inactive().unwrap(), 1);
        assert_eq!(cache.host_bytes(), 0);
        let (mapping, decode) = cache.lookup(&[1, 9]).unwrap().unwrap();
        assert_eq!(mapping.position, 1);
        assert_eq!(mapping.bytes, [1, 2]);
        assert_eq!(decode.logits, [3.25, -4.0]);
        assert_eq!(decode.token, 7);
        assert!(publish(&cache, &[2]));
        let held = cache.lookup(&[2]).unwrap().unwrap();
        assert!(
            !cache
                .publish(key(&[3]), 2, &decode, || panic!("pinned capacity export"))
                .unwrap()
        );
        drop(held);
        assert!(publish(&cache, &[3]));
        assert!(cache.lookup(&[1]).unwrap().is_none());
        let directory = cache.directory.as_ref().unwrap();
        let files: Vec<_> = fs::read_dir(directory)
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].metadata().unwrap().len(), 10);
        assert_eq!(cache.index.lock().spill_bytes, 10);
        drop(cache);
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        fs::remove_dir(root).unwrap();
    }
}
