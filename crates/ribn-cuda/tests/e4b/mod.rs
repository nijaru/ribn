//! Frozen input and CPU continuation shared by the fresh-process and live parity gates.

use std::path::PathBuf;

pub const PROMPT: [u32; 16] = [
    2, 106, 1645, 1088, 776, 1234, 2345, 1187, 392, 512, 777, 42, 9001, 31_337, 262, 7,
];
// Keep the cold path free of CPU inference; real_model_parity validates this fixture.
pub const EXPECTED_FIRST_TOKENS: [u32; 3] = [507, 236_743, 478];

pub fn snapshot_dir() -> PathBuf {
    if let Ok(path) = std::env::var("RIBN_GEMMA4_E4B") {
        return PathBuf::from(path);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/nick".to_owned());
    let base =
        PathBuf::from(home).join(".cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&base)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", base.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();
    entries
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("no snapshot under {}", base.display()))
}
