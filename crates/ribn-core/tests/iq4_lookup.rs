use ribn_core::{HostTable, ResidencyClass, WeightStore};
use std::fs::{self, File};
use std::io::Write;

const NAME: &str = "per_layer_token_embd.weight";

#[test]
fn split_iq4_lookup_matches_gguf_and_rejects_bad_shards() {
    // Pinned Unsloth shard-2 directory with row count reduced to three.
    let mut bytes = Vec::from(
        *b"GGUF\x03\0\0\0\x01\0\0\0\0\0\0\0\x03\0\0\0\0\0\0\0\
        \x08\0\0\0\0\0\0\0split.no\x02\0\0\0\x01\0\
        \x0b\0\0\0\0\0\0\0split.count\x02\0\0\0\x02\0\
        \x13\0\0\0\0\0\0\0split.tensors.count\x05\0\0\0\x90\x03\0\0\
        \x1b\0\0\0\0\0\0\0per_layer_token_embd.weight\x02\0\0\0\
        \x80\0\0\0\0\0\0\0\x03\0\0\0\0\0\0\0\x14\0\0\0\0\0\0\0\0\0\0\0",
    );
    bytes.resize(192 + 72, 0);
    for scale in [0xb800u16, 0x3c00, 1, 0x8000] {
        bytes.extend(scale.to_le_bytes());
        bytes.extend((0..16u8).map(|i| i.wrapping_mul(29).wrapping_add(13)));
    }
    bytes.resize(192 + 3 * 72, 0);
    *bytes.last_mut().unwrap() = 255;
    bytes[192 + 2 * 72 + 55] = 0x7e;
    let path = std::env::temp_dir().join(format!("ribn-iq4-{}.gguf", std::process::id()));
    let mut file = File::create_new(&path).unwrap();
    file.write_all(&bytes).unwrap();
    let open = |shape| HostTable::open_iq4_nl_shard(&path, NAME, shape, 912);
    for shape in [[0, 128], [3, 127], [usize::MAX, 128], [128, 3], [3, 64]] {
        assert!(open(shape).is_err());
    }
    for pos in [0, 4, 8, 16, 44, 69, 102, 114, 141, 145, 153, 161, 165] {
        bytes[pos] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(open([3, 128]).is_err(), "directory byte {pos}");
        bytes[pos] ^= 1;
    }
    fs::write(&path, &bytes).unwrap();
    let mut store = WeightStore::new();
    store.insert_host_table(open([3, 128]).unwrap()).unwrap();
    assert!(store.take(NAME).is_none());
    assert_eq!(store.bytes_for_residency(ResidencyClass::HostLookup), 216);
    let table = store.host_table(NAME).unwrap().clone();
    drop(store);
    assert_eq!((table.rows(), table.row_bytes()), (3, 72));
    let mut packed = [0; 72];
    let mut out = [0.; 128];
    assert!(table.read_iq4_nl(3, &mut packed, &mut out).is_err());
    assert!(table.read_iq4_nl(1, &mut packed[..71], &mut out).is_err());
    assert!(table.read_iq4_nl(1, &mut packed, &mut out[..127]).is_err());
    table.read_iq4_nl(1, &mut packed, &mut out).unwrap();
    // gguf 0.19.0 IQ4_NL.dequantize_blocks, first block (scale -0.5).
    let expected = [
        -34.5f32, -12.5, 5., 24.5, 52., -44.5, -19., -0.5, 17.5, 41.5, -56.5, -26.5, -6.5, 11.,
        32.5, 63.5, 63.5, 41.5, 24.5, 11., -0.5, -6.5, -19., -34.5, -56.5, 52., 41.5, 24.5, 11.,
        -0.5, -12.5, -26.5,
    ];
    for (block, factor) in out
        .as_chunks::<32>()
        .0
        .iter()
        .zip([1., -2., -2f32.powi(-23), 0.])
    {
        for (&v, x) in block.iter().zip(expected) {
            assert_eq!(v.to_bits(), (x * factor).to_bits());
        }
    }
    let before = out.map(f32::to_bits);
    assert!(table.read_iq4_nl(2, &mut packed, &mut out).is_err());
    assert_eq!(before, out.map(f32::to_bits));
    file.set_len(192 + 215).unwrap();
    assert!(open([3, 128]).is_err());
    assert!(table.read_row(2, &mut packed).is_err());
    fs::remove_file(path).unwrap();
}
