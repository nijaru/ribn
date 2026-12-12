use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ribn_core::{
    DType, ResidencyClass, Result, SafeTensorsProvider, TensorMeta, TensorProvider, WeightFormat,
    WeightStore,
};

struct RowOnly {
    meta: TensorMeta,
    reads: Arc<AtomicUsize>,
}

impl TensorProvider for RowOnly {
    fn list_tensors(&self) -> &[TensorMeta] {
        std::slice::from_ref(&self.meta)
    }

    fn read_tensor_into(&self, _: &str, _: &mut [u8]) -> Result<()> {
        panic!("lookup must not materialize the table")
    }

    fn mmap_tensor(&self, _: &str) -> Result<Option<&[u8]>> {
        panic!("lookup must not request an eager mapping")
    }

    fn read_range(&self, name: &str, offset: usize, dst: &mut [u8]) -> Result<()> {
        assert_eq!(name, self.meta.name);
        assert_eq!(offset, self.meta.byte_len - 256);
        assert_eq!(dst.len(), 256);
        self.reads.fetch_add(1, Ordering::Relaxed);
        dst.fill(42);
        Ok(())
    }
}

#[test]
fn large_table_reads_only_the_requested_row_and_retains_its_source() {
    let reads = Arc::new(AtomicUsize::new(0));
    let rows = 32_000_000;
    let source = RowOnly {
        meta: TensorMeta {
            name: "table".into(),
            shape: vec![rows, 128],
            format: WeightFormat::Dense(DType::Bf16),
            byte_len: rows * 256,
        },
        reads: reads.clone(),
    };
    let mut store =
        WeightStore::load_from_provider(source, |_| ResidencyClass::HostLookup).unwrap();
    assert_eq!(store.bytes_for_residency(ResidencyClass::PinnedDevice), 0);
    assert_eq!(
        store.bytes_for_residency(ResidencyClass::HostLookup),
        rows * 256
    );
    assert!(store.take("table").is_none());
    assert!(store.get("table").is_none());
    let table = store.host_table("table").unwrap().clone();
    drop(store);
    let mut row = [0; 256];
    assert!(table.read_row(rows, &mut row).is_err());
    assert!(table.read_row(usize::MAX, &mut row).is_err());
    assert!(table.read_row(0, &mut row[..255]).is_err());
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    table.read_row(rows - 1, &mut row).unwrap();
    assert_eq!(reads.load(Ordering::Relaxed), 1);
    assert_eq!(row, [42; 256]);
    drop(table);
    assert_eq!(Arc::strong_count(&reads), 1);
}

#[test]
fn mixed_placement_reads_relative_to_the_tensor_in_an_open_shard() {
    let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let staging = [0u8; 8];
    let tensors = BTreeMap::from([
        (
            "a_device",
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![4], &staging)
                .unwrap(),
        ),
        (
            "z_table",
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![2, 2], &data)
                .unwrap(),
        ),
    ]);
    let bytes = safetensors::serialize(tensors, None).unwrap();
    let invalid = SafeTensorsProvider::from_bytes(bytes.clone()).unwrap();
    assert!(WeightStore::load_from_provider(invalid, |_| ResidencyClass::HostLookup).is_err());
    let path =
        std::env::temp_dir().join(format!("ribn-placement-{}.safetensors", std::process::id()));
    let mut file = std::fs::File::create_new(&path).unwrap();
    file.write_all(&bytes).unwrap();
    drop(file);
    let source = SafeTensorsProvider::open_files(std::slice::from_ref(&path));
    std::fs::remove_file(path).unwrap();
    for provider in [
        source.unwrap(),
        SafeTensorsProvider::from_bytes(bytes).unwrap(),
    ] {
        assert!(provider.read_range("a_device", 7, &mut [0; 2]).is_err());
        let mut store =
            WeightStore::load_from_provider(provider, |meta| match meta.name.as_str() {
                "z_table" => ResidencyClass::HostLookup,
                _ => ResidencyClass::PinnedDevice,
            })
            .unwrap();
        assert_eq!(store.len(), 2);
        assert_eq!(store.total_bytes(), 16);
        assert_eq!(store.take("a_device").unwrap().data.as_ref(), &staging);
        assert_eq!(store.total_bytes(), 8);
        let table = store.host_table("z_table").unwrap();
        let mut row = vec![0; table.row_bytes()];
        assert!(table.read_iq4_nl(0, &mut row, &mut []).is_err());
        table.read_row(1, &mut row).unwrap();
        assert_eq!(row, data[4..]);
        table.read_row(0, &mut row).unwrap();
        assert_eq!(row, data[..4]);
    }
}
