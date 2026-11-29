//! Bind each active parameter's retained readers to one resident Metal layout.

use super::{Gemma4MetalQuant, ModelWideWeights};
use crate::{
    Gemma4Config, Gemma4Error, Gemma4Source, Gemma4SourceEncoding, ParameterId, ParameterPayload,
    StoredParameter,
};
use engine_metal::{METAL_QUANT_GROUP_SIZE, MetalBf16Error, MetalBf16Executor, MetalQuantKind};
use ribn_safetensors::ArtifactReader;
use std::collections::BTreeMap;

pub(super) struct WeightPlan<'a> {
    parameters: Vec<ParameterPlan<'a>>,
    config: &'a Gemma4Config,
    pub(super) bytes: u64,
}

struct ParameterPlan<'a> {
    id: ParameterId,
    name: &'a str,
    bytes: usize,
    binding: WeightBinding<'a>,
}

enum WeightBinding<'a> {
    Bf16(&'a ArtifactReader),
    OnlineAffine {
        rows: usize,
        cols: usize,
        kind: MetalQuantKind,
        reader: &'a ArtifactReader,
    },
    NativeAffine {
        rows: usize,
        cols: usize,
        kind: MetalQuantKind,
        packed: &'a ArtifactReader,
        scales: &'a ArtifactReader,
        biases: &'a ArtifactReader,
    },
}

impl<'a> ParameterPlan<'a> {
    fn new(
        id: ParameterId,
        parameter: &'a StoredParameter,
        online_kind: Option<MetalQuantKind>,
    ) -> Result<Self, Gemma4Error> {
        let spec = parameter.spec();
        let name = spec.name.as_str();
        let shape = spec.shape.as_slice();
        let (binding, resident_bytes) = match parameter.payload() {
            ParameterPayload::Bf16(reader) => {
                if let Some(kind) = online_kind
                    && let &[rows, cols] = shape
                    && cols.is_multiple_of(METAL_QUANT_GROUP_SIZE)
                {
                    (
                        WeightBinding::OnlineAffine {
                            rows,
                            cols,
                            kind,
                            reader,
                        },
                        quant_bytes(name, rows, cols, kind)?,
                    )
                } else {
                    let bytes = spec.byte_len()?;
                    if bytes == 0 || isize::try_from(bytes).is_err() {
                        return Err(Gemma4Error::new(
                            name,
                            "BF16 Metal buffer length exceeds host limits or is empty",
                        ));
                    }
                    (WeightBinding::Bf16(reader), bytes)
                }
            }
            ParameterPayload::AffineGroup64 {
                bits,
                packed,
                scales,
                biases,
            } => {
                let kind = match bits {
                    4 => MetalQuantKind::Q4,
                    8 => MetalQuantKind::Q8,
                    other => {
                        return Err(Gemma4Error::new(
                            name,
                            format!("unsupported pre-quantized bit width {other}"),
                        ));
                    }
                };
                let &[rows, cols] = shape else {
                    return Err(Gemma4Error::new(
                        name,
                        "pre-quantized weight must be rank 2",
                    ));
                };
                (
                    WeightBinding::NativeAffine {
                        rows,
                        cols,
                        kind,
                        packed,
                        scales,
                        biases,
                    },
                    quant_bytes(name, rows, cols, kind)?,
                )
            }
        };
        if !matches!(binding, WeightBinding::OnlineAffine { .. })
            && resident_bytes != parameter.encoded_bytes()
        {
            return Err(Gemma4Error::new(
                name,
                "encoded and resident weight bytes disagree",
            ));
        }
        Ok(Self {
            id,
            name,
            bytes: resident_bytes,
            binding,
        })
    }
}

impl<'a> WeightPlan<'a> {
    pub(super) fn new(
        source: &'a Gemma4Source,
        policy: Gemma4MetalQuant,
    ) -> Result<Self, Gemma4Error> {
        let encoding = source.encoding();
        Gemma4MetalQuant::resolve_for_source(Some(policy), encoding)?;
        let online_kind = match (encoding, policy) {
            (Gemma4SourceEncoding::Bf16, Gemma4MetalQuant::Q4) => Some(MetalQuantKind::Q4),
            (Gemma4SourceEncoding::Bf16, Gemma4MetalQuant::Q8) => Some(MetalQuantKind::Q8),
            _ => None,
        };
        let mut parameters = Vec::with_capacity(source.parameters().len());
        let mut bytes = 0_u64;
        let mut online_conversion = false;
        for (&id, parameter) in source.parameters() {
            let plan = ParameterPlan::new(id, parameter, online_kind)?;
            online_conversion |= matches!(plan.binding, WeightBinding::OnlineAffine { .. });
            let entry_bytes = u64::try_from(plan.bytes)
                .map_err(|_| Gemma4Error::new(plan.name, "resident weight bytes exceed u64"))?;
            bytes = bytes
                .checked_add(entry_bytes)
                .ok_or_else(|| Gemma4Error::new("Metal weight", "total bytes overflow"))?;
            parameters.push(plan);
        }

        if !online_conversion {
            let expected = u64::try_from(source.encoded_bytes())
                .map_err(|_| Gemma4Error::new("Metal weight", "source bytes exceed u64"))?;
            if bytes != expected {
                return Err(Gemma4Error::new("Metal weight", "inventory bytes disagree"));
            }
        }

        Ok(Self {
            parameters,
            config: source.config(),
            bytes,
        })
    }

    pub(super) fn materialize(
        self,
        executor: &MetalBf16Executor,
    ) -> Result<ModelWideWeights, Gemma4Error> {
        let mut bf16 = BTreeMap::new();
        let mut quant = BTreeMap::new();
        for ParameterPlan {
            id,
            name,
            bytes,
            binding,
        } in self.parameters
        {
            let upload_error = |error: MetalBf16Error| Gemma4Error::new(name, error.to_string());
            let weight = match binding {
                WeightBinding::Bf16(reader) => {
                    let elements = bytes / size_of::<u16>();
                    let buffer = executor
                        .read_bf16(elements, &mut reader.clone())
                        .map_err(upload_error)?;
                    debug_assert_eq!(buffer.elements(), elements);
                    bf16.insert(id, buffer);
                    continue;
                }
                WeightBinding::OnlineAffine {
                    rows,
                    cols,
                    kind,
                    reader,
                } => executor.read_quantized_bf16(rows, cols, kind, &mut reader.clone()),
                WeightBinding::NativeAffine {
                    rows,
                    cols,
                    kind,
                    packed,
                    scales,
                    biases,
                } => executor.read_prequantized(
                    rows,
                    cols,
                    kind,
                    &mut packed.clone(),
                    &mut scales.clone(),
                    &mut biases.clone(),
                ),
            }
            .map_err(upload_error)?;
            debug_assert_eq!(weight.bytes(), bytes);
            quant.insert(id, weight);
        }

        Ok(ModelWideWeights {
            bf16,
            quant,
            bytes: self.bytes,
            config: self.config.clone(),
        })
    }
}

fn quant_bytes(
    name: &str,
    rows: usize,
    cols: usize,
    kind: MetalQuantKind,
) -> Result<usize, Gemma4Error> {
    kind.resident_bytes(rows, cols)
        .map_err(|error| Gemma4Error::new(name, error.to_string()))
}
