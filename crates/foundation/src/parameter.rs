use std::fmt;

/// Identity of the coherent parameters used by a batch executor.
///
/// This is a version label, not ownership of an executable snapshot. The executor
/// must keep the corresponding weights alive and coordinate any replacement.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ParameterVersion(u64);

impl ParameterVersion {
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Artifact scalar metadata, independent of backend storage or kernel support.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum ScalarType {
    F16,
    Bf16,
    F32,
    F64,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Bool,
    Named(String),
}

impl ScalarType {
    /// Byte width of a built-in scalar; a name alone has no defined width.
    #[must_use]
    pub const fn byte_width(&self) -> Option<u64> {
        match self {
            Self::I8 | Self::U8 | Self::Bool => Some(1),
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => Some(2),
            Self::F32 | Self::I32 | Self::U32 => Some(4),
            Self::F64 | Self::I64 | Self::U64 => Some(8),
            Self::Named(_) => None,
        }
    }
}

impl fmt::Display for ScalarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::Bool => "bool",
            Self::Named(name) => name,
        })
    }
}
