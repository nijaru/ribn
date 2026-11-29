//! Weight metadata and bounded scalar streams shared by format and backend owners.

use std::fmt;

use crate::ScalarType;

/// Metadata for one weight tensor's scalar view, not its encoded payload.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct WeightTensorSpec {
    name: String,
    dimensions: Vec<u64>,
    dtype: ScalarType,
    element_count: u64,
}

impl WeightTensorSpec {
    /// # Errors
    ///
    /// Returns [`WeightSpecError`] when the name or shape is invalid or the
    /// element count overflows.
    pub fn new(
        name: impl Into<String>,
        dimensions: Vec<u64>,
        dtype: ScalarType,
    ) -> Result<Self, WeightSpecError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(WeightSpecError::EmptyName);
        }
        if dimensions.is_empty() {
            return Err(WeightSpecError::EmptyShape);
        }
        if dimensions.contains(&0) {
            return Err(WeightSpecError::ZeroDimension);
        }
        let element_count = dimensions
            .iter()
            .try_fold(1_u64, |count, dimension| count.checked_mul(*dimension))
            .ok_or(WeightSpecError::ElementCountOverflow)?;
        Ok(Self {
            name,
            dimensions,
            dtype,
            element_count,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Dimensions describe the tensor's scalar ordering. A format adapter must
    /// not silently present serialized dimensions as a different layout.
    #[must_use]
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }

    #[must_use]
    pub const fn dtype(&self) -> &ScalarType {
        &self.dtype
    }

    #[must_use]
    pub const fn element_count(&self) -> u64 {
        self.element_count
    }

    /// Scalar-view bytes, or `None` if the width is unknown or the size overflows.
    #[must_use]
    pub fn byte_size(&self) -> Option<u64> {
        self.element_count.checked_mul(self.dtype.byte_width()?)
    }
}

/// A bounded source of canonical F32 tensor blocks.
///
/// The spec declares `ScalarType::F32` and the dimensions in stream order and
/// must stay fixed for the life of the stream. Implementations must return
/// exactly `spec().element_count()` values in that order before returning `None`.
/// Blocks may be any non-zero size; consumers enforce the declared total and
/// own the destination allocation.
pub trait F32BlockStream {
    type Error;

    fn spec(&self) -> &WeightTensorSpec;

    /// Return the next non-empty block, or `None` after the declared tensor is
    /// exhausted.
    ///
    /// # Errors
    ///
    /// Returns the source-specific error when the next block cannot be read or
    /// decoded.
    fn next_block(&mut self) -> Result<Option<Vec<f32>>, Self::Error>;
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum WeightSpecError {
    EmptyName,
    EmptyShape,
    ZeroDimension,
    ElementCountOverflow,
}

impl fmt::Display for WeightSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => f.write_str("weight tensor name must not be empty"),
            Self::EmptyShape => f.write_str("weight tensor shape must not be empty"),
            Self::ZeroDimension => f.write_str("weight tensor dimensions must be non-zero"),
            Self::ElementCountOverflow => f.write_str("weight tensor element count overflowed"),
        }
    }
}

impl std::error::Error for WeightSpecError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_spec_rejects_invalid_names_and_shapes() {
        for (name, dimensions, error) in [
            (" \t", vec![1], WeightSpecError::EmptyName),
            ("weight", vec![], WeightSpecError::EmptyShape),
            ("weight", vec![2, 0], WeightSpecError::ZeroDimension),
            (
                "weight",
                vec![u64::MAX, 2],
                WeightSpecError::ElementCountOverflow,
            ),
        ] {
            assert_eq!(
                WeightTensorSpec::new(name, dimensions, ScalarType::F32),
                Err(error)
            );
        }
    }

    #[test]
    fn weight_spec_sizes_the_declared_scalar_view_without_wrapping() {
        for (dtype, bytes) in [
            (ScalarType::F16, 12),
            (ScalarType::Bf16, 12),
            (ScalarType::F32, 24),
            (ScalarType::I8, 6),
            (ScalarType::U8, 6),
        ] {
            let spec = WeightTensorSpec::new("weight", vec![2, 3], dtype.clone()).unwrap();
            assert_eq!(spec.dtype(), &dtype);
            assert_eq!(spec.dimensions(), [2, 3]);
            assert_eq!(spec.element_count(), 6);
            assert_eq!(spec.byte_size(), Some(bytes));
        }
        let overflowing = WeightTensorSpec::new("large", vec![u64::MAX], ScalarType::F32).unwrap();
        assert_eq!(overflowing.byte_size(), None);
        let unknown =
            WeightTensorSpec::new("unknown", vec![2], ScalarType::Named("opaque".into())).unwrap();
        assert_eq!(unknown.byte_size(), None);
    }
}
