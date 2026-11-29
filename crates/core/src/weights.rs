//! Binding of prepared weight tensors to a backend device.

use std::fmt;

use ribn_foundation::WeightTensorSpec;

use crate::device::DeviceId;

/// Device association for a prepared set of weight tensors.
/// Physical buffers remain owned by the selected backend.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct WeightBinding {
    device: DeviceId,
    tensors: Vec<WeightTensorSpec>,
}

impl WeightBinding {
    /// # Errors
    ///
    /// Returns [`WeightBindingError::DuplicateTensor`] when two entries have
    /// the same tensor name.
    pub fn new(
        device: DeviceId,
        tensors: Vec<WeightTensorSpec>,
    ) -> Result<Self, WeightBindingError> {
        for (index, tensor) in tensors.iter().enumerate() {
            if tensors[..index]
                .iter()
                .any(|previous| previous.name() == tensor.name())
            {
                return Err(WeightBindingError::DuplicateTensor(
                    tensor.name().to_owned(),
                ));
            }
        }
        Ok(Self { device, tensors })
    }

    #[must_use]
    pub const fn empty(device: DeviceId) -> Self {
        Self {
            device,
            tensors: Vec::new(),
        }
    }

    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub fn tensors(&self) -> &[WeightTensorSpec] {
        &self.tensors
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&WeightTensorSpec> {
        self.tensors.iter().find(|tensor| tensor.name() == name)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum WeightBindingError {
    DuplicateTensor(String),
}

impl fmt::Display for WeightBindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateTensor(name) => {
                write!(f, "weight binding contains duplicate tensor {name:?}")
            }
        }
    }
}

impl std::error::Error for WeightBindingError {}
