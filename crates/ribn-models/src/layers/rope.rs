//! Rotary position embedding layers (standard and proportional).

use ribn_core::{DeviceSlice, Result, RopeSpec, TensorViewMut};

use crate::layers::LayerCtx;

/// Rotary frequency layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RopeMode {
    /// Conventional `RoPE`: `inv_freq[j] = 1 / theta^(2j / rotary_dim)` over `rotary_dim` channels.
    #[default]
    Standard,
    /// Proportional `RoPE`: the exponent uses the *full* `head_dim` while only the leading
    /// `rotary_dim` channels rotate, so partial rotation is expressed as frequency compression
    /// rather than a shorter contiguous head (Gemma 4 global attention).
    Proportional,
}

/// One rotary layer applied in place to a packed `[tokens, heads * head_dim]` query or key tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeLayer {
    head_dim: u32,
    rotary_dim: u32,
    theta: f32,
    mode: RopeMode,
    interleaved: bool,
}

impl RopeLayer {
    /// Build a rotary layer over `head_dim`-wide heads rotating `rotary_dim` channels.
    #[must_use]
    pub const fn new(
        head_dim: u32,
        rotary_dim: u32,
        theta: f32,
        mode: RopeMode,
        interleaved: bool,
    ) -> Self {
        Self {
            head_dim,
            rotary_dim,
            theta,
            mode,
            interleaved,
        }
    }

    /// Full head width in channels.
    #[must_use]
    pub const fn head_dim(&self) -> u32 {
        self.head_dim
    }

    /// Rotating channel count.
    #[must_use]
    pub const fn rotary_dim(&self) -> u32 {
        self.rotary_dim
    }

    /// Base theta.
    #[must_use]
    pub const fn theta(&self) -> f32 {
        self.theta
    }

    /// Frequency layout.
    #[must_use]
    pub const fn mode(&self) -> RopeMode {
        self.mode
    }

    /// Portable op specification.
    #[must_use]
    pub const fn spec(&self) -> RopeSpec {
        RopeSpec {
            head_dim: self.head_dim,
            rotary_dim: self.rotary_dim,
            theta: self.theta,
            proportional: matches!(self.mode, RopeMode::Proportional),
            interleaved: self.interleaved,
        }
    }

    /// Rotate `qk` in place using one absolute position per token row.
    ///
    /// # Errors
    /// Propagates backend execution failures.
    pub fn apply(
        &self,
        ctx: &mut LayerCtx<'_>,
        qk: &TensorViewMut,
        positions: DeviceSlice<u32>,
    ) -> Result<()> {
        ctx.ops().rope(qk, positions, self.spec())
    }
}
