use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPrecision {
    Fp16,
    Fp8,
    Int8,
    K8v4,
    #[serde(rename = "q4_0")]
    Q4_0,
}

/// The geometry of the cached attention layers, not the total transformer depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvGeometry {
    pub layers: u32,
    pub heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    /// Fixed allocations supplied by the model, e.g. recurrent state.
    pub fixed_bytes: u64,
}

impl KvPrecision {
    /// Nominal bytes per K/V pair including block scales, excluding row padding.
    /// Budgeting uses `footprint_bytes` so partial blocks are charged in full.
    pub fn bytes_per_element_pair(self) -> f64 {
        let ((kb, kw), (vb, vw)) = self.layout();
        f64::from(kb) / f64::from(kw) + f64::from(vb) / f64::from(vw)
    }

    /// W1A logical storage layout, not CUDA allocator rounding or scratch.
    fn layout(self) -> ((u32, u32), (u32, u32)) {
        match self {
            Self::Fp16 => ((2, 1), (2, 1)),
            Self::Fp8 => ((1, 1), (1, 1)),
            // Basalt KV_Q8_GROUP is 64 int8 codes and one FP16 scale.
            Self::Int8 => ((66, 64), (66, 64)),
            Self::K8v4 => ((66, 64), (18, 32)),
            Self::Q4_0 => ((18, 32), (18, 32)),
        }
    }

    pub fn footprint_bytes(self, geometry: KvGeometry, context_tokens: u32) -> Option<u64> {
        let ((kb, kw), (vb, vw)) = self.layout();
        let keys = u64::from(geometry.key_head_dim.div_ceil(kw)) * u64::from(kb);
        let values = u64::from(geometry.value_head_dim.div_ceil(vw)) * u64::from(vb);
        (keys + values)
            .checked_mul(u64::from(geometry.heads))?
            .checked_mul(u64::from(geometry.layers))?
            .checked_mul(u64::from(context_tokens))?
            .checked_add(geometry.fixed_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precision_pair_costs() {
        let geometry = KvGeometry {
            layers: 1,
            heads: 1,
            key_head_dim: 512,
            value_head_dim: 512,
            fixed_bytes: 0,
        };
        for (precision, bytes) in [
            (KvPrecision::Fp16, 2048),
            (KvPrecision::Fp8, 1024),
            (KvPrecision::Int8, 1056),
            (KvPrecision::K8v4, 816),
            (KvPrecision::Q4_0, 576),
        ] {
            assert_eq!(precision.footprint_bytes(geometry, 1), Some(bytes));
            assert_eq!(
                precision.bytes_per_element_pair() * 512.0,
                f64::from(bytes as u32)
            );
        }
    }

    #[test]
    fn rounds_key_and_value_rows_independently() {
        let geometry = KvGeometry {
            layers: 2,
            heads: 3,
            key_head_dim: 65,
            value_head_dim: 33,
            fixed_bytes: 7,
        };
        assert_eq!(
            KvPrecision::K8v4.footprint_bytes(geometry, 5),
            Some((132 + 36) * 30 + 7)
        );
    }

    #[test]
    fn overflow_is_not_a_small_allocation() {
        let geometry = KvGeometry {
            layers: u32::MAX,
            heads: u32::MAX,
            key_head_dim: u32::MAX,
            value_head_dim: u32::MAX,
            fixed_bytes: u64::MAX,
        };
        assert_eq!(KvPrecision::Fp16.footprint_bytes(geometry, u32::MAX), None);
    }
}
