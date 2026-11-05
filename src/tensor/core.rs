//! Tensor struct implementation

use std::sync::Arc;

use super::dtype::DType;
use super::error::TensorError;
use super::storage::TensorStorage;

/// Fold `shape` into a total element count using checked multiplication.
///
/// Tensor shapes are frequently derived from untrusted metadata (GGUF
/// key/value pairs, HuggingFace `config.json` fields) that this crate does
/// not otherwise bound pairwise. A plain `shape.iter().product()` wraps
/// silently in a release build when the true product exceeds `usize::MAX`,
/// which can turn a huge logical shape into a small `numel` — undersizing
/// the backing allocation while callers keep indexing it by the large
/// logical shape (CWE-190, integer-overflow-to-out-of-bounds). Every
/// constructor below must go through this instead of a bare `.product()`.
fn checked_numel(shape: &[usize]) -> Option<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
}

/// Compute strides from shape (row-major order)
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return vec![];
    }
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// A multi-dimensional tensor with typed storage
#[derive(Debug, Clone)]
pub struct Tensor {
    storage: TensorStorage,
    shape: Vec<usize>,
    strides: Vec<usize>,
    dtype: DType,
    offset: usize,
    /// Optional name for GPU weight lookup
    name: Option<String>,
}

/// An owned copy of `bytes` whose byte `inner` lands on an `align`-aligned
/// address, as `(storage, start)` with `bytes` copied to `start..`. A
/// `Vec<u8>` is only promised 1-byte alignment, so the copy is placed at the
/// right position inside a buffer `align - 1` bytes larger: aligned under
/// any allocator. Every owned copy a tensor makes of its bytes (a
/// misaligned view, copy-on-write, a view materialized by `reshape` or
/// `contiguous`) goes through this, so none loses the alignment.
fn aligned_copy(bytes: &[u8], align: usize, inner: usize) -> (TensorStorage, usize) {
    let mut buf = vec![0u8; bytes.len() + align - 1];
    let base = buf.as_ptr() as usize;
    let start = (align - (base + inner) % align) % align;
    buf[start..start + bytes.len()].copy_from_slice(bytes);
    (TensorStorage::owned(buf), start)
}

/// The alignment a typed slice of `dtype`'s elements needs: the element
/// type's own alignment for the plain numeric types the accessors cast to,
/// and 1 for block-quantized types (read as bytes).
fn element_align(dtype: DType) -> usize {
    match dtype {
        DType::F64 | DType::I64 => 8,
        DType::F32 | DType::I32 => 4,
        DType::F16 | DType::BF16 | DType::I16 => 2,
        _ => 1,
    }
}

impl Tensor {
    /// Create a new tensor from raw data bytes with the given shape and dtype
    pub fn new(data: Vec<u8>, shape: Vec<usize>, dtype: DType) -> Result<Self, TensorError> {
        let numel = checked_numel(&shape).ok_or(TensorError::SizeMismatch {
            expected: usize::MAX,
            got: data.len(),
        })?;
        let expected_size = dtype.size_for_elements(numel);

        if data.len() != expected_size {
            return Err(TensorError::SizeMismatch {
                expected: expected_size,
                got: data.len(),
            });
        }

        let strides = compute_strides(&shape);

        Ok(Self {
            storage: TensorStorage::owned(data),
            shape,
            strides,
            dtype,
            offset: 0,
            name: None,
        })
    }

    /// Create a tensor from existing storage
    ///
    /// # Safety
    /// The storage must contain valid data for the given shape and dtype.
    /// The offset + size must not exceed the storage length.
    pub unsafe fn from_storage(
        storage: TensorStorage,
        shape: Vec<usize>,
        dtype: DType,
        offset: usize,
    ) -> Result<Self, TensorError> {
        let numel = checked_numel(&shape).ok_or(TensorError::SizeMismatch {
            expected: usize::MAX,
            got: storage.len(),
        })?;
        let required_size = dtype.size_for_elements(numel);

        if offset + required_size > storage.len() {
            return Err(TensorError::SizeMismatch {
                expected: offset + required_size,
                got: storage.len(),
            });
        }

        // A zero-copy view (into a mmap, say) can start at an offset that is
        // not aligned for the element type: safetensors does not align each
        // tensor, so one after an odd-length tensor is misaligned. The typed
        // accessors refuse a misaligned slice (it would be undefined
        // behaviour), so such a view takes an owned, aligned copy of its
        // span here instead -- a copy only for the misaligned case.
        let align = element_align(dtype);
        let (storage, offset) = match storage {
            TensorStorage::View { data, .. }
                if !(data as usize).wrapping_add(offset).is_multiple_of(align) =>
            {
                let span = &storage.as_bytes()[offset..offset + required_size];
                aligned_copy(span, align, 0)
            }
            other => (other, offset),
        };

        let strides = compute_strides(&shape);

        Ok(Self {
            storage,
            shape,
            strides,
            dtype,
            offset,
            name: None,
        })
    }

    /// Create a tensor filled with zeros
    ///
    /// # Panics
    /// Panics if `shape`'s element count overflows `usize`. `zeros` is an
    /// infallible constructor called from hundreds of call sites across the
    /// crate with statically-known or config-derived shapes, so it cannot
    /// grow a `Result`-returning signature here without a crate-wide
    /// breaking change; every value that reaches this function is expected
    /// to already be bounded by its caller (e.g. the `MAX_INDEX_HEAD_DIM` /
    /// `MAX_HF_SEQ_LEN` ceilings in `hf_config.rs`/`loader.rs`). This panic
    /// exists purely so a shape that slips past those bounds fails loudly
    /// here instead of silently wrapping to an undersized allocation
    /// (CWE-190) that a caller then indexes out of bounds.
    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Self {
        let numel = checked_numel(&shape).unwrap_or_else(|| {
            panic!("Tensor::zeros: shape {shape:?} overflows usize when computing element count")
        });
        let size = dtype.size_for_elements(numel);
        let data = vec![0u8; size];
        let strides = compute_strides(&shape);

        Self {
            storage: TensorStorage::owned(data),
            shape,
            strides,
            dtype,
            offset: 0,
            name: None,
        }
    }

    /// Create a tensor from f32 data
    pub fn from_f32(data: &[f32], shape: Vec<usize>) -> Result<Self, TensorError> {
        let numel = checked_numel(&shape).ok_or(TensorError::ShapeMismatch {
            expected: usize::MAX,
            got: data.len(),
        })?;

        if data.len() != numel {
            return Err(TensorError::ShapeMismatch {
                expected: numel,
                got: data.len(),
            });
        }

        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();

        Self::new(bytes, shape, DType::F32)
    }

    /// Get the shape of the tensor
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Get the number of dimensions
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Get the total number of elements
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Get the data type
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Get the strides
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Get the tensor name (for GPU weight lookup)
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Set the tensor name (for GPU weight lookup)
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = Some(name.into());
    }

    /// Create a named tensor (builder pattern)
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Get the raw byte data
    pub fn data(&self) -> &[u8] {
        let size = self.dtype.size_for_elements(self.numel());
        &self.storage.as_bytes()[self.offset..self.offset + size]
    }

    /// Get mutable access to the raw byte data
    ///
    /// Copy-on-write: `reshape` (and `Tensor::clone`) share the Arc-backed
    /// storage, so mutating one tensor must not alias the others. If the
    /// owned storage is shared, a private copy is materialized here before
    /// handing out the mutable slice. Returns `None` only for `View`
    /// (memory-mapped) storage, which is never mutable in place.
    pub fn data_mut(&mut self) -> Option<&mut [u8]> {
        let size = self.dtype.size_for_elements(self.numel());
        if let TensorStorage::Owned(data) = &mut self.storage
            && Arc::get_mut(data).is_none()
        {
            // Shared: a private copy of this tensor's span, kept aligned for
            // its element type (a plain clone of the Vec need not be).
            let span = &data[self.offset..self.offset + size];
            let (storage, start) = aligned_copy(span, element_align(self.dtype), 0);
            self.storage = storage;
            self.offset = start;
        }
        let offset = self.offset;
        self.storage
            .as_bytes_mut()
            .map(|bytes| &mut bytes[offset..offset + size])
    }

    /// Reinterpret contiguous bytes as `T`, checking dtype and contiguity
    /// first. One checked cast for every `as_*` accessor so the unsafe
    /// surface does not triple with the third accessor.
    ///
    /// # Safety
    /// `T` must match `want`'s element layout (`f32` for F32, `i32` for
    /// I32); the caller guarantees this by construction below.
    unsafe fn cast_contiguous<T>(&self, want: DType) -> Result<&[T], TensorError> {
        if self.dtype != want {
            return Err(TensorError::InvalidDType);
        }
        if !self.is_contiguous() {
            return Err(TensorError::NotContiguous);
        }

        // An empty tensor's byte buffer has a dangling pointer aligned only
        // for `u8`; building a `&[T]` from it would be undefined behaviour.
        if self.numel() == 0 {
            return Ok(&[]);
        }
        let data = self.data();
        // A byte buffer (e.g. a view into a memory-mapped file at an odd
        // offset) need not be aligned for `T`; refuse rather than build a
        // misaligned slice.
        if data.as_ptr().align_offset(std::mem::align_of::<T>()) != 0 {
            return Err(TensorError::Misaligned {
                align: std::mem::align_of::<T>(),
            });
        }
        // SAFETY: dtype checked above pins the element layout to `T`,
        // contiguity guarantees the byte span covers exactly `numel`
        // elements, and the pointer is aligned for `T` (checked above).
        let slice = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const T, self.numel()) };
        Ok(slice)
    }

    /// Get the data as i32 slice (only valid for I32 dtype).
    ///
    /// Read-only by design: the only I32 consumer (the hash-routing
    /// table) never mutates its weights, so no `as_i32_mut` exists.
    pub fn as_i32(&self) -> Result<&[i32], TensorError> {
        // SAFETY: i32 matches I32's element layout.
        unsafe { self.cast_contiguous(DType::I32) }
    }

    /// Get the data as f32 slice (only valid for F32 dtype)
    pub fn as_f32(&self) -> Result<&[f32], TensorError> {
        // SAFETY: f32 matches F32's element layout.
        unsafe { self.cast_contiguous(DType::F32) }
    }

    /// Get mutable access to data as f32 slice (only valid for F32 dtype)
    pub fn as_f32_mut(&mut self) -> Result<&mut [f32], TensorError> {
        if self.dtype != DType::F32 {
            return Err(TensorError::InvalidDType);
        }
        if !self.is_contiguous() {
            return Err(TensorError::NotContiguous);
        }

        let numel = self.numel();
        // See `cast_contiguous`: no slice from an empty buffer's pointer.
        if numel == 0 {
            return Ok(&mut []);
        }
        let data = self.data_mut().ok_or(TensorError::NotContiguous)?;
        if data.as_ptr().align_offset(std::mem::align_of::<f32>()) != 0 {
            return Err(TensorError::Misaligned {
                align: std::mem::align_of::<f32>(),
            });
        }
        // SAFETY: We verified dtype is F32, data is contiguous and the
        // pointer is aligned for f32
        let f32_slice =
            unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut f32, numel) };
        Ok(f32_slice)
    }

    /// Check if the tensor is contiguous in memory
    pub fn is_contiguous(&self) -> bool {
        if self.shape.is_empty() {
            return true;
        }

        let expected_strides = compute_strides(&self.shape);
        self.strides == expected_strides
    }

    /// Return a contiguous copy of this tensor if not already contiguous
    pub fn contiguous(&self) -> Result<Self, TensorError> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }

        // For non-contiguous tensors, we need to copy data
        // This is only supported for non-quantized types
        if self.dtype.is_quantized() {
            return Err(TensorError::NotContiguous);
        }

        // Gather the elements in logical (row-major) order: element `idx`
        // lives at `offset + sum(idx[d] * strides[d])` elements into the
        // storage. Only the tensor's own elements are copied (never the
        // rest of a large backing mapping), into an aligned buffer.
        let esize = self.dtype.size_for_elements(1);
        let numel = self.numel();
        let src = self.storage.as_bytes();
        let mut packed = Vec::with_capacity(numel * esize);
        let mut idx = vec![0usize; self.shape.len()];
        for _ in 0..numel {
            let elem: usize = idx.iter().zip(&self.strides).map(|(i, s)| i * s).sum();
            let at = self.offset + elem * esize;
            let bytes = src.get(at..at + esize).ok_or(TensorError::SizeMismatch {
                expected: at + esize,
                got: src.len(),
            })?;
            packed.extend_from_slice(bytes);
            // Advance the row-major index (last dimension fastest).
            for d in (0..idx.len()).rev() {
                idx[d] += 1;
                if idx[d] < self.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        let (new_storage, start) = aligned_copy(&packed, element_align(self.dtype), 0);

        Ok(Self {
            storage: new_storage,
            shape: self.shape.clone(),
            strides: compute_strides(&self.shape),
            dtype: self.dtype,
            offset: start,
            name: self.name.clone(),
        })
    }

    /// Reshape the tensor to a new shape
    ///
    /// Returns a new tensor with the same data but different shape.
    /// For contiguous owned tensors this is metadata-only: the Arc-backed
    /// storage is shared, and `data_mut` copies-on-write if either tensor
    /// is later mutated while the storage is still shared.
    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self, TensorError> {
        let old_numel = self.numel();
        let new_numel = checked_numel(&new_shape).ok_or(TensorError::ShapeMismatch {
            expected: old_numel,
            got: usize::MAX,
        })?;

        if old_numel != new_numel {
            return Err(TensorError::ShapeMismatch {
                expected: old_numel,
                got: new_numel,
            });
        }

        if !self.is_contiguous() {
            return Err(TensorError::NotContiguous);
        }

        let new_strides = compute_strides(&new_shape);

        let (storage, offset) = match &self.storage {
            // Cheap Arc refcount bump; mutation goes through the
            // copy-on-write path in `data_mut`.
            TensorStorage::Owned(_) => (self.storage.clone(), self.offset),
            // Views (memory-mapped) are never mutable in place; materialize
            // an owned (aligned) copy of the span to preserve reshape's
            // mutability guarantee.
            TensorStorage::View { .. } => {
                let size = self.dtype.size_for_elements(self.numel());
                aligned_copy(
                    &self.storage.as_bytes()[self.offset..self.offset + size],
                    element_align(self.dtype),
                    0,
                )
            }
        };

        Ok(Self {
            storage,
            shape: new_shape,
            strides: new_strides,
            dtype: self.dtype,
            offset,
            name: self.name.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A view at an odd byte offset is not f32-aligned: the typed
    /// accessors refuse it instead of building a misaligned slice.
    #[test]
    fn misaligned_view_is_refused() {
        let storage = TensorStorage::owned(vec![0u8; 9]);
        // SAFETY: 1 + 2*4 bytes fit the 9-byte storage.
        let t = unsafe { Tensor::from_storage(storage, vec![2], DType::F32, 1) }.unwrap();
        assert!(matches!(
            t.as_f32(),
            Err(TensorError::Misaligned { align: 4 })
        ));
        let mut t = t;
        assert!(matches!(
            t.as_f32_mut(),
            Err(TensorError::Misaligned { align: 4 }) | Err(TensorError::NotContiguous)
        ));
    }

    /// A zero-copy view whose start is not aligned for its element type
    /// (a safetensors tensor after an odd-length one) takes an aligned
    /// owned copy, so the typed accessors read it instead of refusing.
    #[test]
    fn misaligned_view_takes_an_aligned_copy() {
        let mut bytes = [0u8; 12];
        // A misaligned start inside the buffer, whatever its own alignment.
        let start = (0..4)
            .find(|&o| !(bytes.as_ptr() as usize + o).is_multiple_of(4))
            .unwrap();
        bytes[start..start + 4].copy_from_slice(&1.5f32.to_le_bytes());
        bytes[start + 4..start + 8].copy_from_slice(&(-2.0f32).to_le_bytes());
        // SAFETY: `bytes` outlives the tensor (dropped at the end of the test).
        let storage = unsafe { TensorStorage::view(bytes.as_ptr().add(start), 8) };
        let t = unsafe { Tensor::from_storage(storage, vec![2], DType::F32, 0) }.unwrap();
        assert_eq!(t.as_f32().unwrap(), &[1.5, -2.0]);
        // Copy-on-write of a shared tensor and a reshape keep it aligned.
        let shared = t.clone();
        let mut written = t.reshape(vec![2]).unwrap();
        written.as_f32_mut().unwrap()[0] = 3.0;
        assert_eq!(written.as_f32().unwrap(), &[3.0, -2.0]);
        assert_eq!(shared.as_f32().unwrap(), &[1.5, -2.0]);
        let mut cow = shared.clone();
        cow.as_f32_mut().unwrap()[1] = 4.0;
        assert_eq!(cow.as_f32().unwrap(), &[1.5, 4.0]);
        assert_eq!(shared.as_f32().unwrap(), &[1.5, -2.0]);
    }

    #[test]
    fn test_compute_strides() {
        // Empty shape
        assert_eq!(compute_strides(&[]), Vec::<usize>::new());

        // 1D
        assert_eq!(compute_strides(&[5]), vec![1]);

        // 2D (row-major)
        assert_eq!(compute_strides(&[3, 4]), vec![4, 1]);

        // 3D
        assert_eq!(compute_strides(&[2, 3, 4]), vec![12, 4, 1]);
    }

    #[test]
    fn test_tensor_zeros() {
        let t = Tensor::zeros(vec![2, 3], DType::F32);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.ndim(), 2);
        assert_eq!(t.numel(), 6);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.strides(), &[3, 1]);
        assert!(t.is_contiguous());
    }

    #[test]
    fn test_tensor_from_f32() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = Tensor::from_f32(&data, vec![2, 3]).unwrap();

        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.numel(), 6);

        let f32_data = t.as_f32().unwrap();
        assert_eq!(f32_data, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_tensor_from_f32_shape_mismatch() {
        let data = vec![1.0f32, 2.0, 3.0];
        let result = Tensor::from_f32(&data, vec![2, 3]);
        assert!(result.is_err());

        match result {
            Err(TensorError::ShapeMismatch { expected, got }) => {
                assert_eq!(expected, 6);
                assert_eq!(got, 3);
            }
            _ => panic!("Expected ShapeMismatch error"),
        }
    }

    #[test]
    fn test_tensor_reshape() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = Tensor::from_f32(&data, vec![2, 3]).unwrap();

        let reshaped = t.reshape(vec![3, 2]).unwrap();
        assert_eq!(reshaped.shape(), &[3, 2]);
        assert_eq!(reshaped.strides(), &[2, 1]);

        let reshaped_1d = t.reshape(vec![6]).unwrap();
        assert_eq!(reshaped_1d.shape(), &[6]);
        assert_eq!(reshaped_1d.strides(), &[1]);
    }

    #[test]
    fn test_tensor_reshape_invalid() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = Tensor::from_f32(&data, vec![2, 3]).unwrap();

        let result = t.reshape(vec![2, 4]);
        assert!(result.is_err());
    }

    #[test]
    fn test_tensor_as_f32_mut() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut t = Tensor::from_f32(&data, vec![2, 2]).unwrap();

        {
            let f32_data = t.as_f32_mut().unwrap();
            f32_data[0] = 10.0;
            f32_data[3] = 40.0;
        }

        let f32_data = t.as_f32().unwrap();
        assert_eq!(f32_data, &[10.0, 2.0, 3.0, 40.0]);
    }

    #[test]
    fn test_tensor_quantized_zeros() {
        let t = Tensor::zeros(vec![32], DType::Q4_0);
        assert_eq!(t.shape(), &[32]);
        assert_eq!(t.numel(), 32);
        assert_eq!(t.dtype(), DType::Q4_0);
        // Q4_0: 18 bytes per 32 elements
        assert_eq!(t.data().len(), 18);
    }

    #[test]
    fn test_tensor_is_contiguous() {
        let t = Tensor::zeros(vec![2, 3, 4], DType::F32);
        assert!(t.is_contiguous());
    }

    #[test]
    fn test_tensor_new_size_mismatch() {
        // F32 needs 24 bytes for 6 elements, but we provide 20
        let data = vec![0u8; 20];
        let result = Tensor::new(data, vec![2, 3], DType::F32);
        assert!(result.is_err());

        match result {
            Err(TensorError::SizeMismatch { expected, got }) => {
                assert_eq!(expected, 24);
                assert_eq!(got, 20);
            }
            _ => panic!("Expected SizeMismatch error"),
        }
    }

    #[test]
    fn test_tensor_as_f32_wrong_dtype() {
        let t = Tensor::zeros(vec![4], DType::F16);
        let result = t.as_f32();
        assert!(matches!(result, Err(TensorError::InvalidDType)));
    }

    #[test]
    fn test_tensor_as_i32_roundtrip_and_rejections() {
        // Happy path: I32 bytes come back as the stored values.
        let bytes: Vec<u8> = [1i32, -2, 99]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t = Tensor::new(bytes, vec![3], DType::I32).unwrap();
        assert_eq!(t.as_i32().unwrap(), &[1, -2, 99]);
        // Wrong dtype rejected.
        let f = Tensor::zeros(vec![3], DType::F32);
        assert!(matches!(f.as_i32(), Err(TensorError::InvalidDType)));
        // F32 accessor still rejects I32 (the shared cast did not blur
        // the dtype check).
        assert!(matches!(t.as_f32(), Err(TensorError::InvalidDType)));
    }

    #[test]
    fn as_i32_rejects_non_contiguous() {
        // Transposed I32 view: same bytes, swapped strides, so the shared
        // cast helper must refuse before reaching the unsafe reinterpret.
        let bytes: Vec<u8> = [1i32, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut t = Tensor::new(bytes, vec![2, 2], DType::I32).unwrap();
        assert!(t.is_contiguous());
        t.strides = vec![1, 2];
        assert!(!t.is_contiguous());
        assert!(matches!(t.as_i32(), Err(TensorError::NotContiguous)));
    }

    /// `contiguous` of a strided (transposed) tensor gathers its elements in
    /// logical order, not storage order.
    #[test]
    fn contiguous_gathers_a_transposed_tensor_in_logical_order() {
        let bytes: Vec<u8> = [1i32, 2, 3, 4, 5, 6]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        // Storage is [[1, 2], [3, 4], [5, 6]] (3x2); viewed as its 2x3
        // transpose [[1, 3, 5], [2, 4, 6]].
        let mut t = Tensor::new(bytes, vec![2, 3], DType::I32).unwrap();
        t.strides = vec![1, 2];
        let c = t.contiguous().unwrap();
        assert!(c.is_contiguous());
        assert_eq!(c.as_i32().unwrap(), &[1, 3, 5, 2, 4, 6]);
    }

    #[test]
    fn test_checked_numel_overflow_rejected() {
        // Two dimensions whose product wraps `usize` (on both 32- and
        // 64-bit targets `usize::MAX` itself is never divisible by 2, so
        // `[usize::MAX, 2]` always overflows rather than landing exactly on
        // the boundary).
        assert_eq!(checked_numel(&[usize::MAX, 2]), None);
        // Sanity check: a shape that does not overflow still computes the
        // expected product.
        assert_eq!(checked_numel(&[2, 3, 4]), Some(24));
    }

    #[test]
    fn test_tensor_new_rejects_overflowing_shape() {
        // Same adversarial pair as above, routed through the public
        // constructor: this must surface as a `TensorError`, not a wrapped
        // `numel` that undersizes the allocation backing a huge logical
        // shape (CWE-190).
        let result = Tensor::new(vec![0u8; 8], vec![usize::MAX, 2], DType::F32);
        assert!(matches!(result, Err(TensorError::SizeMismatch { .. })));
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn test_tensor_zeros_panics_on_overflowing_shape() {
        // `zeros` cannot return a `Result` (it is called infallibly from
        // hundreds of sites across the crate), so an overflowing shape must
        // fail loudly here instead of silently wrapping to a small
        // allocation that callers then index out of bounds.
        let _ = Tensor::zeros(vec![usize::MAX, 2], DType::F32);
    }
}
