//! Pure-Rust GGUF reader.
//!
//! Parses the GGUF v2/v3 container (header, key-value metadata, tensor
//! info table, tensor data) and dequantizes every supported ggml quant
//! type to f32 on load. Port of the ggml/gguf layer of transcribe.cpp:
//! block layouts and dequant formulas mirror `ggml-common.h` and
//! `ggml-quants.c` exactly.

use std::collections::HashMap;
use std::path::Path;

use half::f16;
use memmap2::Mmap;

/// ggml element type ids (GGML_TYPE_* in ggml.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Bf16 = 30,
    Unknown(u32) = 255,
}

impl GgmlType {
    /// Numeric ggml type id (GGML_TYPE_*).
    pub fn id(self) -> u32 {
        match self {
            GgmlType::F32 => 0, GgmlType::F16 => 1, GgmlType::Q4_0 => 2, GgmlType::Q4_1 => 3,
            GgmlType::Q5_0 => 6, GgmlType::Q5_1 => 7, GgmlType::Q8_0 => 8, GgmlType::Q8_1 => 9,
            GgmlType::Q2K => 10, GgmlType::Q3K => 11, GgmlType::Q4K => 12, GgmlType::Q5K => 13,
            GgmlType::Q6K => 14, GgmlType::Q8K => 15, GgmlType::Bf16 => 30,
            GgmlType::Unknown(i) => i,
        }
    }

    fn from_id(id: u32) -> Self {
        match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            10 => GgmlType::Q2K,
            11 => GgmlType::Q3K,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            15 => GgmlType::Q8K,
            30 => GgmlType::Bf16,
            other => GgmlType::Unknown(other),
        }
    }

    /// Bytes per block for quantized types (superblock or block).
    #[allow(dead_code)]
    pub fn block_bytes(self) -> Option<usize> {
        match self {
            GgmlType::Q4_0 => Some(18),
            GgmlType::Q4_1 => Some(20),
            GgmlType::Q5_0 => Some(22),
            GgmlType::Q5_1 => Some(24),
            GgmlType::Q8_0 => Some(34),
            GgmlType::Q8_1 => Some(36),
            GgmlType::Q2K => Some(84),
            GgmlType::Q3K => Some(110),
            GgmlType::Q4K => Some(144),
            GgmlType::Q5K => Some(176),
            GgmlType::Q6K => Some(210),
            _ => None,
        }
    }

    /// Weights per block (QK4_0 = 32 for simple quants, QK_K = 256 for K-quants).
    #[allow(dead_code)]
    pub fn block_weights(self) -> Option<usize> {
        match self {
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1
            | GgmlType::Q8_0 | GgmlType::Q8_1 => Some(32),
            GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => {
                Some(256)
            }
            _ => None,
        }
    }
}

/// GGUF metadata value.
#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
}

/// One tensor entry in the GGUF info table.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: GgmlType,
    /// Byte offset into the mmap'd data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().product()
    }
}

/// Errors from GGUF parsing / dequantization.
#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad magic: {0:#x}")]
    BadMagic(u32),
    #[error("unsupported GGUF version: {0}")]
    Version(u32),
    #[error("missing metadata key: {0}")]
    MissingKey(String),
    #[error("metadata key {key}: expected {expected}, found {found}")]
    WrongType { key: String, expected: &'static str, found: String },
    #[error("unknown tensor: {0}")]
    UnknownTensor(String),
    #[error("unsupported ggml type {0:?} (id {1})")]
    UnsupportedType(GgmlType, u32),
    #[error("truncated data section")]
    Truncated,
    #[error("{0}")]
    Other(String),
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        if self.pos + n > self.buf.len() {
            return Err(GgufError::Truncated);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
    fn i32(&mut self) -> Result<i32, GgufError> {
        Ok(self.u32()? as i32)
    }
    fn f32(&mut self) -> Result<f32, GgufError> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn string(&mut self) -> Result<String, GgufError> {
        let n = self.u64()? as usize;
        let s = self.take(n)?;
        Ok(String::from_utf8_lossy(s).into_owned())
    }
}

/// An open GGUF file: mmap'd data + parsed header/metadata/tensor table.
pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub kv: HashMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    data_start: usize,
    /// Tensors replaced in memory (LoRA merges): name -> F32 bytes.
    overrides: HashMap<String, Vec<u8>>,
}

impl GgufFile {
    /// Open and parse a GGUF file.
    pub fn open(path: &Path) -> Result<GgufFile, GgufError> {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut r = Reader::new(&mmap);

        let magic = r.u32()?;
        if magic != 0x46554747 {
            // "GGUF" little-endian
            return Err(GgufError::BadMagic(magic));
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::Version(version));
        }

        let n_tensors = if version == 3 { r.u64()? } else { r.u32()? as u64 };
        let n_kv = if version == 3 { r.u64()? } else { r.u32()? as u64 };

        let mut kv = HashMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let val = read_value(&mut r)?;
            kv.insert(key, val);
        }

        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()?;
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(r.u64()? as usize);
            }
            let dtype = GgmlType::from_id(r.u32()?);
            let offset = r.u64()?;
            tensors.push(TensorInfo { name, dims, dtype, offset });
        }

        // Tensor data begins at the next 32-byte boundary after the info
        // table (GGML_DEFAULT_ALIGNMENT).
        let data_start = (r.pos + 31) & !31usize;

        Ok(GgufFile { mmap, version, kv, tensors, data_start, overrides: HashMap::new() })
    }

    // ---- metadata accessors -------------------------------------------

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.kv.get(key) {
            Some(MetaValue::String(s)) => Some(s),
            _ => None,
        }
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.kv.get(key) {
            Some(MetaValue::U32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.kv.get(key) {
            Some(MetaValue::U64(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_i32(&self, key: &str) -> Option<i32> {
        match self.kv.get(key) {
            Some(MetaValue::I32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.kv.get(key) {
            Some(MetaValue::F32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        match self.kv.get(key) {
            Some(MetaValue::F64(v)) => Some(*v),
            Some(MetaValue::F32(v)) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        match self.kv.get(key) {
            Some(MetaValue::Array(items)) => Some(
                items
                    .iter()
                    .filter_map(|v| match v {
                        MetaValue::I32(v) => Some(*v),
                        MetaValue::U32(v) => Some(*v as i32),
                        MetaValue::I64(v) => Some(*v as i32),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn get_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        match self.kv.get(key) {
            Some(MetaValue::Array(items)) => Some(
                items
                    .iter()
                    .filter_map(|v| match v {
                        MetaValue::F32(v) => Some(*v),
                        MetaValue::F64(v) => Some(*v as f32),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.kv.get(key) {
            Some(MetaValue::Bool(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_string_array(&self, key: &str) -> Option<Vec<&str>> {
        match self.kv.get(key) {
            Some(MetaValue::Array(items)) => Some(
                items
                    .iter()
                    .filter_map(|v| match v {
                        MetaValue::String(s) => Some(s.as_str()),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn get_uint_array(&self, key: &str) -> Option<Vec<u32>> {
        match self.kv.get(key) {
            Some(MetaValue::Array(items)) => Some(
                items
                    .iter()
                    .filter_map(|v| match v {
                        MetaValue::U32(v) => Some(*v),
                        MetaValue::U64(v) => Some(*v as u32),
                        MetaValue::I32(v) => Some(*v as u32),
                        MetaValue::I64(v) => Some(*v as u32),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Required string KV or error.
    pub fn require_str(&self, key: &str) -> Result<&str, GgufError> {
        self.get_str(key)
            .ok_or_else(|| GgufError::MissingKey(key.to_string()))
    }

    // ---- tensor access --------------------------------------------------

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    pub fn n_tensors(&self) -> usize {
        self.tensors.len()
    }

    /// Raw bytes of a tensor (no dequantization).
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
        let t = self
            .tensor(name)
            .ok_or_else(|| GgufError::UnknownTensor(name.to_string()))?;
        if let Some(bytes) = self.overrides.get(name) {
            return Ok(bytes);
        }
        let n = self.tensor_raw_bytes(t);
        let start = self.data_start + t.offset as usize;
        self.mmap
            .get(start..start + n)
            .ok_or(GgufError::Truncated)
    }

    fn tensor_raw_bytes(&self, t: &TensorInfo) -> usize {
        let n = t.n_elements();
        match t.dtype {
            GgmlType::F32 => n * 4,
            GgmlType::F16 | GgmlType::Bf16 => n * 2,
            GgmlType::Q4_0 => n / 32 * 18,
            GgmlType::Q4_1 => n / 32 * 20,
            GgmlType::Q5_0 => n / 32 * 22,
            GgmlType::Q5_1 => n / 32 * 24,
            GgmlType::Q8_0 => n / 32 * 34,
            GgmlType::Q8_1 => n / 32 * 36,
            GgmlType::Q2K => n / 256 * 84,
            GgmlType::Q3K => n / 256 * 110,
            GgmlType::Q4K => n / 256 * 144,
            GgmlType::Q5K => n / 256 * 176,
            GgmlType::Q6K => n / 256 * 210,
            GgmlType::Q8K => n * 1 + n / 256 * 2,
            GgmlType::Unknown(_) => 0,
        }
    }

    /// Load a tensor dequantized to f32 (row-major, dims as stored).
    pub fn load_f32(&self, name: &str) -> Result<Vec<f32>, GgufError> {
        let t = self
            .tensor(name)
            .ok_or_else(|| GgufError::UnknownTensor(name.to_string()))?;
        let bytes = self.tensor_bytes(name)?;
        let n = t.n_elements();
        let mut out = Vec::with_capacity(n);
        match t.dtype {
            GgmlType::F32 => {
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            GgmlType::F16 => {
                for chunk in bytes.chunks_exact(2) {
                    out.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
                }
            }
            GgmlType::Bf16 => {
                for chunk in bytes.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f32::from_bits((bits as u32) << 16));
                }
            }
            GgmlType::Q4_0 => dequant_q4_0(bytes, &mut out),
            GgmlType::Q4_1 => dequant_q4_1(bytes, &mut out),
            GgmlType::Q5_0 => dequant_q5_0(bytes, &mut out),
            GgmlType::Q5_1 => dequant_q5_1(bytes, &mut out),
            GgmlType::Q8_0 => dequant_q8_0(bytes, &mut out),
            GgmlType::Q8_1 => dequant_q8_0(bytes, &mut out), // s only matters for dots
            GgmlType::Q2K => dequant_q2_k(bytes, &mut out),
            GgmlType::Q3K => dequant_q3_k(bytes, &mut out),
            GgmlType::Q4K => dequant_q4_k(bytes, &mut out),
            GgmlType::Q5K => dequant_q5_k(bytes, &mut out),
            GgmlType::Q6K => dequant_q6_k(bytes, &mut out),
            other => return Err(GgufError::UnsupportedType(other, 0)),
        }
        Ok(out)
    }

    /// 4-bit block-affine view of a tensor stored as Q4_0, Q4_1 or Q4_K, or
    /// `None` for any other type (or an element count that is not a multiple
    /// of 32). Lets hosts keep such weights at ~0.75 byte each instead of
    /// widening them.
    pub fn load_q4_blocks(&self, name: &str) -> Result<Option<Q4Blocks>, GgufError> {
        let t = self
            .tensor(name)
            .ok_or_else(|| GgufError::UnknownTensor(name.to_string()))?;
        if t.n_elements() % 32 != 0 {
            return Ok(None);
        }
        Ok(q4_blocks_from_bytes(t.dtype, self.tensor_bytes(name)?))
    }

    /// Replace a tensor's contents in memory with `data` (same element
    /// count, stored as F32). Every later read sees the new values; the file
    /// is untouched. Used to merge LoRA adapters at load time.
    pub fn override_tensor_f32(&mut self, name: &str, data: &[f32]) -> Result<(), GgufError> {
        let t = self
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .ok_or_else(|| GgufError::UnknownTensor(name.to_string()))?;
        if t.n_elements() != data.len() {
            return Err(GgufError::WrongType {
                key: name.to_string(),
                expected: "same element count",
                found: format!("{} vs {}", data.len(), t.n_elements()),
            });
        }
        t.dtype = GgmlType::F32;
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.overrides.insert(name.to_string(), bytes);
        Ok(())
    }

    /// Load a 2-D weight tensor as f32 with optional transpose semantics
    /// (ggml stores row-major; many families want [out, in]).
    pub fn load_matrix(&self, name: &str) -> Result<(Vec<f32>, usize, usize), GgufError> {
        let v = self.load_f32(name)?;
        let t = self.tensor(name).unwrap();
        match t.dims.as_slice() {
            [a, b] => Ok((v, *a, *b)),
            other => Err(GgufError::WrongType {
                key: name.to_string(),
                expected: "2 dims",
                found: format!("{:?}", other),
            }),
        }
    }
}

fn read_value(r: &mut Reader) -> Result<MetaValue, GgufError> {
    let t = r.u32()?;
    Ok(match t {
        0 => MetaValue::U8(r.u8()?),
        1 => MetaValue::I8(r.i8()?),
        2 => MetaValue::U16(r.u16()?),
        3 => MetaValue::I16(r.i16_from()?),
        4 => MetaValue::U32(r.u32()?),
        5 => MetaValue::I32(r.i32()?),
        6 => MetaValue::F32(r.f32()?),
        7 => MetaValue::Bool(r.u8()? != 0),
        8 => MetaValue::String(r.string()?),
        9 => {
            let elem = r.u32()?;
            let n = r.u64()?;
            let mut items = Vec::with_capacity(n as usize);
            for _ in 0..n {
                items.push(read_value_typed(r, elem)?);
            }
            MetaValue::Array(items)
        }
        10 => MetaValue::U64(r.u64()?),
        11 => MetaValue::I64(r.i64_from()?),
        12 => MetaValue::F64(f64::from_bits(r.u64()?)),
        other => return Err(GgufError::UnsupportedType(GgmlType::Unknown(other), other)),
    })
}

fn read_value_typed(r: &mut Reader, t: u32) -> Result<MetaValue, GgufError> {
    Ok(match t {
        0 => MetaValue::U8(r.u8()?),
        1 => MetaValue::I8(r.i8()?),
        2 => MetaValue::U16(r.u16()?),
        3 => MetaValue::I16(r.i16_from()?),
        4 => MetaValue::U32(r.u32()?),
        5 => MetaValue::I32(r.i32()?),
        6 => MetaValue::F32(r.f32()?),
        7 => MetaValue::Bool(r.u8()? != 0),
        8 => MetaValue::String(r.string()?),
        9 => {
            let elem = r.u32()?;
            let n = r.u64()?;
            let mut items = Vec::with_capacity(n as usize);
            for _ in 0..n {
                items.push(read_value_typed(r, elem)?);
            }
            MetaValue::Array(items)
        }
        10 => MetaValue::U64(r.u64()?),
        11 => MetaValue::I64(r.i64_from()?),
        12 => MetaValue::F64(f64::from_bits(r.u64()?)),
        other => return Err(GgufError::UnsupportedType(GgmlType::Unknown(other), other)),
    })
}

impl<'a> Reader<'a> {
    fn i16_from(&mut self) -> Result<i16, GgufError> {
        let s = self.take(2)?;
        Ok(i16::from_le_bytes([s[0], s[1]]))
    }
    fn i64_from(&mut self) -> Result<i64, GgufError> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(i64::from_le_bytes(a))
    }
}

/// A tensor as 32-element blocks of 4-bit codes:
/// `w[i] = scale[i / 32] * code(i) - offset[i / 32]`.
///
/// `codes` holds 16 bytes per block; byte `j` carries element `j` in its low
/// nibble and element `j + 16` in its high nibble.
#[derive(Debug, Clone, Default)]
pub struct Q4Blocks {
    pub codes: Vec<u8>,
    pub scale: Vec<f32>,
    pub offset: Vec<f32>,
    /// Q4_K only (empty otherwise): the factorizations
    /// `scale[b] = k_d[b / 8] * k_sc[b]` and `offset[b] = k_dmin[b / 8] * k_m[b]`
    /// with 6-bit integers `k_sc`, `k_m`, which let a kernel stay in integers
    /// across a 256-element superblock.
    pub k_d: Vec<f32>,
    pub k_sc: Vec<u8>,
    pub k_dmin: Vec<f32>,
    pub k_m: Vec<u8>,
}

impl Q4Blocks {
    /// Dequantize elements `start..start + out.len()` (both multiples of 32).
    pub fn dequantize_into(&self, start: usize, out: &mut [f32]) {
        debug_assert!(start % 32 == 0 && out.len() % 32 == 0);
        let b0 = start / 32;
        for (bi, blk) in out.chunks_exact_mut(32).enumerate() {
            let b = b0 + bi;
            let (sc, off) = (self.scale[b], self.offset[b]);
            let codes = &self.codes[b * 16..b * 16 + 16];
            for j in 0..16 {
                blk[j] = sc * (codes[j] & 0x0F) as f32 - off;
                blk[j + 16] = sc * (codes[j] >> 4) as f32 - off;
            }
        }
    }
}

fn q4_blocks_from_bytes(dtype: GgmlType, bytes: &[u8]) -> Option<Q4Blocks> {
    let mut q = Q4Blocks::default();
    match dtype {
        GgmlType::Q4_0 => {
            for b in bytes.chunks_exact(18) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                q.codes.extend_from_slice(&b[2..18]);
                q.scale.push(d);
                q.offset.push(8.0 * d);
            }
        }
        GgmlType::Q4_1 => {
            for b in bytes.chunks_exact(20) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
                q.codes.extend_from_slice(&b[4..20]);
                q.scale.push(d);
                q.offset.push(-m);
            }
        }
        GgmlType::Q4K => {
            for b in bytes.chunks_exact(144) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
                let scales = &b[4..16];
                let qs = &b[16..144];
                q.k_d.push(d);
                q.k_dmin.push(dmin);
                for j in 0..4 {
                    // 32 bytes: low nibbles are sub-block 2j, high nibbles 2j+1.
                    let pair = &qs[j * 32..j * 32 + 32];
                    for (half, shift) in [(0usize, 0u32), (1, 4)] {
                        let (sc, m) = get_scale_min_k4(2 * j + half, scales);
                        q.scale.push(d * sc as f32);
                        q.offset.push(dmin * m as f32);
                        q.k_sc.push(sc);
                        q.k_m.push(m);
                        for t in 0..16 {
                            let lo = (pair[t] >> shift) & 0x0F;
                            let hi = (pair[t + 16] >> shift) & 0x0F;
                            q.codes.push(lo | (hi << 4));
                        }
                    }
                }
            }
        }
        _ => return None,
    }
    Some(q)
}

// ---- dequantization (mirrors ggml-quants.c) ----------------------------

fn dequant_q4_0(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(18) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        for j in 0..16 {
            let x0 = (b[2 + j] & 0x0F) as i32 - 8;
            out.push(x0 as f32 * d);
        }
        for j in 0..16 {
            let x1 = (b[2 + j] >> 4) as i32 - 8;
            out.push(x1 as f32 * d);
        }
    }
}

fn dequant_q4_1(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(20) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
        for j in 0..16 {
            let x0 = (b[4 + j] & 0x0F) as i32;
            out.push(x0 as f32 * d + m);
        }
        for j in 0..16 {
            let x1 = (b[4 + j] >> 4) as i32;
            out.push(x1 as f32 * d + m);
        }
    }
}

fn dequant_q5_0(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(22) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let mut qh = [0u8; 4];
        qh.copy_from_slice(&b[2..6]);
        let qh = u32::from_le_bytes(qh);
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let x0 = ((b[6 + j] & 0x0F) | xh0 as u8) as i32 - 16;
            out.push(x0 as f32 * d);
        }
        for j in 0..16 {
            let xh1 = (qh >> (j + 12)) & 0x10;
            let x1 = ((b[6 + j] >> 4) | xh1 as u8) as i32 - 16;
            out.push(x1 as f32 * d);
        }
    }
}

fn dequant_q5_1(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(24) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let mut qh = [0u8; 4];
        qh.copy_from_slice(&b[4..8]);
        let qh = u32::from_le_bytes(qh);
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let x0 = ((b[8 + j] & 0x0F) | xh0 as u8) as i32;
            out.push(x0 as f32 * d + m);
        }
        for j in 0..16 {
            let xh1 = (qh >> (j + 12)) & 0x10;
            let x1 = ((b[8 + j] >> 4) | xh1 as u8) as i32;
            out.push(x1 as f32 * d + m);
        }
    }
}

fn dequant_q8_0(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(34) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        for j in 0..32 {
            out.push(b[2 + j] as i8 as f32 * d);
        }
    }
}

fn dequant_q2_k(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(84) {
        let scales = &b[0..16];
        let qs = &b[16..80];
        let d = f16::from_le_bytes([b[80], b[81]]).to_f32();
        let dmin = f16::from_le_bytes([b[82], b[83]]).to_f32();
        let mut is = 0usize;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for j in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    out.push(dl * (((q[l] >> (j * 2)) & 3) as f32) - ml);
                }
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    out.push(dl * (((q[l + 16] >> (j * 2)) & 3) as f32) - ml);
                }
            }
        }
    }
}

fn dequant_q3_k(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(110) {
        let hmask = &b[0..32];
        let qs = &b[32..96];
        let scales_raw = &b[96..108];
        let d = f16::from_le_bytes([b[108], b[109]]).to_f32();

        // Unpack 16 six-bit scales from 12 bytes (ggml kmask trick).
        let mut aux = [0u32; 4];
        aux[0..3].copy_from_slice(&[
            u32::from_le_bytes([scales_raw[0], scales_raw[1], scales_raw[2], scales_raw[3]]),
            u32::from_le_bytes([scales_raw[4], scales_raw[5], scales_raw[6], scales_raw[7]]),
            u32::from_le_bytes([scales_raw[8], scales_raw[9], scales_raw[10], 0]),
        ]);
        const KMASK1: u32 = 0x03030303;
        const KMASK2: u32 = 0x0F0F0F0F;
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let scales: Vec<i32> = aux
            .iter()
            .flat_map(|w| (0..4).map(move |k| ((w >> (k * 8)) & 0xFF) as i8 as i32))
            .collect();

        // NOTE: ggml keeps `hm` fixed across both n halves (literal port).
        let mut is = 0usize;
        let mut m: u8 = 1;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for j in 0..4 {
                let dl = d * (scales[is] - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let bits = ((q[l] >> (j * 2)) & 3) as i32;
                    let sub = if hmask[l] & m != 0 { 0 } else { 4 };
                    out.push(dl * (bits - sub) as f32);
                }
                let dl = d * (scales[is] - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let bits = ((q[l + 16] >> (j * 2)) & 3) as i32;
                    let sub = if hmask[l + 16] & m != 0 { 0 } else { 4 };
                    out.push(dl * (bits - sub) as f32);
                }
                m <<= 1;
            }
        }
    }
}

/// ggml get_scale_min_k4.
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

fn dequant_q4_k(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(144) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qs = &b[16..144];
        let mut is = 0usize;
        for j in 0..4 {
            let (sc, m) = get_scale_min_k4(is, scales);
            is += 1;
            let d1 = d * sc as f32;
            let m1 = dmin * m as f32;
            let (sc, m) = get_scale_min_k4(is, scales);
            is += 1;
            let d2 = d * sc as f32;
            let m2 = dmin * m as f32;
            for l in 0..32 {
                out.push(d1 * (qs[j * 32 + l] & 0xF) as f32 - m1);
            }
            for l in 0..32 {
                out.push(d2 * (qs[j * 32 + l] >> 4) as f32 - m2);
            }
        }
    }
}

fn dequant_q5_k(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(176) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qh = &b[16..48];
        let ql = &b[48..176];
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for j in 0..4 {
            let (sc, m) = get_scale_min_k4(is, scales);
            is += 1;
            let d1 = d * sc as f32;
            let m1 = dmin * m as f32;
            let (sc, m) = get_scale_min_k4(is, scales);
            is += 1;
            let d2 = d * sc as f32;
            let m2 = dmin * m as f32;
            for l in 0..32 {
                let q = (ql[j * 32 + l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 };
                out.push(d1 * q as f32 - m1);
            }
            for l in 0..32 {
                let q = (ql[j * 32 + l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                out.push(d2 * q as f32 - m2);
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

fn dequant_q6_k(bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(210) {
        let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
        let scales = &b[192..208];
        for n in 0..2 {
            let ql = &b[n * 64..n * 64 + 64];
            let qh = &b[128 + n * 32..128 + n * 32 + 32];
            let sc = &scales[n * 8..n * 8 + 8];
            let mut y = [0f32; 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                y[l] = d * sc[is + 0] as i8 as f32 * q1 as f32;
                y[l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                y[l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                y[l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
            }
            out.extend_from_slice(&y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip() {
        let x = f16::from_f32(1.5);
        assert_eq!(x.to_f32(), 1.5);
    }

    #[test]
    fn q4_blocks_match_dequantization() {
        let rnd = |n: usize, seed: u32| -> Vec<u8> {
            let mut x = seed;
            (0..n)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 24) as u8
                })
                .collect()
        };
        // Small positive f16 scales so every value stays finite.
        let fix = |bytes: &mut [u8], block: usize, n_f16: usize| {
            for b in bytes.chunks_exact_mut(block) {
                for h in 0..n_f16 {
                    let v = f16::from_f32(0.01 + (b[2 * h] as f32) / 1000.0).to_le_bytes();
                    b[2 * h] = v[0];
                    b[2 * h + 1] = v[1];
                }
            }
        };
        for (dtype, block, n_f16, per) in [
            (GgmlType::Q4_0, 18usize, 1usize, 32usize),
            (GgmlType::Q4_1, 20, 2, 32),
            (GgmlType::Q4K, 144, 2, 256),
        ] {
            let mut bytes = rnd(block * 5, 7 + block as u32);
            fix(&mut bytes, block, n_f16);
            let mut want = Vec::new();
            match dtype {
                GgmlType::Q4_0 => dequant_q4_0(&bytes, &mut want),
                GgmlType::Q4_1 => dequant_q4_1(&bytes, &mut want),
                _ => dequant_q4_k(&bytes, &mut want),
            }
            assert_eq!(want.len(), per * 5);
            let q = q4_blocks_from_bytes(dtype, &bytes).expect("4-bit type");
            if dtype == GgmlType::Q4K {
                assert_eq!((q.k_d.len(), q.k_sc.len()), (5, 40));
                assert!(q.scale.iter().enumerate().all(|(b, &s)| s == q.k_d[b / 8] * q.k_sc[b] as f32));
                assert!(q.offset.iter().enumerate().all(|(b, &o)| o == q.k_dmin[b / 8] * q.k_m[b] as f32));
            } else {
                assert!(q.k_d.is_empty() && q.k_sc.is_empty());
            }
            let mut got = vec![0.0f32; want.len()];
            q.dequantize_into(0, &mut got);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 1e-5 * w.abs().max(1.0), "{dtype:?} elem {i}: {g} vs {w}");
            }
        }
        assert!(q4_blocks_from_bytes(GgmlType::Q8_0, &[0u8; 34]).is_none());
    }

    #[test]
    fn bf16_bits_decode() {
        // 1.5f32 = 0x3fc0_0000 -> bf16 = 0x3fc0; -2.25f32 = 0xc010_0000 -> bf16 = 0xc010
        for &(val, bf16_u16) in &[(1.5f32, 0x3fc0u16), (-2.25f32, 0xc010u16), (0.0f32, 0x0000u16)] {
            let decoded = f32::from_bits((bf16_u16 as u32) << 16);
            assert_eq!(decoded, val);
        }
    }

    #[test]
    fn q4_0_dequant() {
        // One block: d = 1.0, all nibbles 8 -> value 0.
        let mut b = vec![0u8; 18];
        b[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        for i in 2..18 {
            b[i] = 0x88;
        }
        let mut out = vec![];
        dequant_q4_0(&b, &mut out);
        assert_eq!(out.len(), 32);
        assert!(out.iter().all(|v| *v == 0.0));
    }
}

// ---- writer -----------------------------------------------------------------

fn meta_type_id(v: &MetaValue) -> u32 {
    match v {
        MetaValue::U8(_) => 0,
        MetaValue::I8(_) => 1,
        MetaValue::U16(_) => 2,
        MetaValue::I16(_) => 3,
        MetaValue::U32(_) => 4,
        MetaValue::I32(_) => 5,
        MetaValue::F32(_) => 6,
        MetaValue::Bool(_) => 7,
        MetaValue::String(_) => 8,
        MetaValue::Array(_) => 9,
        MetaValue::U64(_) => 10,
        MetaValue::I64(_) => 11,
        MetaValue::F64(_) => 12,
    }
}

fn write_meta_payload(out: &mut Vec<u8>, v: &MetaValue) {
    match v {
        MetaValue::U8(x) => out.push(*x),
        MetaValue::I8(x) => out.push(*x as u8),
        MetaValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::Bool(x) => out.push(*x as u8),
        MetaValue::String(x) => {
            out.extend_from_slice(&(x.len() as u64).to_le_bytes());
            out.extend_from_slice(x.as_bytes());
        }
        MetaValue::Array(items) => {
            let et = items.first().map(meta_type_id).unwrap_or(0);
            out.extend_from_slice(&et.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                write_meta_payload(out, it);
            }
        }
        MetaValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

/// Builds a GGUF v3 file: metadata in insertion order, then tensors.
#[derive(Default)]
pub struct GgufWriter {
    kv: Vec<(String, MetaValue)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
}

impl GgufWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn meta(&mut self, key: &str, value: MetaValue) -> &mut Self {
        self.kv.push((key.to_string(), value));
        self
    }

    /// Add a tensor whose `bytes` are already encoded as `dtype`. `dims` are
    /// in GGUF order (fastest-varying first).
    pub fn tensor(&mut self, name: &str, dims: &[usize], dtype: GgmlType, bytes: Vec<u8>) -> &mut Self {
        self.tensors.push((name.to_string(), dims.to_vec(), dtype, bytes));
        self
    }

    pub fn tensor_f32(&mut self, name: &str, dims: &[usize], data: &[f32]) -> &mut Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensor(name, dims, GgmlType::F32, bytes)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(&0x46554747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&meta_type_id(v).to_le_bytes());
            write_meta_payload(&mut out, v);
        }
        let mut offset = 0usize;
        for (name, dims, dtype, bytes) in &self.tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&(*d as u64).to_le_bytes());
            }
            out.extend_from_slice(&dtype.id().to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = (offset + bytes.len() + 31) & !31;
        }
        // Data starts at the next 32-byte boundary (GGML_DEFAULT_ALIGNMENT);
        // every tensor is padded to one.
        out.resize((out.len() + 31) & !31, 0);
        for (_, _, _, bytes) in &self.tensors {
            out.extend_from_slice(bytes);
            out.resize((out.len() + 31) & !31, 0);
        }
        out
    }

    pub fn write(&self, path: &Path) -> Result<(), GgufError> {
        std::fs::write(path, self.to_bytes())?;
        Ok(())
    }
}
