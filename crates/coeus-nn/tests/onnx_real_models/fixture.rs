//! Strict, single-input OpenCV fixtures. Load each payload once for both backends.
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct Spec {
    pub(super) file: String,
    pub(super) shape: Vec<usize>,
    bytes: usize,
}

impl Spec {
    pub(super) fn new(file: &str, dims: &str) -> Result<Self, &'static str> {
        if file.trim().is_empty() {
            return Err("empty tensor file");
        }
        let shape = dims
            .split(',')
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "invalid dimension")?;
        // These image fixtures require a nonempty, addressable dense array.
        let bytes = shape
            .iter()
            .try_fold(size_of::<f32>(), |n, &d| n.checked_mul(d))
            .filter(|&n| n > 0 && n <= isize::MAX as usize)
            .ok_or("invalid tensor extent")?;
        Ok(Self {
            file: file.into(),
            shape,
            bytes,
        })
    }

    pub(super) fn decode(&self, bytes: &[u8]) -> Result<Vec<f32>, &'static str> {
        if bytes.len() != self.bytes {
            return Err("payload does not match declared shape");
        }
        bytes
            .chunks_exact(size_of::<f32>())
            .map(|chunk| {
                let value = f32::from_le_bytes(chunk.try_into().expect("fixed-width chunk"));
                value
                    .is_finite()
                    .then_some(value)
                    .ok_or("nonfinite fixture value")
            })
            .collect()
    }

    #[cfg(feature = "onnx")]
    fn load(&self, dir: &std::path::Path) -> Array {
        let path = dir.join(&self.file);
        let data = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let values = self
            .decode(&data)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Array {
            shape: self.shape.clone(),
            values,
        }
    }
}

#[cfg(feature = "onnx")]
pub(super) struct Array {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

pub(super) struct Manifest {
    pub(super) input: Spec,
    outputs: BTreeMap<String, Spec>,
    pub(super) median: f64,
}

impl Manifest {
    pub(super) fn parse(text: &str) -> Result<Self, &'static str> {
        let mut input = None;
        let mut median = None;
        let mut outputs = BTreeMap::new();
        for line in text.lines() {
            let fields = line.split('\t').collect::<Vec<_>>();
            match fields.as_slice() {
                ["input", file, shape] if input.is_none() => input = Some(Spec::new(file, shape)?),
                ["cv2_median_ms", value] if median.is_none() => {
                    median = Some(value.parse::<f64>().map_err(|_| "invalid median")?);
                }
                ["output", name, file, shape] if !name.trim().is_empty() => {
                    if outputs
                        .insert((*name).to_owned(), Spec::new(file, shape)?)
                        .is_some()
                    {
                        return Err("duplicate output");
                    }
                }
                _ => return Err("unknown, repeated or malformed field"),
            }
        }
        if outputs.is_empty() {
            return Err("no declared references");
        }
        Ok(Self {
            input: input.ok_or("missing input")?,
            outputs,
            median: median
                .filter(|x| x.is_finite() && *x > 0.)
                .ok_or("invalid reference timing")?,
        })
    }

    pub(super) fn matches(&self, names: &[String]) -> bool {
        names.len() == self.outputs.len()
            && names
                .iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .eq(self.outputs.keys())
    }

    #[cfg(feature = "onnx")]
    pub(super) fn load(&self, dir: &std::path::Path, names: &[String]) -> Fixture {
        assert!(self.matches(names), "output names must match graph exactly");
        Fixture {
            input: self.input.load(dir),
            outputs: names
                .iter()
                .map(|name| self.outputs[name].load(dir))
                .collect(),
            median: self.median,
        }
    }
}

#[cfg(feature = "onnx")]
pub(super) struct Fixture {
    pub input: Array,
    pub outputs: Vec<Array>,
    pub median: f64,
}
