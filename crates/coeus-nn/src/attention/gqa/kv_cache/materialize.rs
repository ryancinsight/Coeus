use super::ops::{compact_dim2_if_needed, concat_dim2, concat_slice_dim2};
use super::{KvCache, KvPair};
use crate::attention::sparse::{KvCachePolicy, SinkRopeMode};
use coeus_core::Scalar;
use coeus_tensor::Tensor;

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> KvCache<T, B> {
    pub(crate) fn active_tail_tensors(&self) -> Option<(Tensor<T, B>, Tensor<T, B>)> {
        if self.tail_len == 0 {
            return None;
        }
        let (Some(tk), Some(tv)) = (&self.tail_k, &self.tail_v) else {
            return None;
        };
        let cap = tk.shape()[2];
        if self.tail_len == cap {
            Some((tk.clone(), tv.clone()))
        } else {
            let [b, h, _, d] = [tk.shape()[0], tk.shape()[1], cap, tk.shape()[3]];
            Some((
                tk.slice(&[(0, b), (0, h), (0, self.tail_len), (0, d)]),
                tv.slice(&[(0, b), (0, h), (0, self.tail_len), (0, d)]),
            ))
        }
    }

    /// Return the contiguous retained `(K, V)` tensors for the current cache
    /// state (applying exact non-sink window trimming for [`KvCachePolicy::SlidingWindow`]).
    ///
    /// # Errors
    ///
    /// Returns a backend error if cache is empty or concatenation fails.
    pub(crate) fn materialize(&self) -> Result<KvPair<T, B>, B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let active_tail = self.active_tail_tensors();
        let backend = B::default();
        match self.policy {
            KvCachePolicy::Full => match (&self.k, &self.v, &active_tail) {
                (Some(hk), Some(hv), Some((tk, tv))) => {
                    Ok((concat_dim2(hk, tk)?, concat_dim2(hv, tv)?))
                }
                (Some(hk), Some(hv), None) => Ok((hk.clone(), hv.clone())),
                (None, None, Some((tk, tv))) => Ok((
                    compact_dim2_if_needed(tk, &backend)?,
                    compact_dim2_if_needed(tv, &backend)?,
                )),
                _ => Err(coeus_core::BackendError::Storage {
                    operation: "KvCache::materialize",
                    reason: "KvCache is empty or has inconsistent tiers".to_owned(),
                }
                .into()),
            },
            KvCachePolicy::SlidingWindow {
                window_size,
                rope_mode: SinkRopeMode::Absolute,
                ..
            } if self.k.is_some() && self.v.is_some() => {
                let (Some(hk), Some(hv)) = (&self.k, &self.v) else {
                    unreachable!("guarded by is_some");
                };
                let hk_len = hk.shape()[2];
                let sink_len = self.sink_k.as_ref().map_or(0, |t| t.shape()[2]);
                let tail_len = self.tail_len;
                if hk.shape() != hv.shape()
                    || self.sink_k.is_some() != self.sink_v.is_some()
                    || self.tail_k.is_some() != self.tail_v.is_some()
                    || hk_len < sink_len
                {
                    return Err(coeus_core::BackendError::Storage {
                        operation: "KvCache::materialize",
                        reason: "SlidingWindow KvCache has inconsistent tiers".to_owned(),
                    }
                    .into());
                }
                if window_size == 0 {
                    return match (&self.sink_k, &self.sink_v) {
                        (Some(sk), Some(sv)) => Ok((sk.clone(), sv.clone())),
                        _ => Err(coeus_core::BackendError::Storage {
                            operation: "KvCache::materialize",
                            reason: "SlidingWindow KvCache is empty".to_owned(),
                        }
                        .into()),
                    };
                }
                let non_sink_len = (hk_len - sink_len).saturating_add(tail_len);
                if non_sink_len <= window_size {
                    return match &active_tail {
                        Some((tk, tv)) => Ok((concat_dim2(hk, tk)?, concat_dim2(hv, tv)?)),
                        None => Ok((hk.clone(), hv.clone())),
                    };
                }
                let [b, h, _, d] = [hk.shape()[0], hk.shape()[1], hk_len, hk.shape()[3]];
                let mut ks: Vec<Tensor<T, B>> = Vec::with_capacity(3);
                let mut vs: Vec<Tensor<T, B>> = Vec::with_capacity(3);
                if let (Some(sk), Some(sv)) = (&self.sink_k, &self.sink_v) {
                    ks.push(sk.clone());
                    vs.push(sv.clone());
                }
                if tail_len >= window_size {
                    if let Some((tk, tv)) = &active_tail {
                        let start = tail_len - window_size;
                        ks.push(compact_dim2_if_needed(
                            &tk.slice(&[(0, b), (0, h), (start, tail_len), (0, d)]),
                            &backend,
                        )?);
                        vs.push(compact_dim2_if_needed(
                            &tv.slice(&[(0, b), (0, h), (start, tail_len), (0, d)]),
                            &backend,
                        )?);
                    }
                } else {
                    let drop_from_non_sink = non_sink_len - window_size;
                    let win_start = sink_len + drop_from_non_sink;
                    if win_start < hk_len {
                        ks.push(compact_dim2_if_needed(
                            &hk.slice(&[(0, b), (0, h), (win_start, hk_len), (0, d)]),
                            &backend,
                        )?);
                        vs.push(compact_dim2_if_needed(
                            &hv.slice(&[(0, b), (0, h), (win_start, hk_len), (0, d)]),
                            &backend,
                        )?);
                    }
                    if let Some((tk, tv)) = &active_tail {
                        ks.push(compact_dim2_if_needed(tk, &backend)?);
                        vs.push(compact_dim2_if_needed(tv, &backend)?);
                    }
                }
                if ks.is_empty() {
                    return Err(coeus_core::BackendError::Storage {
                        operation: "KvCache::materialize",
                        reason: "SlidingWindow KvCache is empty".to_owned(),
                    }
                    .into());
                }
                let k_refs: Vec<&Tensor<T, B>> = ks.iter().collect();
                let v_refs: Vec<&Tensor<T, B>> = vs.iter().collect();
                Ok((concat_slice_dim2(&k_refs)?, concat_slice_dim2(&v_refs)?))
            }
            KvCachePolicy::SlidingWindow { window_size, .. } => {
                let mut non_sink_ks: Vec<&Tensor<T, B>> =
                    self.blocks.iter().map(|b| &b.k).collect();
                let mut non_sink_vs: Vec<&Tensor<T, B>> =
                    self.blocks.iter().map(|b| &b.v).collect();
                if let Some((tk, tv)) = &active_tail {
                    non_sink_ks.push(tk);
                    non_sink_vs.push(tv);
                }
                let non_sink = if non_sink_ks.is_empty() {
                    None
                } else {
                    let mut nk = concat_slice_dim2(&non_sink_ks)?;
                    let mut nv = concat_slice_dim2(&non_sink_vs)?;
                    let nlen = nk.shape()[2];
                    if nlen > window_size {
                        let start = nlen - window_size;
                        let [b, h, _, d] =
                            [nk.shape()[0], nk.shape()[1], nk.shape()[2], nk.shape()[3]];
                        nk = compact_dim2_if_needed(
                            &nk.slice(&[(0, b), (0, h), (start, nlen), (0, d)]),
                            &backend,
                        )?;
                        nv = compact_dim2_if_needed(
                            &nv.slice(&[(0, b), (0, h), (start, nlen), (0, d)]),
                            &backend,
                        )?;
                    } else {
                        nk = compact_dim2_if_needed(&nk, &backend)?;
                        nv = compact_dim2_if_needed(&nv, &backend)?;
                    }
                    Some((nk, nv))
                };
                match (&self.sink_k, &self.sink_v, non_sink) {
                    (Some(sk), Some(sv), Some((nk, nv))) => {
                        Ok((concat_dim2(sk, &nk)?, concat_dim2(sv, &nv)?))
                    }
                    (Some(sk), Some(sv), None) => Ok((sk.clone(), sv.clone())),
                    (None, None, Some(pair)) => Ok(pair),
                    _ => Err(coeus_core::BackendError::Storage {
                        operation: "KvCache::materialize",
                        reason: "SlidingWindow KvCache is empty".to_owned(),
                    }
                    .into()),
                }
            }
            KvCachePolicy::BlockSparse { .. } => match (&self.k, &self.v, &active_tail) {
                (Some(hk), Some(hv), Some((tk, tv))) => {
                    Ok((concat_dim2(hk, tk)?, concat_dim2(hv, tv)?))
                }
                (Some(hk), Some(hv), None) => Ok((hk.clone(), hv.clone())),
                (None, None, Some((tk, tv))) if self.blocks.is_empty() => Ok((
                    compact_dim2_if_needed(tk, &backend)?,
                    compact_dim2_if_needed(tv, &backend)?,
                )),
                _ => {
                    let mut ks: Vec<&Tensor<T, B>> = self.blocks.iter().map(|b| &b.k).collect();
                    let mut vs: Vec<&Tensor<T, B>> = self.blocks.iter().map(|b| &b.v).collect();
                    if let Some((tk, tv)) = &active_tail {
                        ks.push(tk);
                        vs.push(tv);
                    }
                    if ks.is_empty() {
                        return Err(coeus_core::BackendError::Storage {
                            operation: "KvCache::materialize",
                            reason: "BlockSparse KvCache is empty".to_owned(),
                        }
                        .into());
                    }
                    Ok((concat_slice_dim2(&ks)?, concat_slice_dim2(&vs)?))
                }
            },
        }
    }

    /// Gather only the sealed blocks in `selected` plus the active tail (if any)
    /// into contiguous `(K, V)` tensors.
    pub(crate) fn materialize_selected_blocks(
        &self,
        selected: &[usize],
    ) -> Result<KvPair<T, B>, B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let active_tail = self.active_tail_tensors();
        let mut ks: Vec<&Tensor<T, B>> = Vec::with_capacity(selected.len() + 1);
        let mut vs: Vec<&Tensor<T, B>> = Vec::with_capacity(selected.len() + 1);
        for &idx in selected {
            if let Some(blk) = self.blocks.get(idx) {
                ks.push(&blk.k);
                vs.push(&blk.v);
            }
        }
        if let Some((tk, tv)) = &active_tail {
            ks.push(tk);
            vs.push(tv);
        }
        if ks.is_empty() {
            return Err(coeus_core::BackendError::Storage {
                operation: "KvCache::materialize_selected_blocks",
                reason: "selected sparse block set and tail are both empty".to_owned(),
            }
            .into());
        }
        if ks.len() == 1 {
            let backend = B::default();
            return Ok((
                compact_dim2_if_needed(ks[0], &backend)?,
                compact_dim2_if_needed(vs[0], &backend)?,
            ));
        }
        Ok((concat_slice_dim2(&ks)?, concat_slice_dim2(&vs)?))
    }
}
