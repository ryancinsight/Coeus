use coeus_core::Scalar;

/// A ZST tag representing a reduction operation used in collectives.
///
/// Each reduction (sum, min, max, product) is a zero-sized type implementing this trait,
/// selected as a const generic-style type parameter to [`Communicator::all_reduce`](crate::Communicator::all_reduce)
/// / [`Communicator::reduce`](crate::Communicator::reduce) so the operation is resolved at compile time.
pub trait ReduceOpTag: 'static + Copy + Clone + Send + Sync {
    /// Apply the reduction binary operation to compute the reduced scalar value.
    fn apply<T: Scalar>(a: T, b: T) -> T;
}

/// Sum reduction tag.
///
/// # Examples
///
/// ```
/// use coeus_core::SequentialBackend;
/// use coeus_dist::{Communicator, LocalCommunicator, Sum};
/// use coeus_tensor::Tensor;
/// use std::thread;
///
/// let comms = LocalCommunicator::create_cluster(2);
/// let mut handles = vec![];
/// for comm in comms {
///     handles.push(thread::spawn(move || {
///         let backend = SequentialBackend::new();
///         let rank = comm.rank() as f32;
///         let mut tensor =
///             Tensor::from_slice_on([1], &[rank + 1.0], &backend)
///                 .expect("invariant: example shape matches rank-local data");
///         comm.all_reduce::<f32, _, Sum>(&mut tensor, &backend)
///             .expect("invariant: all simulated ranks enter the example collective");
///         // 1 + 2 = 3
///         assert_eq!(tensor.as_slice()[0], 3.0);
///     }));
/// }
/// for h in handles {
///     h.join().unwrap();
/// }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct Sum;
impl ReduceOpTag for Sum {
    #[inline(always)]
    fn apply<T: Scalar>(a: T, b: T) -> T {
        // Wraps on integer overflow (IEEE 754 for floats): a collective
        // combines a peer-supplied value, and a hostile or desynchronized
        // peer must never overflow-panic this rank. See `Scalar::total_add`
        // (ADR 0075).
        a.total_add(b)
    }
}

/// Max reduction tag.
///
/// # Examples
///
/// ```
/// use coeus_core::SequentialBackend;
/// use coeus_dist::{Communicator, LocalCommunicator, Max};
/// use coeus_tensor::Tensor;
/// use std::thread;
///
/// let comms = LocalCommunicator::create_cluster(3);
/// let mut handles = vec![];
/// for comm in comms {
///     handles.push(thread::spawn(move || {
///         let backend = SequentialBackend::new();
///         let rank = comm.rank() as f32;
///         // rank r contributes [r+1, r+2] -> [1,2], [2,3], [3,4]
///         let mut tensor =
///             Tensor::from_slice_on([2], &[rank + 1.0, rank + 2.0], &backend)
///                 .expect("invariant: example shape matches rank-local data");
///         comm.all_reduce::<f32, _, Max>(&mut tensor, &backend)
///             .expect("invariant: all simulated ranks enter the example collective");
///         // max across 3 ranks: [3, 4]
///         assert_eq!(tensor.as_slice(), &[3.0, 4.0]);
///     }));
/// }
/// for h in handles {
///     h.join().unwrap();
/// }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct Max;
impl ReduceOpTag for Max {
    #[inline(always)]
    fn apply<T: Scalar>(a: T, b: T) -> T {
        if a > b {
            a
        } else {
            b
        }
    }
}

/// Min reduction tag.
///
/// # Examples
///
/// ```
/// use coeus_core::SequentialBackend;
/// use coeus_dist::{Communicator, LocalCommunicator, Min};
/// use coeus_tensor::Tensor;
/// use std::thread;
///
/// let comms = LocalCommunicator::create_cluster(3);
/// let mut handles = vec![];
/// for comm in comms {
///     handles.push(thread::spawn(move || {
///         let backend = SequentialBackend::new();
///         let rank = comm.rank() as f32;
///         // rank r contributes [r+1, r+2] -> [1,2], [2,3], [3,4]
///         let mut tensor =
///             Tensor::from_slice_on([2], &[rank + 1.0, rank + 2.0], &backend)
///                 .expect("invariant: example shape matches rank-local data");
///         comm.all_reduce::<f32, _, Min>(&mut tensor, &backend)
///             .expect("invariant: all simulated ranks enter the example collective");
///         // min across 3 ranks: [1, 2]
///         assert_eq!(tensor.as_slice(), &[1.0, 2.0]);
///     }));
/// }
/// for h in handles {
///     h.join().unwrap();
/// }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct Min;
impl ReduceOpTag for Min {
    #[inline(always)]
    fn apply<T: Scalar>(a: T, b: T) -> T {
        if a < b {
            a
        } else {
            b
        }
    }
}

/// Product reduction tag.
///
/// # Examples
///
/// ```
/// use coeus_core::SequentialBackend;
/// use coeus_dist::{Communicator, LocalCommunicator, Product};
/// use coeus_tensor::Tensor;
/// use std::thread;
///
/// let comms = LocalCommunicator::create_cluster(3);
/// let mut handles = vec![];
/// for comm in comms {
///     handles.push(thread::spawn(move || {
///         let backend = SequentialBackend::new();
///         let rank = comm.rank() as f32;
///         // rank r contributes [r+1, r+2] -> [1,2], [2,3], [3,4]
///         let mut tensor =
///             Tensor::from_slice_on([2], &[rank + 1.0, rank + 2.0], &backend)
///                 .expect("invariant: example shape matches rank-local data");
///         comm.all_reduce::<f32, _, Product>(&mut tensor, &backend)
///             .expect("invariant: all simulated ranks enter the example collective");
///         // product across 3 ranks: [1*2*3, 2*3*4] = [6, 24]
///         assert_eq!(tensor.as_slice(), &[6.0, 24.0]);
///     }));
/// }
/// for h in handles {
///     h.join().unwrap();
/// }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct Product;
impl ReduceOpTag for Product {
    #[inline(always)]
    fn apply<T: Scalar>(a: T, b: T) -> T {
        // Wraps on integer overflow; see `Sum::apply` and `ADR 0075`.
        a.total_mul(b)
    }
}

/// Apply one rank's contribution. Callers validate matching element counts
/// and select their transport's fold order. After the kth call each element
/// holds the left fold of the seed and the first k contributions in T.
#[inline]
pub(crate) fn fold_into<T: Scalar, Op: ReduceOpTag>(accumulator: &mut [T], contribution: &[T]) {
    debug_assert_eq!(accumulator.len(), contribution.len());
    for (acc, &value) in accumulator.iter_mut().zip(contribution) {
        *acc = Op::apply(*acc, value);
    }
}
