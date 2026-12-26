//! Mutation contract shared by the CPU and device autograd engines.
use coeus_autograd::{add, checkpoint, exp, index_select, mul, slice, sum, Var};
use coeus_core::{BackendError, MoiraiBackend, SequentialBackend};
use coeus_tensor::Tensor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

type Value = Var<f64, SequentialBackend>;
type Data = Tensor<f64, SequentialBackend>;
type Result<T = ()> = std::result::Result<T, BackendError>;

fn leaf(data: &[f64]) -> Result<Value> {
    Value::new(Data::from_slice([data.len()], data)?, true)
}

fn mismatch(result: Result, saved: usize) {
    let error = result.expect_err("stale graph accepted");
    assert!(
        matches!(
            error,
            BackendError::VersionMismatch { saved: old, current, .. }
                if old == saved && current > old
        ),
        "{error}"
    );
}

#[test]
fn bidirectional_snapshot_and_storage_identity() -> Result {
    let mut base = Data::from_slice([4], &[1., 2., 3., 4.])?;
    let view = base.slice(&[(1, 3)]);
    let borrowed = view.as_slice();
    assert!(view.shares_storage_with(&base));
    let saved = view.storage_version();
    base.set(&[1], 99.)?;
    assert_eq!(borrowed, &[2., 3.]);
    assert_eq!(base.as_slice(), &[1., 99., 3., 4.]);
    assert!(!base.shares_storage_with(&view));
    assert_eq!(view.storage_version(), saved + 1);
    assert_eq!(base.storage_version(), saved + 1);
    mismatch(view.validate_snapshot("T0"), saved);

    let mut transposed = base.reshape([2, 2]).t();
    assert!(transposed.shares_storage_with(&base));
    transposed.set(&[1, 0], -1.)?;
    assert_eq!(transposed.get(&[1, 0]), -1.);
    assert_eq!(base.get(&[1]), 99.);
    assert!(!base.shares_storage_with(&transposed));
    assert_eq!(view.storage_version(), saved + 1);
    let empty = Data::zeros([0])?;
    assert!(!empty.shares_storage_with(&Data::zeros([0])?));
    assert!(empty.shares_storage_with(&empty.clone()));
    Ok(())
}

#[test]
fn raw_alias_same_backend_and_independent_transfer(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let base = Data::from_slice([2, 2], &[1., 2., 3., 4.])?;
    let same = base.to_backend(&SequentialBackend::new())?;
    let other = base.to_backend(&MoiraiBackend::new())?;
    let mut alias = Data::from_raw_parts(base.storage().clone(), base.layout().clone());
    assert!(alias.shares_storage_with(&base));
    assert!(same.shares_storage_with(&base));
    let saved = same.storage_version();
    coeus_ops::neg_assign(&mut alias, &SequentialBackend::new())?;
    mismatch(same.validate_snapshot("neg"), saved);
    assert!(!alias.shares_storage_with(&base));
    assert!(alias.storage_version() > saved);
    assert_eq!(alias.as_slice(), &[-1., -2., -3., -4.]);
    other.validate_snapshot("independent transfer")?;
    assert_eq!(other.as_slice(), base.as_slice());
    let mut transposed = base.t();
    let snapshot = transposed.clone();
    transposed.make_contiguous()?;
    assert!(!snapshot.shares_storage_with(&transposed));
    assert!(snapshot.validate_snapshot("materialize").is_err());
    assert_eq!(transposed.as_slice(), &[1., 3., 2., 4.]);
    Ok(())
}

#[test]
fn every_mutable_grant_invalidates_a_saved_operand() -> Result {
    for route in 0..8 {
        let mut x = leaf(&[1., 2., 3., 4.])?;
        let loss = sum(&mul(&x, &x)?)?;
        let saved = x.tensor.storage_version();
        match route {
            0 => x.tensor.set(&[0], 99.)?,
            1 => x.tensor.set_flat(1, 99.)?,
            2 => x.tensor.as_mut_slice()?[0] = 99.,
            3 => *x.tensor.try_iter_mut()?.next().expect("nonempty") = 99.,
            4 => {
                let _ = x.tensor.storage_mut()?;
            }
            5 => {
                let _ = x.tensor.storage_mut_and_layout()?;
            }
            6 => {
                let _ = x.tensor.storage_and_layout_mut();
            }
            _ => {
                coeus_ops::add_assign(&mut x.tensor, &Data::ones([4])?, &SequentialBackend::new())?
            }
        }
        mismatch(loss.backward(), saved);
        assert_eq!(x.grad().expect("tracked").as_slice(), &[0.; 4]);
    }
    Ok(())
}

#[test]
fn intermediate_leaf_and_view_fail_before_any_accumulation() -> Result {
    for case in ["M1", "M1b", "A3"] {
        let mut x = leaf(&[1., 2., 3., 4.])?;
        let w = leaf(&[3.; 4])?;
        let mut a = mul(&x, &leaf(&[2.; 4])?)?;
        let product = if case == "M1b" {
            mul(&x, &w)?
        } else {
            mul(&a, &w)?
        };
        let sibling = leaf(&[7.; 4])?;
        let loss = sum(&add(&product, &mul(&sibling, &sibling)?)?)?;
        sibling.set_grad(Data::full([4], 11.)?);
        let saved = if case == "M1b" {
            x.tensor.storage_version()
        } else {
            a.tensor.storage_version()
        };
        match case {
            "M1" => a.tensor.set(&[0], 99.)?,
            "M1b" => x.tensor.set(&[0], 99.)?,
            _ => slice(&a, &[(1, 3)])?.tensor.set(&[0], 99.)?,
        }
        mismatch(loss.backward(), saved);
        assert_eq!(x.grad().expect("tracked").as_slice(), &[0.; 4]);
        assert_eq!(w.grad().expect("tracked").as_slice(), &[0.; 4]);
        assert_eq!(sibling.grad().expect("tracked").as_slice(), &[11.; 4]);
        assert!(
            loss.grad.as_ref().expect("tracked").try_read().is_none()
                || loss
                    .grad()
                    .expect("tracked")
                    .as_slice()
                    .iter()
                    .all(|g| *g == 0.)
        );
    }
    Ok(())
}

fn block(inputs: &[Value]) -> Result<Value> {
    add(&mul(&inputs[0], &inputs[1])?, &inputs[0])
}

#[test]
fn stale_checkpoint_never_replays_even_for_constant_boundary() -> Result {
    for index in 0..2 {
        let mut inputs = [
            leaf(&[1., 2., 3., 4.])?,
            Value::new(Data::full([4], 3.)?, false)?,
        ];
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let y = checkpoint(&inputs, move |args| {
            counter.fetch_add(1, Ordering::Relaxed);
            block(args)
        })?;
        let saved = inputs[index].tensor.storage_version();
        inputs[index].tensor.set(&[0], 99.)?;
        mismatch(y.backward(), saved);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(inputs[0].grad().expect("tracked").as_slice(), &[0.; 4]);
    }
    Ok(())
}

#[test]
fn checkpoint_rejects_alias_writes_during_forward() -> Result {
    let inputs = [leaf(&[1., 2.])?];
    let saved = inputs[0].tensor.storage_version();
    let result = checkpoint(&inputs, |args| {
        let mut alias = args[0].tensor.clone();
        alias.set(&[0], 9.)?;
        mul(&args[0], &args[0])
    });
    mismatch(result.map(drop), saved);
    assert_eq!(inputs[0].tensor.as_slice(), &[1., 2.]);
    Ok(())
}

#[test]
fn saved_output_and_non_differentiable_index_are_checked() -> Result {
    let x = leaf(&[1., 2.])?;
    let mut y = exp(&x)?;
    let saved = y.tensor.storage_version();
    y.tensor.set(&[1], 0.)?;
    mismatch(y.backward(), saved);
    let mut index = Value::new(Data::from_slice([2], &[1., 0.])?, false)?;
    let selected = index_select(&x, 0, &index)?;
    let saved = index.tensor.storage_version();
    index.tensor.set(&[0], 0.)?;
    mismatch(selected.backward(), saved);
    Ok(())
}

#[test]
fn cache_hits_revalidate_and_fresh_graphs_observe_prior_writes() -> Result {
    let mut x = leaf(&[1., 2.])?;
    let loss = sum(&mul(&x, &x)?)?;
    loss.backward()?;
    let saved = x.tensor.storage_version();
    x.tensor.set(&[0], 5.)?;
    mismatch(loss.backward(), saved);
    assert_eq!(x.grad().expect("tracked").as_slice(), &[2., 4.]);
    x.zero_grad()?;
    sum(&mul(&x, &x)?)?.backward()?;
    assert_eq!(x.grad().expect("tracked").as_slice(), &[10., 4.]);
    Ok(())
}

#[test]
fn checkpoint_and_eager_match_pytorch_bit_for_bit() -> Result {
    let reference = include_str!("mutation/gradients.txt");
    for rematerialize in [false, true] {
        let inputs = [leaf(&[1., 2., 3., 4.])?, leaf(&[3., -2., 7., 0.])?];
        let out = if rematerialize {
            checkpoint(&inputs, block)?
        } else {
            block(&inputs)?
        };
        out.backward_with_seed(Data::from_slice([4], &[1., -2., 0.5, 3.])?)?;
        let dx = inputs[0].grad().expect("tracked");
        let dw = inputs[1].grad().expect("tracked");
        let actual = [out.tensor.as_slice(), dx.as_slice(), dw.as_slice()]
            .into_iter()
            .flatten()
            .map(|n| n.to_bits())
            .collect::<Vec<_>>();
        let expected = reference
            .split_whitespace()
            .map(|n| n.parse::<f64>().expect("reference scalar").to_bits())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
    Ok(())
}
