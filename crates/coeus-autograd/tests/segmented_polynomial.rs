use coeus_autograd::{
    message::{Messages, Path},
    Var,
};
use coeus_tensor::Tensor;
use std::sync::Arc;

fn leaf<const M: usize>(rows: usize, values: &[f64; M]) -> Var<f64> {
    Var::new(
        Tensor::from_slice([rows, 1, 2], values).expect("shape"),
        true,
    )
    .expect("leaf")
}

#[test]
fn repeated_nodes_adjoint_refresh_and_direction() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Arc::new(Messages::new(
        [3, 2],
        5,
        [1; 4],
        2,
        vec![Path {
            segments: [0; 3],
            target: 0,
            coefficient: -0.75,
        }],
    )?);
    let xv = [0.1, 1.5, -2., 0., 3., 0.75];
    let y0 = [1., 2., -0.6, 0.2, 0., 1.3, -1., -4., 3.25, -0.5];
    let w0 = [0.4, -1., 0.25, 2., 3., 0., -2., 0.34, 1., -1.5];
    let g = [0.15, -2.0, 1.5, 0.4];
    let mut first = None;
    for perm in [[0, 1, 2, 3, 4], [3, 2, 0, 4, 1]] {
        let s = perm.map(|i| [2, 1, 2, 0, 1][i]);
        let r = perm.map(|i| [0, 1, 1, 0, 0][i]);
        let yv: [f64; 10] = std::array::from_fn(|k| y0[2 * perm[k / 2] + k % 2]);
        let wv: [f64; 10] = std::array::from_fn(|k| w0[2 * perm[k / 2] + k % 2]);
        Arc::get_mut(&mut graph)
            .expect("previous tape released")
            .refresh(&s, &r)?;
        let (x, y, w) = (leaf(3, &xv), leaf(5, &yv), leaf(5, &wv));
        let h = graph.apply(&x, &y, &w)?;
        let node = h.creator.as_ref().expect("tracked node");
        assert_eq!(node.op_name(), "segmented_polynomial");
        assert_eq!(node.inputs().len(), 3);
        assert!(node.inputs().iter().all(|a| a.creator.is_none()));
        assert!(Arc::get_mut(&mut graph).is_none());
        h.backward_with_seed(Tensor::from_slice([2, 1, 2], &g)?)?;
        let mut expected = [0.; 4];
        let mut dx = [0.; 6];
        let mut dy = [0.; 10];
        let mut dw = [0.; 10];
        for k in 0..10 {
            let a = s[k / 2] * 2 + k % 2;
            let b = r[k / 2] * 2 + k % 2;
            expected[b] += -0.75 * xv[a] * yv[k] * wv[k];
            dx[a] += -0.75 * g[b] * yv[k] * wv[k];
            dy[k] += -0.75 * g[b] * xv[a] * wv[k];
            dw[k] += -0.75 * g[b] * xv[a] * yv[k];
        }
        let gx = x.grad().expect("gx");
        let gy = y.grad().expect("gy");
        let gw = w.grad().expect("gw");
        let close = |a: &[f64], b: &[f64]| {
            assert_eq!(a.len(), b.len());
            for (v, q) in a.iter().zip(b) {
                assert!((v - q).abs() < 2e-14);
            }
        };
        close(h.tensor.as_slice(), &expected);
        close(gx.as_slice(), &dx);
        close(gy.as_slice(), &dy);
        close(gw.as_slice(), &dw);
        let reorder = |a: &[f64]| {
            let mut z = [0.; 10];
            for k in 0..10 {
                z[perm[k / 2] * 2 + k % 2] = a[k];
            }
            z
        };
        let current = (reorder(gy.as_slice()), reorder(gw.as_slice()));
        if let Some((a, b)) = first {
            assert_eq!(current, (a, b));
        }
        first = Some(current);
        let dir = |i: usize| ((i * 7 % 13) as f64 - 6.) / 9.;
        let value = |t: f64| {
            let xp: [f64; 6] = std::array::from_fn(|i| xv[i] + t * dir(i));
            let yp: [f64; 10] = std::array::from_fn(|i| yv[i] + t * dir(i + 6));
            let wp: [f64; 10] = std::array::from_fn(|i| wv[i] + t * dir(i + 16));
            let out = graph
                .apply(&leaf(3, &xp), &leaf(5, &yp), &leaf(5, &wp))
                .expect("valid");
            out.tensor
                .as_slice()
                .iter()
                .zip(g)
                .map(|(v, q)| v * q)
                .sum::<f64>()
        };
        let analytic = gx
            .as_slice()
            .iter()
            .chain(gy.as_slice())
            .chain(gw.as_slice())
            .enumerate()
            .map(|(i, v)| dir(i) * v)
            .sum::<f64>();
        let fd = (value(1e-5) - value(-1e-5)) / 2e-5;
        assert!((fd - analytic).abs() < 1e-8);
    }
    Ok(())
}

#[test]
fn alias_constant_and_composition() -> Result<(), Box<dyn std::error::Error>> {
    let mut p = Messages::new(
        [1, 1],
        1,
        [1; 4],
        2,
        vec![Path {
            segments: [0; 3],
            target: 0,
            coefficient: 1.,
        }],
    )?;
    p.refresh(&[0], &[0])?;
    assert!(p.refresh(&[0], &[1]).is_err());
    let p = Arc::new(p);
    let x = leaf(1, &[2., 3.]);
    let c = Var::new(Tensor::from_slice([1, 1, 2], &[4., 5.])?, false)?;
    let h = p.apply(&x, &x, &c)?;
    coeus_autograd::sum(&h)?.backward()?;
    assert_eq!(x.grad().expect("gradient").as_slice(), &[16., 30.]);
    assert!(c.grad().is_none());
    Ok(())
}

#[test]
fn segment_transpose_no_grad_and_accumulation() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Messages::new(
        [1, 1],
        2,
        [2, 2, 1, 2],
        1,
        vec![
            Path {
                segments: [0, 1, 0],
                target: 1,
                coefficient: 2.0,
            },
            Path {
                segments: [1, 0, 0],
                target: 0,
                coefficient: -1.0,
            },
        ],
    )?;
    graph.refresh(&[0, 0], &[0, 0])?;
    let graph = Arc::new(graph);
    let x = Var::<f32>::new(Tensor::from_slice([1, 2, 1], &[2., 3.])?, true)?;
    let y = Var::new(Tensor::from_slice([2, 2, 1], &[1., 2., 3., 4.])?, true)?;
    let w = Var::new(Tensor::from_slice([2, 1, 1], &[1., 2.])?, false)?;
    {
        let _guard = coeus_autograd::no_grad_guard();
        let h = graph.apply(&x, &y, &w)?;
        assert!(h.creator.is_none() && h.grad.is_none());
        assert_eq!(h.tensor.as_slice(), &[-21., 40.]);
    }
    for factor in [1.0, 2.0] {
        let h = graph.apply(&x, &y, &w)?;
        h.backward_with_seed(Tensor::from_slice([1, 2, 1], &[2., -1.])?)?;
        assert_eq!(
            x.grad().expect("x").as_slice(),
            &[-20. * factor, -14. * factor]
        );
        assert_eq!(
            y.grad().expect("y").as_slice(),
            &[-6. * factor, -4. * factor, -12. * factor, -8. * factor]
        );
        assert!(w.grad().is_none());
    }
    Ok(())
}

#[test]
fn modified_constant_invalidates_tape_before_gradient_writes(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut p = Messages::new(
        [1, 1],
        1,
        [1; 4],
        2,
        vec![Path {
            segments: [0; 3],
            target: 0,
            coefficient: 1.,
        }],
    )?;
    p.refresh(&[0], &[0])?;
    let p = Arc::new(p);
    let x = leaf(1, &[2., 3.]);
    let y = leaf(1, &[1., 2.]);
    let mut c = Var::new(Tensor::from_slice([1, 1, 2], &[4., 5.])?, false)?;
    let out = p.apply(&x, &y, &c)?;
    assert!(out.grad.as_ref().expect("tracked").is_lazy());
    c.tensor.as_mut_slice()?[0] = 0.;
    assert!(matches!(
        out.backward(),
        Err(coeus_core::BackendError::VersionMismatch { .. })
    ));
    assert_eq!(x.grad().expect("tracked").as_slice(), &[0., 0.]);
    assert_eq!(y.grad().expect("tracked").as_slice(), &[0., 0.]);
    Ok(())
}
