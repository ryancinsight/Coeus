//! Scheduler binding contracts.

use super::support::run_script;

#[test]
fn scheduled_sgd_uses_each_rate_once() {
    run_script(
        r#"
import math
from pycoeus import Tensor, SGD, LrScheduler

for factory, args, rates in [
    (LrScheduler.step_decay, (2, 0.5), [0.1, 0.1, 0.05, 0.05, 0.025]),
    (LrScheduler.cosine_anneal, (2, 0.02), [0.1, 0.06, 0.02, 0.02]),
    (LrScheduler.linear_warmup, (2,), [0.0, 0.05, 0.1, 0.1]),
    (LrScheduler.warmup_cosine, (2, 2, 0.02), [0.0, 0.05, 0.1, 0.06, 0.02]),
]:
    for fused in (False, True):
        w = Tensor([1.0], [1], requires_grad=True)
        opt = SGD([("w", w)], lr=0.8)
        sched = factory(opt, 0.1, *args)
        expected = 1.0
        for rate in rates:
            opt.zero_grad()
            pycoeus.sum(w).backward()
            assert math.isclose(sched.current_lr(), rate)
            expected -= rate
            if fused:
                sched.step_optimizer()
            else:
                opt.step()
                assert math.isclose(w.item(), expected)
                sched.step()
            assert math.isclose(w.item(), expected)
"#,
    );
}

#[test]
fn scheduler_preserves_optimizer_state_with_live_gradients() {
    run_script(
        r#"
from pycoeus import Tensor, SGD, Adam, AdamW, RMSProp, AdaGrad, LrScheduler

for optimizer in (SGD, Adam, AdamW, RMSProp, AdaGrad):
    w, reference = [Tensor([1.0], [1], requires_grad=True) for _ in range(2)]
    opt, control = [optimizer([("w", p)], lr=0.1) for p in (w, reference)]
    sched = LrScheduler.step_decay(opt, 0.1, 1000, 0.5)
    for gradient in (1.0, -2.0, 0.5):
        for p, o in ((w, opt), (reference, control)):
            o.zero_grad()
            pycoeus.sum(p * Tensor([gradient], [1])).backward()
            o.step()
        sched.step()
        assert w.item() == reference.item(), optimizer
"#,
    );
}

#[test]
fn schedulers_reject_invalid_periods_at_construction() {
    run_script(
        r#"
from pycoeus import Tensor, SGD, LrScheduler
opt = SGD([("w", Tensor([1.0], [1], requires_grad=True))], lr=0.1)
for n in (0, -1):
    for factory, args, name in [
        (LrScheduler.step_decay, (n, 0.5), "step_size"),
        (LrScheduler.cosine_anneal, (n, 0.01), "t_max"),
        (LrScheduler.warmup_cosine, (2, n, 0.01), "t_max"),
    ]:
        try:
            factory(opt, 0.1, *args)
        except ValueError as error:
            assert name in str(error)
        else:
            raise AssertionError(f"{factory} accepted {name}={n}")
"#,
    );
}
