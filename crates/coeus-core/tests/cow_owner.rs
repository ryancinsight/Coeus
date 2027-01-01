//! Only this test thread contributes events. Neither callback allocates.
use mnemosyne::counting::measure;
use std::{cell::Cell, ffi::c_void};
#[derive(Clone, Copy, Default)]
struct Events {
    requests: [(usize, usize); 4],
    releases: [usize; 4],
    acquired: usize,
    freed: usize,
}
thread_local! { static EVENTS: Cell<Events> = Cell::new(Events::default()); }
extern "C" fn acquire(p: *mut c_void, size: usize) {
    let _ = EVENTS.try_with(|cell| {
        let mut e = cell.get();
        if let Some(slot) = e.requests.get_mut(e.acquired) {
            *slot = (p.addr(), size);
        }
        e.acquired = e.acquired.saturating_add(1);
        cell.set(e);
    });
}
extern "C" fn release(p: *mut c_void, _: usize) {
    let _ = EVENTS.try_with(|cell| {
        let mut e = cell.get();
        if let Some(slot) = e.releases.get_mut(e.freed) {
            *slot = p.addr();
        }
        e.freed = e.freed.saturating_add(1);
        cell.set(e);
    });
}

#[global_allocator]
static HOST: mnemosyne::counting::CountingAllocator<std::alloc::System> =
    mnemosyne::counting::CountingAllocator::new(std::alloc::System);

#[test]
fn clone_and_detach_keep_metadata_in_the_provider() {
    use coeus_core::{
        storage::{CpuAddressableStorage, CpuAddressableStorageMut},
        CpuStorage,
    };
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    tracing::info_span!("arrange").in_scope(|| {
        mnemosyne::register_alloc_hook(Some(acquire));
        mnemosyne::register_free_hook(Some(release));
        EVENTS.set(Events::default());
    });
    let ((live, original, detached), traffic) = tracing::info_span!("act").in_scope(|| {
        measure(|| {
            let source = CpuStorage::from_slice(&[7_f64; 11]).expect("source");
            let mut copy = source.clone();
            let p = source.as_slice().as_ptr().addr();
            assert_eq!(copy.as_slice().as_ptr().addr(), p);
            assert!(!source.is_unique());
            copy.as_mut_slice().expect("detach")[3] = -2.;
            assert!(source.is_unique() && copy.is_unique());
            let q = copy.as_slice().as_ptr().addr();
            assert_ne!(p, q);
            copy.as_mut_slice().expect("reuse")[4] = 11.;
            assert_eq!(copy.as_slice().as_ptr().addr(), q);
            assert_eq!(source.as_slice(), &[7.; 11]);
            let mut expected = [7.; 11];
            expected[3] = -2.;
            expected[4] = 11.;
            assert_eq!(copy.as_slice(), &expected);
            (EVENTS.get(), p, q)
        })
    });
    let mut released = EVENTS.get();
    mnemosyne::register_alloc_hook(None);
    mnemosyne::register_free_hook(None);
    tracing::info_span!("assert").in_scope(|| {
        // Two payloads and their two independent strong-owner records.
        assert_eq!((live.acquired, live.freed), (4, 0));
        assert_eq!((released.acquired, released.freed), (4, 4));
        for address in [original, detached] {
            assert!(live.requests.contains(&(address, 11 * size_of::<f64>())));
        }
        let mut addresses = live.requests.map(|(ptr, _)| ptr);
        addresses.sort_unstable();
        released.releases.sort_unstable();
        assert_ne!(addresses[0], 0);
        assert!(addresses.windows(2).all(|p| p[0] != p[1]));
        assert_eq!(addresses, released.releases);
        assert_eq!(
            (
                traffic.allocations,
                traffic.deallocations,
                traffic.reallocations
            ),
            (0, 0, 0)
        );
    });
}
