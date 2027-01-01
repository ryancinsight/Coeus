//! Compute and distributed I/O must share one provider instance per package.
use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;
use tracing::info_span;

#[test]
fn normal_dependencies_share_moirai_and_aequitas() {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let mut tree = info_span!("arrange").in_scope(|| {
        let mut cargo = Command::new(env!("CARGO"));
        cargo.current_dir(env!("CARGO_MANIFEST_DIR")).args([
            "tree",
            "--workspace",
            "--locked",
            "--edges",
            "normal",
            "--prefix",
            "none",
            "--format",
            "{p}",
            "--color",
            "never",
        ]);
        cargo
    });
    let result = info_span!("act").in_scope(|| tree.output().expect("execute cargo tree"));
    let _assert = info_span!("assert").entered();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let graph = String::from_utf8(result.stdout).expect("Cargo emits UTF-8");
    let mut identities = BTreeMap::<_, BTreeSet<_>>::new();
    for line in graph.lines().filter(|line| !line.is_empty()) {
        let id = line.trim_end_matches(" (*)");
        let name = id.split_whitespace().next().expect("package name");
        if name == "aequitas" || name.starts_with("moirai-") {
            identities.entry(name).or_default().insert(id);
        }
    }
    for name in [
        "aequitas",
        "moirai-runtime",
        "moirai-async",
        "moirai-core",
        "moirai-executor",
    ] {
        assert!(identities.contains_key(name), "absent provider {name}");
    }
    identities.retain(|_, ids| ids.len() != 1);
    assert!(identities.is_empty(), "split providers {identities:#?}");
}
