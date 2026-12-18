#!/usr/bin/env python3
"""Check production dependency direction; development-only oracles may cross it."""

import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOWED = {
    "ribn-core": set(),
    "ribn-models": {"ribn-core"},
    "ribn-cuda": {"ribn-core", "ribn-models"},
    "ribn-metal": {"ribn-core", "ribn-models"},
    "ribn-engine": {"ribn-core", "ribn-models", "ribn-cuda"},
    "ribn-server": {"ribn-core", "ribn-engine"},
    "ribn-cli": {
        "ribn-core",
        "ribn-cuda",
        "ribn-metal",
        "ribn-models",
        "ribn-engine",
        "ribn-server",
    },
}


def dependency_names(manifest: dict, inherited: dict) -> set[str]:
    names = set()
    for section in [manifest, *manifest.get("target", {}).values()]:
        for kind in ("dependencies", "build-dependencies"):
            for name, spec in section.get(kind, {}).items():
                if isinstance(spec, dict) and spec.get("workspace"):
                    spec = inherited[name]
                names.add(spec.get("package", name) if isinstance(spec, dict) else name)
    return names


def main() -> int:
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]
    members = {}
    for member in workspace["members"]:
        path = ROOT / member / "Cargo.toml"
        manifest = tomllib.loads(path.read_text())
        members[manifest["package"]["name"]] = (path, manifest)
    errors = [
        f"{members[name][0].relative_to(ROOT)}: missing workspace dependency allowlist for {name}"
        for name in sorted(members.keys() - ALLOWED.keys())
    ]
    errors.extend(
        f"obsolete workspace dependency allowlist for {name}"
        for name in sorted(ALLOWED.keys() - members.keys())
    )
    inherited = workspace.get("dependencies", {})
    for name, (path, manifest) in members.items():
        dependencies = dependency_names(manifest, inherited)
        invalid = (dependencies & members.keys()) - ALLOWED.get(name, set())
        if name == "ribn-engine":
            invalid |= dependencies & {"axum", "hyper", "hyper-util", "tower", "http"}
        if invalid:
            errors.append(
                f"{path.relative_to(ROOT)}: disallowed workspace dependency: {sorted(invalid)}"
            )
    for obsolete in (
        "crates/ribn-server/src/engine.rs",
        "crates/core/src/nvidia.rs",
        "crates/gguf/src/qwen.rs",
        "crates/cli/src/local.rs",
        "crates/core/src/runtime.rs",
        "crates/core/src/serving.rs",
        "crates/core/src/serving_runtime.rs",
        "crates/core/src/model.rs",
    ):
        if (ROOT / obsolete).exists():
            errors.append(f"{obsolete}: implementation is back in the wrong owner")
    # The workspace is the whole crate tree; a new crate must be
    # added to members and to ALLOWED above, not appear unowned.
    for path in sorted((ROOT / "crates").glob("*/Cargo.toml")):
        if path.parent.name not in {m.rsplit("/", 1)[-1] for m in workspace["members"]}:
            errors.append(f"{path.relative_to(ROOT)}: crate is not a workspace member")
    # The Qwen seam carries prepared batches, continuation state and device weight
    # bindings. A plan/description/capability layer between them was removed
    # because nothing read it; keep it from returning as bookkeeping.
    removed_layer = (
        "struct ExecutionPlan",
        "struct ExecutionStage",
        "struct ModelDescription",
        "struct ModelCapabilities",
        "trait ModelProvider",
        "struct BackendCapabilities",
        "struct BackendFeatures",
        "struct PolicyVersion",
    )
    for path in sorted((ROOT / "crates").rglob("*.rs")):
        text = path.read_text()
        for symbol in removed_layer:
            if symbol in text:
                errors.append(
                    f"{path.relative_to(ROOT)}: {symbol!r} re-introduces the removed plan layer"
                )
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Production dependency boundaries passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
