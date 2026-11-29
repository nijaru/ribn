#!/usr/bin/env python3
"""Check production dependency direction; development-only oracles may cross it."""

import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOWED = {
    "ribn-foundation": set(),
    "ribn-safetensors": {"ribn-foundation"},
    "ribn-hf": {"ribn-safetensors"},
    "ribn-batch": {"ribn-foundation"},
    "engine-bert": {"engine-nvidia", "ribn-batch", "ribn-foundation", "ribn-hf"},
    "engine-gemma4": {
        "engine-core",
        "engine-metal",
        "engine-nvidia",
        "ribn",
        "ribn-foundation",
        "ribn-hf",
        "ribn-safetensors",
    },
    "engine-inkling2": {"engine-gguf", "ribn"},
    "engine-core": {"ribn-foundation"},
    "ribn": {"ribn-foundation"},
    "ribn-text": {
        "engine-gemma4",
        "engine-gguf",
        "engine-qwen",
        "ribn",
        "ribn-foundation",
        "ribn-hf",
    },
    "ribn-server": {"ribn-text"},
    "engine-qwen": {
        "engine-core",
        "engine-gguf",
        "engine-nvidia",
        "ribn",
        "ribn-foundation",
    },
    "engine-gguf": {"engine-core"},
    "engine-nvidia": {"engine-core", "ribn-foundation"},
    "engine-metal": set(),
    "ribn-cli": {"engine-gguf", "ribn-server", "ribn-text"},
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
        invalid = (dependency_names(manifest, inherited) & members.keys()) - ALLOWED.get(name, set())
        if invalid:
            errors.append(
                f"{path.relative_to(ROOT)}: disallowed workspace dependency: {sorted(invalid)}"
            )
    for obsolete in (
        "crates/core/src/nvidia.rs",
        "crates/gguf/src/qwen.rs",
        "crates/cli/src/local.rs",
        "crates/core/src/runtime.rs",
        "crates/core/src/scheduler.rs",
        "crates/core/src/serving.rs",
        "crates/core/src/serving_runtime.rs",
        "crates/core/src/model.rs",
    ):
        if (ROOT / obsolete).exists():
            errors.append(f"{obsolete}: implementation is back in the wrong owner")
    # The model/backend seam is a prepared batch, continuation state and weight
    # descriptions. A plan/description/capability layer between them was removed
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
    for path in sorted((ROOT / "crates" / "core" / "src").rglob("*.rs")):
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
