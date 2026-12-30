"""Static check that the names `apply_liger_kernel_to_*` patch still exist in transformers.

Assigning to a name that was removed or renamed upstream silently does nothing, so every name a
feature flag block assigns must exist in the installed modeling module, except the intentional
version alternatives listed below. The test body parses `monkey_patch.py` and the modeling files
with `ast` only and runs on CPU, but the test session itself still imports torch and transformers
through `test/conftest.py` and `test/utils.py`.

Only direct module assignments are checked. This does not detect names bound at class-definition
time, writes through setattr, or changes made inside _patch_* helpers.
"""

import ast
import importlib.util

from importlib.metadata import version as installed_version
from pathlib import Path

import pytest

from packaging.version import Version

LIGER_PACKAGE = Path(importlib.util.find_spec("liger_kernel").submodule_search_locations[0])

# `modeling_x.nn = ...` swaps the module's local `torch.nn` binding (InternVL); every modeling file has `nn`.
MODULE_BINDINGS = {"nn"}

# Per modeling package, names that `monkey_patch.py` assigns for different transformers versions:
# at least one of them must exist. Every other assigned name must exist.
VERSION_ALTERNATIVES = {
    "qwen2_vl": {"Qwen2RMSNorm", "Qwen2VLRMSNorm"},  # Qwen2RMSNorm until 5.1, Qwen2VLRMSNorm from 5.2
    "qwen2_5_vl": {"Qwen2RMSNorm", "Qwen2_5_VLRMSNorm"},  # Qwen2RMSNorm until 5.1, Qwen2_5_VLRMSNorm from 5.2
}

# (package, name) -> first transformers version that defines the name; older versions are not checked.
# Routed experts were `DeepseekV3NaiveMoe` before 5.13, which is not patched there.
NAME_ADDED_IN = {
    ("deepseek_v3", "DeepseekV3Experts"): "5.13.0",
}

# Known gaps, keyed "<function>::<flag>" -> (first transformers version missing the name, issue).
# The strict xfail applies only from that version on. Remove an entry when its fix lands.
KNOWN_MISSING_TARGETS = {
    "apply_liger_kernel_to_glm4v_moe::swiglu": ("5.13.0", "#1820"),
    "apply_liger_kernel_to_qwen2_vl::rope": ("5.17.0", "#1630"),
    "apply_liger_kernel_to_qwen2_5_vl::rope": ("5.17.0", "#1630"),
    "apply_liger_kernel_to_llama4::cross_entropy": ("5.0.0", "#1699, #1741"),
    "apply_liger_kernel_to_ministral::cross_entropy": ("5.0.0", "#1699, #1741"),
    "apply_liger_kernel_to_mistral::cross_entropy": ("5.0.0", "#1699, #1741"),
    "apply_liger_kernel_to_nemotron::cross_entropy": ("5.0.0", "#1699, #1741"),
    "apply_liger_kernel_to_qwen2_vl::cross_entropy": ("5.0.0", "#1699, #1741"),
    "apply_liger_kernel_to_qwen2_5_vl::cross_entropy": ("5.0.0", "#1699, #1741"),
}


def _flag_of(node, flags, parents):
    """Name of the feature flag (a function parameter) guarding `node`, or None."""
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.If):
            for name in ast.walk(node.test):
                if isinstance(name, ast.Name) and name.id in flags:
                    return name.id
    return None


def _collect_patch_targets(source=None):
    """Group assignments by function, flag and modeling module."""
    if source is None:
        source = (LIGER_PACKAGE / "transformers" / "monkey_patch.py").read_text()
    tree = ast.parse(source)
    groups = {}
    for func in tree.body:
        if not (isinstance(func, ast.FunctionDef) and func.name.startswith("apply_liger_kernel_to_")):
            continue
        flags = {a.arg for a in func.args.args + func.args.kwonlyargs}
        parents = {child: parent for parent in ast.walk(func) for child in ast.iter_child_nodes(parent)}
        aliases = {}
        for node in ast.walk(func):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("transformers.models."):
                package = node.module.split(".")[2:]
                for alias in node.names:
                    if alias.name.startswith("modeling_") and len(package) == 1:
                        aliases[alias.asname or alias.name] = (package[0], alias.name)
        for node in ast.walk(func):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                # Only `modeling_x.Name = ...`; `modeling_x.nn.Foo` and `Class.forward` chains are not module names.
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id in aliases
                    and target.attr not in MODULE_BINDINGS
                ):
                    module = aliases[target.value.id]
                    flag = _flag_of(node, flags, parents) or "unconditional"
                    groups.setdefault((func.name, flag, module), set()).add(target.attr)
    return groups


def _top_level_names(source):
    names = set()
    stack = list(ast.parse(source).body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.If, ast.Try)):
            stack.extend(node.body + node.orelse + getattr(node, "finalbody", []))
            stack.extend(h_node for h in getattr(node, "handlers", []) for h_node in h.body)
    return names


def _params():
    for (func, flag, module), names in sorted(_collect_patch_targets().items()):
        key = f"{func}::{flag}"
        marks = []
        if key in KNOWN_MISSING_TARGETS:
            first_missing, issue = KNOWN_MISSING_TARGETS[key]
            marks.append(
                pytest.mark.xfail(
                    Version(installed_version("transformers")) >= Version(first_missing),
                    strict=True,
                    reason=f"{issue}: missing since transformers {first_missing}",
                )
            )
        yield pytest.param(module, sorted(names), id=f"{key}::{module[1]}", marks=marks)


def test_one_flag_can_patch_multiple_modules():
    source = """
def apply_liger_kernel_to_pair(norm=True):
    from transformers.models.a import modeling_a
    from transformers.models.b import modeling_b as other
    if norm:
        modeling_a.NormA = replacement
        other.NormB = replacement
"""
    assert _collect_patch_targets(source) == {
        ("apply_liger_kernel_to_pair", "norm", ("a", "modeling_a")): {"NormA"},
        ("apply_liger_kernel_to_pair", "norm", ("b", "modeling_b")): {"NormB"},
    }


def test_patch_targets_are_collected():
    # Guards against the AST walk silently matching nothing, which would make every case below vacuous.
    assert len(_collect_patch_targets()) > 20


@pytest.mark.parametrize("module, names", list(_params()))
def test_patched_name_exists_in_transformers(module, names):
    package, modeling = module
    current = Version(installed_version("transformers"))
    spec = importlib.util.find_spec("transformers")
    source_file = Path(spec.submodule_search_locations[0]) / "models" / package / f"{modeling}.py"
    if not source_file.exists():
        pytest.skip(f"transformers.models.{package}.{modeling} is not installed")
    existing = _top_level_names(source_file.read_text())
    alternatives = VERSION_ALTERNATIVES.get(package, set()) & set(names)
    required = {
        name for name in set(names) - alternatives if current >= Version(NAME_ADDED_IN.get((package, name), "0"))
    }
    missing = sorted(required - existing)
    assert not missing, f"{missing} do not exist in {modeling}; the patch is a silent no-op"
    assert not alternatives or alternatives & existing, f"none of {sorted(alternatives)} exist in {modeling}"
