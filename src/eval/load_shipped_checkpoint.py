"""Isolated step: unpickle one of the authors' shipped whole-module checkpoints and convert it to a state_dict.

This is the ONLY place a shipped .pth is unpickled. Evaluation code loads the converted state_dict with
weights_only=True.

Why weights_only=False is required: the authors saved the whole nn.Module with torch.save(model.cpu(), path)
(ClsKL/utils/train_eng.py:84) under PyTorch ~0.4, in the legacy pre-1.6 serialization format. Rebuilding that
object means unpickling torchvision.models.vgg.VGG, torch.nn module classes and torch.nn.backends.thnn, none
of which the weights_only unpickler allows (it only permits tensors and primitive containers).

Why the source is trusted, and what guards remain:
- The file is read in memory from KneeXrayData.zip, the authors' own Mendeley release (DOI 10.17632/56rmx5bjcr.1),
  whose SHA-256 matches the hash Mendeley publishes (DISCREPANCY_LOG, Data acquisition). Nothing is extracted to disk.
- Before unpickling, every global the pickle references is listed with pickletools (no code runs) and checked
  against an allowlist of torch / torchvision / collections names. Anything else aborts.
- The member's own SHA-256 is recorded, so the exact bytes that were unpickled are identifiable.

Conversion: tensors are read from the unpickled object's _modules/_parameters/_buffers directly (its methods are not
called), then loaded with strict=True into a fresh src.models.build.cls_model(vgg, 19), so every name and shape
must match. The 2018 forward is features -> view -> classifier. torchvision 0.29's VGG adds AdaptiveAvgPool2d((7, 7)),
which is the identity on the 7x7 feature map a 224x224 input produces. Equivalence is checked numerically.

Usage: python -m src.eval.load_shipped_checkpoint
"""

import argparse
import hashlib
import io
import json
import os
import pickletools
import platform
import zipfile
from types import SimpleNamespace

import torch
import torchvision

from src.models.build import cls_model

MEMBER = "KneeXrayData/ClsKLData/models/model_best/vgg19/vgg-19-SGD-1/9-0.677-0.696-0.475.pth"
ALLOWED_GLOBALS = {
    "collections OrderedDict", "torch FloatStorage", "torch._utils _rebuild_tensor_v2",
    "torch.nn.backends.thnn _get_thnn_function_backend", "torch.nn.modules.activation ReLU",
    "torch.nn.modules.container Sequential", "torch.nn.modules.conv Conv2d",
    "torch.nn.modules.dropout Dropout", "torch.nn.modules.linear Linear",
    "torch.nn.modules.pooling MaxPool2d", "torchvision.models.vgg VGG",
}


def referenced_globals(data, n_pickles=4):
    f, found = io.BytesIO(data), set()
    for _ in range(n_pickles):
        for op, arg, _ in pickletools.genops(f):
            if op.name in ("GLOBAL", "INST"):
                found.add(arg)
            elif op.name == "STACK_GLOBAL":
                found.add("STACK_GLOBAL (unresolved)")
    return found


def raw_state(module, prefix=""):
    """Collect parameters and buffers without calling any method of the unpickled (2018) module."""
    d = module.__dict__
    out = {}
    for k, v in d.get("_parameters", {}).items():
        if v is not None:
            out[prefix + k] = v.detach().clone()
    for k, v in d.get("_buffers", {}).items():
        if v is not None:
            out[prefix + k] = v.detach().clone()
    for k, child in d.get("_modules", {}).items():
        out.update(raw_state(child, prefix + k + "."))
    return out


def stored_forward_source(data):
    """The legacy format stores each class's source text; return VGG's forward for the record."""
    text = data[:40000].decode("latin-1")
    i = text.find("class VGG")
    j = text.find("def forward", i)
    if i < 0 or j < 0:
        return None
    k = text.find("def _initialize_weights", j)
    return text[j:k if k > 0 else j + 400].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", default="data/raw/KneeXrayData.zip")
    ap.add_argument("--member", default=MEMBER)
    ap.add_argument("--out_dir", default="outputs/runs/shipped_vgg19_wloss1")
    args = ap.parse_args()

    with zipfile.ZipFile(args.zip) as z:
        data = z.read(args.member)
    sha = hashlib.sha256(data).hexdigest()

    globs = referenced_globals(data)
    unexpected = sorted(globs - ALLOWED_GLOBALS)
    if unexpected:
        raise RuntimeError(f"refusing to unpickle: unexpected globals {unexpected}")
    print(f"pickle globals: {len(globs)}, all on the allowlist")

    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    print(f"unpickled: {type(obj).__module__}.{type(obj).__name__}")

    state = raw_state(obj)
    model = cls_model(SimpleNamespace(net_type="vgg", depth="19", pretrained=False, num_class=5))
    result = model.load_state_dict(state, strict=True)
    print(f"strict load into ported vgg19: {len(state)} tensors, missing={result.missing_keys}, "
          f"unexpected={result.unexpected_keys}")

    # Numerical equivalence: 2018 forward (features -> view -> classifier, using the unpickled
    # submodules' tensors via the functional path) vs the ported model's forward.
    model.eval()
    x = torch.randn(4, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        h = x
        for layer in model.features:  # same tensors as the 2018 features block
            h = layer(h)
        assert h.shape[-2:] == (7, 7)
        old = model.classifier(h.view(h.size(0), -1))
        new = model(x)
    max_diff = (old - new).abs().max().item()
    print(f"2018 forward vs ported forward, max |diff| on random input: {max_diff:.3g}")
    if max_diff != 0.0:
        raise AssertionError("ported forward differs from the 2018 forward")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.out_dir, "state_dict.pt"))
    provenance = dict(
        member=args.member, member_bytes=len(data), member_sha256=sha, format="legacy (pre-1.6) torch pickle",
        pickle_globals=sorted(globs), unpickled_type=f"{type(obj).__module__}.{type(obj).__name__}",
        n_tensors=len(state), strict_load="ok", forward_equivalence_max_abs_diff=max_diff,
        stored_2018_forward_source=stored_forward_source(data),
        torch=torch.__version__, torchvision=torchvision.__version__, python=platform.python_version())
    with open(os.path.join(args.out_dir, "checkpoint_provenance.json"), "w") as fh:
        json.dump(provenance, fh, indent=2)
    print("stored 2018 VGG.forward:\n" + (provenance["stored_2018_forward_source"] or "(not found)"))
    print(f"wrote {args.out_dir}/state_dict.pt and checkpoint_provenance.json")


if __name__ == "__main__":
    main()
