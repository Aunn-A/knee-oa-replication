"""Grad-CAM on KL1 test cases for one ordinal and one cross-entropy checkpoint.

KL1 ("doubtful" OA) is the grade both arms fail on: recall 0.18-0.31 across every model we evaluated (F3). This
looks at where the network is attending on those cases, separately for KL1 knees it gets right and ones it gets wrong.

Method: Grad-CAM (Selvaraju et al. 2017) on `features[35]`, the ReLU after the last convolution of VGG-19, whose
activation map is 14x14 for a 224x224 input. The gradient of the score for the predicted class is taken with respect
to that map, average-pooled per channel to give channel weights, combined, passed through ReLU and resized to 224x224.
Overlaid on the input image; each panel is labelled with the true and predicted grade.

**This is qualitative.** It shows what one can see by eye in a handful of sampled cases. It is NOT a quantified
region-overlap measure: there are no joint-space segmentations in the release, so there is nothing to compute an
overlap against, and no statistic here is reported or tested. Sampling is seeded so the panels are reproducible,
but a different sample could look different. Treat it as illustration, not evidence.

Inputs:  outputs/runs/<run>/best.pt or state_dict.pt, data/interim/kneeKL224/test, predictions_test.csv
Output:  outputs/figures/F4_gradcam_kl1.png

Usage: python -m src.eval.gradcam
"""

import csv
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.models.build import cls_model

MEAN, STD, LAYER = 0.66133188, 0.21229856, 35
N_EACH = 4
MODELS = [("ordinal wm04 (seed 1)", "outputs/runs/e50a1c6e6461/1/best.pt", "outputs/runs/e50a1c6e6461/1"),
          ("cross-entropy (seed 0)", "outputs/runs/7dd7e51fb5d2/0/best.pt", "outputs/runs/7dd7e51fb5d2/0")]
OUT = "outputs/figures/F4_gradcam_kl1.png"


def load_model(weights):
    m = cls_model(SimpleNamespace(net_type="vgg", depth="19", pretrained=False, num_class=5))
    m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    for mod in m.modules():   # in-place ReLU breaks the backward hook; identical outputs either way
        if isinstance(mod, torch.nn.ReLU):
            mod.inplace = False
    return m.eval()


def gradcam(model, x):
    acts, grads = {}, {}
    layer = model.features[LAYER]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    out = model(x)
    cls = int(out.argmax(1))
    model.zero_grad()
    out[0, cls].backward()
    h1.remove(); h2.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-12), cls


def overlay(pil, cam):
    base = np.asarray(pil.convert("RGB"), dtype=float)
    heat = np.stack([np.clip(255 * cam * 1.4, 0, 255), np.clip(255 * (cam ** 1.6) * 0.5, 0, 255),
                     np.clip(255 * (1 - cam) * 0.35, 0, 255)], axis=-1)
    return Image.fromarray(np.clip(0.55 * base + 0.45 * heat, 0, 255).astype(np.uint8))


def main():
    rng = random.Random(0)
    rows = list(csv.DictReader(open("outputs/runs/e50a1c6e6461/1/predictions_test.csv", newline="")))
    kl1 = [r for r in rows if int(r["true_kl"]) == 1]
    correct = rng.sample([r for r in kl1 if int(r["pred_kl"]) == 1], N_EACH)
    wrong = rng.sample([r for r in kl1 if int(r["pred_kl"]) != 1], N_EACH)
    picks = [("correct", r) for r in correct] + [("wrong", r) for r in wrong]

    cell, pad, top = 224, 14, 74
    W = pad + len(picks) * (cell + pad)
    H = top + len(MODELS) * (cell + 46) + 16
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
        fs = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 12)
    except OSError:
        f = fs = ImageFont.load_default()
    d.text((pad, 14), "Grad-CAM on KL1 test knees, VGG-19 features[35]. Left 4: KL1 predicted correctly. "
                      "Right 4: KL1 misgraded. Qualitative illustration only, no region-overlap measure.", fill="black", font=f)

    for mi, (label, weights, run) in enumerate(MODELS):
        model = load_model(weights)
        y0 = top + mi * (cell + 46)
        d.text((pad, y0 - 18), label, fill="black", font=f)
        for pi, (kind, r) in enumerate(picks):
            path = os.path.join("data/interim", r["image"].split("ClsKLData/")[1])
            pil = Image.open(path).convert("RGB")
            arr = (np.asarray(pil, dtype=np.float32) / 255.0 - MEAN) / STD
            x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            cam, pred = gradcam(model, x)
            x0 = pad + pi * (cell + pad)
            img.paste(overlay(pil, cam), (x0, y0))
            d.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1],
                        outline=(30, 130, 60) if pred == 1 else (190, 50, 40), width=3)
            d.text((x0, y0 + cell + 4), f"{os.path.basename(path)}  true KL1 -> pred KL{pred}", fill="black", font=fs)
            if mi == 0:
                d.text((x0, top - 40), "correctly graded" if kind == "correct" else "misgraded", fill="#555", font=fs)
    os.makedirs("outputs/figures", exist_ok=True)
    img.save(OUT)
    print(f"wrote {OUT} ({len(picks)} KL1 cases x {len(MODELS)} models)")


if __name__ == "__main__":
    main()
