"""Tests for src/models/build.py. No pretrained weights are downloaded."""

from types import SimpleNamespace

import pytest
import torch
from torchvision import models

from src.models.build import cls_model

ALL = [("resnet", d) for d in ["18", "34", "50", "101", "152"]] + \
      [("vgg", d) for d in ["16", "19", "16bn", "19bn"]] + \
      [("densenet", d) for d in ["121", "169", "201"]] + [("inception", "v3")]
CTOR = {("resnet", "18"): "resnet18", ("resnet", "34"): "resnet34", ("resnet", "50"): "resnet50",
        ("resnet", "101"): "resnet101", ("resnet", "152"): "resnet152", ("vgg", "16"): "vgg16",
        ("vgg", "19"): "vgg19", ("vgg", "16bn"): "vgg16_bn", ("vgg", "19bn"): "vgg19_bn",
        ("densenet", "121"): "densenet121", ("densenet", "169"): "densenet169",
        ("densenet", "201"): "densenet201", ("inception", "v3"): "inception_v3"}


def args(net, depth, pretrained=False):
    return SimpleNamespace(net_type=net, depth=depth, pretrained=pretrained, num_class=5)


@pytest.mark.parametrize("net,depth", ALL)
def test_pretrained_maps_to_imagenet1k_v1(monkeypatch, net, depth):
    name = CTOR[(net, depth)]
    real = getattr(models, name)
    seen = {}

    def spy(weights=None, **kw):
        seen["weights"] = weights
        return real(weights=None, **({"aux_logits": True, "init_weights": False} if name == "inception_v3" else {}))

    monkeypatch.setattr(models, name, spy)
    cls_model(args(net, depth, pretrained=True))
    assert seen["weights"] is not None and seen["weights"].name == "IMAGENET1K_V1"
    assert seen["weights"] is models.get_model_weights(real).IMAGENET1K_V1


@pytest.mark.parametrize("net,depth", ALL)
def test_head_has_five_outputs(net, depth):
    m = cls_model(args(net, depth))
    head = {"resnet": lambda: m.fc, "inception": lambda: m.fc,
            "densenet": lambda: m.classifier, "vgg": lambda: m.classifier[6]}[net]()
    assert isinstance(head, torch.nn.Linear) and head.out_features == 5


def test_vgg19_is_non_bn_and_forward_shape():
    m = cls_model(args("vgg", "19")).eval()
    assert not any(isinstance(x, torch.nn.BatchNorm2d) for x in m.modules())
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 224, 224)).shape == (2, 5)


@pytest.mark.parametrize("net,depth", [("vgg", "20"), ("resnet", "19bn"), ("alexnet", "1")])
def test_unknown_returns_none(net, depth):
    assert cls_model(args(net, depth)) is None
