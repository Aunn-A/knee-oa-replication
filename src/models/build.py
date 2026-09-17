"""Port of ClsKL/utils/model.py (external/GradingKneeOA @ dc19c24).

Architectures, depth strings and head replacement are unchanged. Only change: the removed/deprecated
`pretrained=` argument becomes `weights=` pinned to IMAGENET1K_V1, which is what `pretrained=True`
always loaded (resnet50/101/152 now also offer V2, so V1 is named explicitly). See PORTING_NOTES.md.
"""

import torch
import torch.nn as nn
from torchvision import models


def _weights(enum, pretrained):
    return enum.IMAGENET1K_V1 if pretrained else None


def cls_model(args):
    if args.net_type == "resnet":
        if args.depth == "18":
            model = models.resnet18(weights=_weights(models.ResNet18_Weights, args.pretrained))
        elif args.depth == "34":
            model = models.resnet34(weights=_weights(models.ResNet34_Weights, args.pretrained))
        elif args.depth == "50":
            model = models.resnet50(weights=_weights(models.ResNet50_Weights, args.pretrained))
        elif args.depth == "101":
            model = models.resnet101(weights=_weights(models.ResNet101_Weights, args.pretrained))
        elif args.depth == "152":
            model = models.resnet152(weights=_weights(models.ResNet152_Weights, args.pretrained))
        else:
            return None

        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, args.num_class)

    elif args.net_type == "vgg":
        if args.depth == "16":
            model = models.vgg16(weights=_weights(models.VGG16_Weights, args.pretrained))
        elif args.depth == "19":
            model = models.vgg19(weights=_weights(models.VGG19_Weights, args.pretrained))
        elif args.depth == "16bn":
            model = models.vgg16_bn(weights=_weights(models.VGG16_BN_Weights, args.pretrained))
        elif args.depth == "19bn":
            model = models.vgg19_bn(weights=_weights(models.VGG19_BN_Weights, args.pretrained))
        else:
            return None

        num_ftrs = model.classifier[6].in_features
        feature_model = list(model.classifier.children())
        feature_model.pop()
        feature_model.append(nn.Linear(num_ftrs, args.num_class))
        model.classifier = nn.Sequential(*feature_model)

    elif args.net_type == "densenet":
        if args.depth == "121":
            model = models.densenet121(weights=_weights(models.DenseNet121_Weights, args.pretrained))
        elif args.depth == "169":
            model = models.densenet169(weights=_weights(models.DenseNet169_Weights, args.pretrained))
        elif args.depth == "201":
            model = models.densenet201(weights=_weights(models.DenseNet201_Weights, args.pretrained))
        else:
            return None

        in_features = model.classifier.in_features
        model.classifier = torch.nn.Linear(in_features, args.num_class)

    elif args.net_type == "inception":
        if args.depth == "v3":
            model = models.inception_v3(weights=_weights(models.Inception_V3_Weights, args.pretrained))
        else:
            return None

        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, args.num_class)

    else:
        return None

    return model
