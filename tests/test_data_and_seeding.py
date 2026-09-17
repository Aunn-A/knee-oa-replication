"""Tests for src/data/knee_sets.py, src/data/loader.py and src/utils/seeding.py on a synthetic folder."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.knee_sets import ImageFolder
from src.data.loader import data_load
from src.utils.seeding import seed_everything

MEAN, STD = 0.66133188, 0.21229856


@pytest.fixture
def fake_kneekl224(tmp_path):
    rng = np.random.default_rng(0)
    for split in ["train", "val", "test", "auto_test"]:
        for g in "01234":
            d = tmp_path / split / g
            d.mkdir(parents=True)
            for i in range(3):
                name = f"90000{g}{i}_1.png" if split == "auto_test" else f"90000{g}{i}{'LR'[i % 2]}.png"
                Image.fromarray(rng.integers(0, 256, (224, 224), dtype=np.uint8), mode="L").save(d / name)
    return tmp_path


def test_imagefolder_labels_and_rgb(fake_kneekl224):
    ds = ImageFolder(str(fake_kneekl224 / "test"))
    assert ds.class_to_idx == {str(g): g for g in range(5)}
    img, target, fname = ds[4]
    assert img.mode == "RGB" and img.size == (224, 224)
    a = np.asarray(img)
    assert np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])
    assert target == int(ds.imgs[4][0].split("/")[-2]) and fname.endswith(".png")


def test_eval_transform_is_totensor_normalize_only(fake_kneekl224):
    loaders, sizes, n_class = data_load(SimpleNamespace(data_dir=str(fake_kneekl224), batch_size=4, seed=0))
    assert n_class == 5 and sizes == {"train": 15, "val": 15, "test": 15, "auto_test": 15}
    x, y, names = next(iter(loaders["test"]))
    raw = np.asarray(Image.open(fake_kneekl224 / "test" / "0" / names[0]).convert("RGB"), dtype=np.float32) / 255
    expected = (torch.from_numpy(raw).permute(2, 0, 1) - MEAN) / STD
    assert x.shape == (4, 3, 224, 224) and torch.allclose(x[0], expected, atol=1e-5)


def test_seeded_train_loader_is_reproducible(fake_kneekl224):
    def one_epoch():
        seed_everything(123)
        loaders, _, _ = data_load(SimpleNamespace(data_dir=str(fake_kneekl224), batch_size=4, seed=123))
        return [(names, x) for x, _, names in loaders["train"]]
    a, b = one_epoch(), one_epoch()
    assert [n for n, _ in a] == [n for n, _ in b]
    assert all(torch.equal(xa, xb) for (_, xa), (_, xb) in zip(a, b))  # ColorJitter draws reproduce too


def test_seed_everything_sets_determinism_flags():
    seed_everything(7)
    r1 = torch.rand(3)
    seed_everything(7)
    assert torch.equal(r1, torch.rand(3))
    assert torch.backends.cudnn.deterministic is True and torch.backends.cudnn.benchmark is False
