"""Training of one run with Ultralytics YOLO11s.

A single-class model is initialised from the COCO checkpoint of Ultralytics,
except the class head, and trained with one recipe: SGD for 2400 iterations, a
four-image mosaic switched off for the last 10 % of the epochs, no rescaling, no
validation or checkpoint selection (the EMA weights after the last iteration are
kept). Class-1 boxes are ignore regions: they get no target, and the
augmentation keeps them when they are cut. The training seed sets the image
order and every augmentation draw; D3rem adds Hosoya's remedy on each tile draw.
"""

import csv
import dataclasses
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import pickle
import random
import shutil
import sys
import tempfile
import time
import weakref
from pathlib import Path

import numpy as np
import torch

from mt import arms, env, ignore_loss, paths

RECIPE = dict(
    rect=False,
    multi_scale=0.0,
    batch=4,
    nbs=16,
    optimizer="SGD",
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=5e-4,
    warmup_epochs=3.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,
    cos_lr=False,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    cls_pw=0.0,
    mosaic=1.0,
    translate=0.1,
    fliplr=0.5,
    flipud=0.0,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    scale=0.0,
    degrees=0.0,
    shear=0.0,
    perspective=0.0,
    mixup=0.0,
    cutmix=0.0,
    copy_paste=0.0,
    bgr=0.0,
    val=False,
    single_cls=False,
    cache=False,
    fraction=1.0,
    freeze=None,
    compile=False,
    deterministic=True,
    workers=4,
    device=0,
    plots=False,
    save=True,
    save_period=-1,
    patience=100000,
    pretrained=False,
    amp=True,
    conf=0.001,
    iou=0.7,
    max_det=3000,
)
IMGSZ = {"T": 1920, "W": 960}
T_EPOCHS = 300
W_ITERATIONS = 2400
CLOSE_MOSAIC_FRACTION = 0.1
DATA_NAMES = {0: "plant", 1: "ignore"}
MODEL_NAMES = {0: "plant"}
WORKER_START = "spawn"
WORKER_TIMEOUT = 300
LOG_NAME = "train.log"
RECORD_NAME = "train_record.json"
YOLO11S_YAML = (
    Path(importlib.util.find_spec("ultralytics").origin).parent
    / "cfg"
    / "models"
    / "11"
    / "yolo11s.yaml"
)
IMG_FORMATS = frozenset(
    {
        "avif",
        "bmp",
        "dng",
        "heic",
        "heif",
        "jp2",
        "jpeg",
        "jpeg2000",
        "jpg",
        "mpo",
        "png",
        "tif",
        "tiff",
        "webp",
    }
)
_OOM_RETRY = (
    "CUDA out of memory with batch=",
    "CUDA backend memory error with batch=",
)
_TAL_CPU = "CUDA OutOfMemoryError in TaskAlignedAssigner"


class RunValidationError(RuntimeError):
    """A finished run fails the post-run checks."""


def _sha256(path):
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclasses.dataclass(frozen=True)
class RunConfig:
    """Everything that defines the training of one run.

    Attributes:
        run_id: Run identifier.
        campaign: "T" or "W".
        arm: Arm.
        fold: Held-out field.
        seed: Seed number.
        train_seed: Training seed (arms.train_seed).
        data_yaml: Path of data.yaml.
        model_yaml: Model file (yolo11s.yaml of Ultralytics).
        weights: Path of the COCO yolo11s.pt.
        weights_sha256: Expected SHA-256 of the weights.
        imgsz: Input size (T 1920, W 960).
        epochs: Epochs.
        close_mosaic: Last epochs without mosaic.
        batch: Batch size (4).
        remedy_gamma: Factor of Hosoya's remedy (D3rem), or None.
    """

    run_id: str
    campaign: str
    arm: str
    fold: str
    seed: int
    train_seed: int
    data_yaml: str
    model_yaml: str
    weights: str
    weights_sha256: str
    imgsz: int
    epochs: int
    close_mosaic: int
    batch: int
    remedy_gamma: int | None


def schedule(campaign, n_train, batch):
    """Epochs of a run and the epochs without mosaic.

    T: 300 epochs. W: the epochs that give 2400 iterations. Mosaic is off for
    the last 10 % of the epochs.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        n_train: Number of training images.
        batch: Batch size.

    Returns:
        (epochs, close_mosaic).

    Raises:
        ValueError: If the batches per epoch do not divide 2400.
    """
    if campaign == "T":
        epochs = T_EPOCHS
    else:
        nb = math.ceil(n_train / batch)
        if W_ITERATIONS % nb:
            raise ValueError(
                f"W fold with {n_train} frames: {nb} batches per epoch do not"
                f" divide {W_ITERATIONS}"
            )
        epochs = W_ITERATIONS // nb
    return epochs, round(epochs * CLOSE_MOSAIC_FRACTION)


def train_images(data_dir):
    """Image files of a run's training set.

    Args:
        data_dir: The run's data folder.

    Returns:
        Sorted paths.
    """
    folder = Path(data_dir) / "images" / "train"
    return sorted(
        p for p in folder.iterdir() if p.suffix[1:].lower() in IMG_FORMATS
    )


def run_config(campaign, arm, fold, seed, run_dir, weights=None):
    """Training configuration of a run whose data folder is written.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        arm: Arm (training label set), e.g. "D3".
        fold: Held-out field of the run (its leave-one-field-out fold).
        seed: Seed number, 0 to 4.
        run_dir: Folder of one run (runs/<run_id>).
        weights: Path of the COCO yolo11s.pt (default: weights/yolo11s.pt).

    Returns:
        RunConfig.
    """
    spec = arms.arm_spec(campaign, arm)
    data = Path(run_dir) / "data"
    epochs, close_mosaic = schedule(
        campaign, len(train_images(data)), RECIPE["batch"]
    )
    return RunConfig(
        run_id=f"{campaign}_{arm}_{fold}_s{seed}",
        campaign=campaign,
        arm=arm,
        fold=fold,
        seed=seed,
        train_seed=arms.train_seed(campaign, fold, seed),
        data_yaml=str((data / "data.yaml").resolve()),
        model_yaml=str(YOLO11S_YAML.resolve()),
        weights=str(weights or paths.WEIGHTS),
        weights_sha256=WEIGHTS_SHA256,
        imgsz=IMGSZ[campaign],
        epochs=epochs,
        close_mosaic=close_mosaic,
        batch=RECIPE["batch"],
        remedy_gamma=spec.gamma,
    )


def trainer_overrides(cfg, run_dir):
    """Ultralytics arguments of a run.

    The recipe plus model, data, size, schedule and seed.

    Args:
        cfg: Training configuration of the run (RunConfig).
        run_dir: Folder of one run (runs/<run_id>).

    Returns:
        Dict of arguments; outputs go to <run_dir>/train.
    """
    return {
        **RECIPE,
        "task": "detect",
        "mode": "train",
        "model": cfg.model_yaml,
        "data": cfg.data_yaml,
        "imgsz": cfg.imgsz,
        "epochs": cfg.epochs,
        "close_mosaic": cfg.close_mosaic,
        "batch": cfg.batch,
        "seed": cfg.train_seed,
        "project": str(Path(run_dir).resolve()),
        "name": "train",
        "exist_ok": False,
    }


def coco_state(path, sha256):
    """Weights of the COCO yolo11s.pt in fp32.

    Args:
        path: Path of yolo11s.pt.
        sha256: Its expected SHA-256.

    Returns:
        State dict.

    Raises:
        FileNotFoundError: If the file is missing.
        ValueError: If its SHA-256 differs.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path}: the COCO yolo11s.pt of Ultralytics (assets release"
            " v8.4.0) is needed"
        )
    if _sha256(path) != sha256:
        raise ValueError(
            f"{path}: sha256 differs from that of the yolo11s.pt used in the"
            f" paper ({sha256})"
        )
    from ultralytics.nn.tasks import torch_safe_load

    ckpt, _ = torch_safe_load(path)
    return (ckpt.get("ema") or ckpt["model"]).float().state_dict()


def transfer_weights(model, src):
    """Load every tensor of a state dict whose name and shape match the model.

    For the single-class YOLO11s, 493 of 499 tensors; the six tensors of the
    class head stay new.

    Args:
        model: The new model.
        src: State dict of the COCO checkpoint.

    Returns:
        Dict with transferred, total and missing.
    """
    from ultralytics.utils.torch_utils import intersect_dicts

    sd = model.state_dict()
    csd = intersect_dicts(src, sd)
    model.load_state_dict(csd, strict=False)
    return dict(
        transferred=len(csd), total=len(sd), missing=sorted(set(sd) - set(csd))
    )


class _IgnoreRandomPerspective:
    """RandomPerspective that keeps every cut class-1.

    Ignore) box with a positive size.
    """

    def apply_instances(self, labels, params=None):
        """Remember the classes of the boxes for box_candidates."""
        self._cls = np.asarray(labels["cls"]).reshape(-1).copy()
        try:
            return super().apply_instances(labels, params)
        finally:
            self._cls = None

    def box_candidates(self, box1, box2, **kwargs):
        """Stock filter for plants.

        Ignore boxes are kept while they have a size.
        """
        keep = super().box_candidates(box1, box2, **kwargs)
        w2, h2 = box2[2] - box2[0], box2[3] - box2[1]
        # Ignore boxes (class 1) are kept after any cut while they have a size;
        # plant boxes keep the stock filter.
        return np.where(self._cls == 1, (w2 > 0) & (h2 > 0), keep)


def replace_perspective(transforms):
    """Use IgnoreRandomPerspective in a transform pipeline.

    In place, so shared instances stay shared.

    Args:
        transforms: Transform pipeline of a dataset.

    Returns:
        The same pipeline.
    """
    _build()
    from ultralytics.data.augment import Compose, RandomPerspective

    seen = set()

    def walk(node):
        if node is None or id(node) in seen:
            return
        seen.add(id(node))
        if type(node) is RandomPerspective:
            node.__class__ = IgnoreRandomPerspective
        for child in node.transforms if isinstance(node, Compose) else ():
            walk(child)
        walk(getattr(node, "pre_transform", None))

    walk(transforms)
    return transforms


class _IgnoreYOLODataset:
    """YOLODataset with ignore boxes and, for remedy arms, Hosoya's remedy."""

    def __init__(self, *args, remedy=None, **kwargs):
        """Dataset with an optional remedy (gamma, campaign, fold, seed)."""
        self.remedy_cfg = remedy
        self.remedy = None
        self.worker_root = None
        super().__init__(*args, **kwargs)

    def __reduce__(self):
        """Pickle for spawned workers, which isolate Ultralytics first."""
        if self.worker_root is None:
            self.worker_root = tempfile.mkdtemp(
                prefix="mt_ultralytics_workers_"
            )
            weakref.finalize(self, shutil.rmtree, self.worker_root, True)
        buf = io.BytesIO()
        _SelfRefPickler(buf, self).dump(self.__dict__)
        return _rebuild_dataset, (self.worker_root, buf.getvalue())

    def build_transforms(self, hyp=None):
        """Stock transforms with IgnoreRandomPerspective."""
        return replace_perspective(super().build_transforms(hyp))

    def init_remedy(self, worker_seed):
        """Start this process's remedy stream."""
        self.remedy = arms.Remedy(*self.remedy_cfg, worker_seed)

    def get_image_and_label(self, index):
        """Stock image and labels; remedy arms degrade the image at random."""
        label = super().get_image_and_label(index)
        if self.remedy_cfg is not None:
            if self.remedy is None:
                self.init_remedy(torch.initial_seed() % 2**32)
            label["img"] = self.remedy(label["img"])
        return label


class _SelfRefPickler(pickle.Pickler):
    """Pickler that writes the owner object as a reference to itself."""

    def __init__(self, file, owner):
        """Pickler for the state of `owner`."""
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.owner = owner

    def persistent_id(self, obj):
        """Persistent id of the owner."""
        return "self" if obj is self.owner else None


class _SelfRefUnpickler(pickle.Unpickler):
    """Unpickler that resolves the owner reference."""

    def __init__(self, file, owner):
        """Unpickler into `owner`."""
        super().__init__(file)
        self.owner = owner

    def persistent_load(self, pid):
        """The owner for its persistent id."""
        if pid != "self":
            raise pickle.UnpicklingError(f"unknown persistent id {pid!r}")
        return self.owner


def _rebuild_dataset(worker_root, state):
    """Rebuild a pickled dataset in a worker process."""
    if "ultralytics" not in sys.modules:
        os.environ["YOLO_VERBOSE"] = "false"
        os.makedirs(worker_root, exist_ok=True)
        env.setup_ultralytics(
            Path(tempfile.mkdtemp(prefix="worker_", dir=worker_root))
        )
    _build()
    ds = IgnoreYOLODataset.__new__(IgnoreYOLODataset)
    ds.__dict__.update(_SelfRefUnpickler(io.BytesIO(state), ds).load())
    return ds


def seed_worker(worker_id):
    """Seed a DataLoader worker and start its remedy stream.

    Args:
        worker_id: Worker index.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    dataset = torch.utils.data.get_worker_info().dataset
    if getattr(dataset, "remedy_cfg", None) is not None:
        dataset.init_remedy(worker_seed)


def seeded_loader(
    dataset, batch, workers, shuffle, seed, timeout=WORKER_TIMEOUT
):
    """Training DataLoader seeded by the run's training seed.

    The generator draws the shuffle order and the workers' seeds, so image order
    and augmentation follow the seed. Workers are spawned and raise if no batch
    arrives for `timeout` seconds.

    Args:
        dataset: The dataset.
        batch: Batch size.
        workers: Number of workers.
        shuffle: Whether to shuffle.
        seed: Training seed.
        timeout: Seconds without a batch before an error.

    Returns:
        InfiniteDataLoader.

    Raises:
        RuntimeError: If workers are needed and the main module is not a file.
    """
    from ultralytics.data.build import InfiniteDataLoader

    batch = min(batch, len(dataset))
    nd = torch.cuda.device_count()
    nw = min(os.cpu_count() // max(nd, 1), workers)
    generator = torch.Generator()
    # Ultralytics seeds this generator with a constant; the run's training seed
    # makes the image order and the augmentation draws follow the seed.
    generator.manual_seed(seed)
    main = sys.modules["__main__"]
    main_file = getattr(main, "__file__", None)
    if (
        nw > 0
        and getattr(main, "__spec__", None) is None
        and main_file
        and not os.path.exists(main_file)
    ):
        raise RuntimeError(
            "spawned DataLoader workers re-import the main module, and"
            f" {main_file} is not a file: start this process from a script, -m"
            " or -c"
        )
    workers_kw = (
        dict(
            prefetch_factor=4,
            multiprocessing_context=WORKER_START,
            timeout=timeout,
        )
        if nw > 0
        else {}
    )
    return InfiniteDataLoader(
        dataset=dataset,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=nw,
        sampler=None,
        pin_memory=nd > 0,
        collate_fn=getattr(dataset, "collate_fn", None),
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
        **workers_kw,
    )


class _IgnoreTrainer:
    """DetectionTrainer of one run.

    Single-class ignore-aware model, checked datasets, seeded loaders.
    """

    def __init__(self, run, overrides, _callbacks=None):
        """Trainer of one RunConfig."""
        self.run = run
        self.transfer = None
        super().__init__(overrides=overrides, _callbacks=_callbacks)

    def get_dataset(self):
        """Dataset description.

        It must declare exactly the classes plant and ignore.
        """
        data = super().get_dataset()
        if data["names"] != DATA_NAMES or data["channels"] != 3:
            raise ValueError(
                f"data names {data['names']} / channels {data['channels']}:"
                f" expected {DATA_NAMES}, 3"
            )
        return data

    def build_dataset(self, img_path, mode="train", batch=None):
        """IgnoreYOLODataset.

        The training set is checked to keep every image.
        """
        from ultralytics.utils import colorstr
        from ultralytics.utils.torch_utils import unwrap_model

        cfg, train = self.args, mode == "train"
        remedy = (
            (
                self.run.remedy_gamma,
                self.run.campaign,
                self.run.fold,
                self.run.seed,
            )
            if train and self.run.remedy_gamma is not None
            else None
        )
        ds = IgnoreYOLODataset(
            img_path=img_path,
            imgsz=cfg.imgsz,
            batch_size=batch,
            augment=train,
            hyp=cfg,
            rect=cfg.rect or not train,
            cache=cfg.cache or None,
            single_cls=cfg.single_cls or False,
            stride=max(int(unwrap_model(self.model).stride.max()), 32),
            pad=0.0 if train else 0.5,
            prefix=colorstr(f"{mode}: "),
            task=cfg.task,
            classes=cfg.classes,
            data=self.data,
            fraction=cfg.fraction if train else 1.0,
            remedy=remedy,
        )
        if train:
            n_files = len(train_images(Path(img_path).parent.parent))
            classes = {
                int(c) for lb in ds.labels for c in lb["cls"].reshape(-1)
            }
            allowed = {0, 1}
            if len(ds) != n_files or not classes <= allowed:
                raise ValueError(
                    f"{img_path}: {len(ds)} of {n_files} images usable, classes"
                    f" {sorted(classes)} (allowed {sorted(allowed)})"
                )
        return ds

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        """Seeded DataLoader.

        The blank validation set loads in the main process.
        """
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        return seeded_loader(
            dataset,
            batch_size,
            self.args.workers if mode == "train" else 0,
            shuffle=mode == "train",
            seed=self.run.train_seed,
        )

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Single-class ignore-aware model with the COCO weights."""
        from ultralytics.utils import RANK

        if weights is not None:
            raise ValueError(
                "weights come from the run config only (pretrained=False)"
            )
        model = ignore_loss.IgnoreDetectionModel(
            cfg, ch=self.data["channels"], nc=1, verbose=verbose and RANK == -1
        )
        strides = [8.0, 16.0, 32.0]
        if (
            model.model[-1].nc != 1
            or model.end2end
            or model.stride.tolist() != strides
        ):
            raise ValueError(
                "the model must be single-class with the v8 Detect head at"
                f" strides {strides}"
            )
        self.transfer = transfer_weights(
            model, coco_state(self.run.weights, self.run.weights_sha256)
        )
        return model

    def set_model_attributes(self):
        """One class, named plant."""
        super().set_model_attributes()
        self.model.nc, self.model.names = 1, dict(MODEL_NAMES)


def _build():
    """Compose the ignore-aware classes once Ultralytics is isolated."""
    if "IgnoreTrainer" in globals():
        return
    env.assert_network_guard()
    from ultralytics.data.augment import RandomPerspective
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.detect import DetectionTrainer

    for name, mixin, base in (
        (
            "IgnoreRandomPerspective",
            _IgnoreRandomPerspective,
            RandomPerspective,
        ),
        ("IgnoreYOLODataset", _IgnoreYOLODataset, YOLODataset),
        ("IgnoreTrainer", _IgnoreTrainer, DetectionTrainer),
    ):
        globals()[name] = type(
            name,
            (mixin, base),
            {"__module__": __name__, "__doc__": mixin.__doc__},
        )


def __getattr__(name):
    """The composed classes, built on first access."""
    if name in (
        "IgnoreRandomPerspective",
        "IgnoreYOLODataset",
        "IgnoreTrainer",
    ):
        _build()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def train_run(cfg, run_dir):
    """Train one run into <run_dir>/train.

    Writes Ultralytics' outputs (weights/last.pt, results.csv) and
    train/train_record.json.

    Args:
        cfg: Training configuration of the run (RunConfig).
        run_dir: Folder of one run (runs/<run_id>).

    Returns:
        The training record.

    Raises:
        FileExistsError: If the run already holds a training.
        RuntimeError: If Ultralytics chooses another output folder.
    """
    env.setup_ultralytics(paths.RUNS_ROOT)
    run_dir = Path(run_dir).resolve()
    _build()
    from ultralytics.utils import LOGGER

    if (run_dir / "train").exists():
        raise FileExistsError(
            f"{run_dir} already holds a training; a run restarts from scratch"
        )
    versions = env.version_guard()
    log = logging.FileHandler(run_dir / LOG_NAME, encoding="utf-8")
    LOGGER.addHandler(log)
    try:
        t0 = time.time()
        trainer = IgnoreTrainer(cfg, trainer_overrides(cfg, run_dir))
        if Path(trainer.save_dir) != run_dir / "train":
            raise RuntimeError(
                f"ultralytics chose {trainer.save_dir}, not {run_dir / 'train'}"
            )
        trainer.train()
        seconds = time.time() - t0
    finally:
        LOGGER.removeHandler(log)
        log.close()
    flags = validate_run(trainer, run_dir)
    record = dict(
        run_id=cfg.run_id,
        campaign=cfg.campaign,
        arm=cfg.arm,
        fold=cfg.fold,
        seed=cfg.seed,
        train_seed=cfg.train_seed,
        remedy_gamma=cfg.remedy_gamma,
        imgsz=cfg.imgsz,
        epochs=cfg.epochs,
        close_mosaic=cfg.close_mosaic,
        effective_batch=trainer.batch_size,
        nbs=trainer.args.nbs,
        workers=trainer.train_loader.num_workers,
        iterations=cfg.epochs * len(trainer.train_loader),
        seconds=round(seconds, 1),
        amp=bool(trainer.amp),
        transfer=trainer.transfer,
        last_pt=str(trainer.last),
        flags=list(flags),
        versions=versions,
    )
    (Path(trainer.save_dir) / RECORD_NAME).write_text(
        json.dumps(record, indent=1, sort_keys=True) + "\n"
    )
    return record


def validate_run(trainer, run_dir):
    """Post-run checks, then delete best.pt.

    Effective batch, SGD, DataLoader workers, no out-of-memory retry, last.pt
    from the final epoch and finite losses.

    Args:
        trainer: The finished trainer.
        run_dir: Folder of one run (runs/<run_id>).

    Returns:
        Flags of the run (empty tuple, or tal_cpu_fallback).

    Raises:
        RunValidationError: If a check fails.
    """
    errors = []
    if trainer.batch_size != trainer.run.batch:
        errors.append(
            f"effective batch {trainer.batch_size} != {trainer.run.batch}"
        )
    if type(trainer.optimizer) is not torch.optim.SGD:
        errors.append(
            f"optimizer {type(trainer.optimizer).__name__} is not SGD"
        )
    if (
        trainer.device.type == "cuda"
        and trainer.train_loader.num_workers != RECIPE["workers"]
    ):
        errors.append(
            f"{trainer.train_loader.num_workers} DataLoader workers !="
            f" {RECIPE['workers']}"
        )
    log = (Path(run_dir) / LOG_NAME).read_text(
        encoding="utf-8", errors="replace"
    )
    if any(m in log for m in _OOM_RETRY):
        errors.append("out-of-memory batch retry in the log")
    ckpt = torch.load(trainer.last, map_location="cpu", weights_only=False)
    if ckpt.get("epoch") == -1:
        done = (ckpt.get("train_results") or {}).get("epoch") or [None]
        if done[-1] is None or round(float(done[-1])) != trainer.epochs:
            errors.append(
                f"stripped last.pt was saved after epoch {done[-1]}, not"
                f" {trainer.epochs}"
            )
    elif ckpt.get("epoch") != trainer.epochs - 1:
        errors.append(
            f"last.pt epoch {ckpt.get('epoch')} != {trainer.epochs - 1}"
        )
    with open(trainer.csv, newline="") as fh:
        rows = [
            {k.strip(): v for k, v in r.items()} for r in csv.DictReader(fh)
        ]
    if len(rows) != trainer.epochs:
        errors.append(
            f"results.csv has {len(rows)} rows, expected {trainer.epochs}"
        )
    bad = [
        (r.get("epoch"), k)
        for r in rows
        for k, v in r.items()
        if "loss" in k and not math.isfinite(float(v))
    ]
    if bad:
        errors.append(
            f"non-finite losses in results.csv (epoch, column): {bad[:5]}"
        )
    if errors:
        raise RunValidationError(f"{run_dir}: " + "; ".join(errors))
    Path(trainer.best).unlink(missing_ok=True)
    return ("tal_cpu_fallback",) if _TAL_CPU in log else ()


WEIGHTS_SHA256 = (
    "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
)
