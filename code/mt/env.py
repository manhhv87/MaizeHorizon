"""Ultralytics set-up for reproducible training, and software versions.

Ultralytics keeps its settings under the runs folder, works offline without
automatic downloads or installs, has its loggers off and skips its AMP check
(AMP stays on, as in the paper's runs).
"""

import functools
import importlib.metadata
import os
import platform
import subprocess
import sys
import sysconfig
import warnings
from pathlib import Path

from mt.paths import ULTRALYTICS_CFG_NAME

REQUIRED_CV2 = "4.10.0"
REQUIRED_TORCH_PREFIX = "2.11.0"
REQUIRED_ULTRALYTICS = "8.4.66"
_ULTRA_DIRS = ("RUNS_DIR", "WEIGHTS_DIR", "DATASETS_DIR")
_isolated_root = None
_guarded = []


class VersionGuardError(RuntimeError):
    """The imported Ultralytics is not the expected installation."""


class NetworkBlockedError(ConnectionError):
    """An Ultralytics network path was reached in an isolated process."""


def ultralytics_version() -> str:
    """Version of the installed ultralytics package, read without importing it.

    Returns:
        Version string.
    """
    mod = sys.modules.get("ultralytics")
    return (
        mod.__version__
        if mod is not None
        else importlib.metadata.version("ultralytics")
    )


def gpu_name():
    """Name of GPU 0 from nvidia-smi (no CUDA context is created).

    Returns:
        GPU name, or None.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    names = [s.strip() for s in out.splitlines() if s.strip()]
    return names[0] if names else None


def version_guard() -> dict:
    """Versions of the software of this process.

    Warns when cv2, torch or ultralytics differ from the versions used for the
    paper.

    Returns:
        Dict with python, cv2, torch, ultralytics, numpy, cuda and gpu.
    """
    import cv2
    import numpy
    import torch

    rec = dict(
        python=platform.python_version(),
        cv2=cv2.__version__,
        torch=torch.__version__,
        ultralytics=ultralytics_version(),
        numpy=numpy.__version__,
        cuda=torch.version.cuda,
        gpu=gpu_name(),
    )
    if (
        rec["cv2"] != REQUIRED_CV2
        or not rec["torch"].startswith(REQUIRED_TORCH_PREFIX)
        or rec["ultralytics"] != REQUIRED_ULTRALYTICS
    ):
        warnings.warn(
            f"cv2 {rec['cv2']}, torch {rec['torch']}, ultralytics"
            f" {rec['ultralytics']}: the results were produced with cv2"
            f" {REQUIRED_CV2}, torch {REQUIRED_TORCH_PREFIX} and ultralytics"
            f" {REQUIRED_ULTRALYTICS}; other versions may give slightly"
            " different numbers"
        )
    return rec


def _amp_check_stub(model=None, *args, **kwargs) -> bool:
    """Replacement of Ultralytics' AMP check.

    AMP is kept on without downloading a test model.
    """
    return True


def _network_blocked(*args, **kwargs):
    """Replacement of Ultralytics' network calls: raises NetworkBlockedError."""
    raise NetworkBlockedError(
        "ultralytics network access is disabled in this process"
    )


def _no_network_answer(*args, **kwargs):
    """Replacement of Ultralytics' optional online checks: answers None."""
    return None


def _offline_font_finder(config_dir):
    """Font lookup of Ultralytics' plotting that never downloads a font."""

    @functools.lru_cache
    def check_font(font="Arial.ttf"):
        from matplotlib import font_manager

        file = Path(config_dir) / Path(font).name
        if file.exists():
            return file
        matches = [s for s in font_manager.findSystemFonts() if font in s]
        return matches[0] if matches else None

    return check_font


def _guard_network(ul_utils) -> list:
    """Replace every network entry point of Ultralytics by a blocking stub.

    Returns the bindings.
    """
    import ultralytics.hub as ul_hub
    import ultralytics.hub.auth as ul_auth
    import ultralytics.hub.session as ul_session
    import ultralytics.hub.utils as ul_hub_utils
    import ultralytics.utils.callbacks.hub as cb_hub
    import ultralytics.utils.callbacks.platform as cb_platform
    import ultralytics.utils.checks as ul_checks
    import ultralytics.utils.downloads as ul_downloads
    import ultralytics.utils.events as ul_events

    is_url, safe_download = ul_downloads.is_url, ul_downloads.safe_download

    def offline_is_url(url, check=False):
        return False if check else is_url(url)

    def offline_safe_download(url, *args, **kwargs):
        if "://" not in str(url) and Path(str(url)).is_file():
            return safe_download(url, *args, **kwargs)
        raise NetworkBlockedError(
            f"download of {url} refused: ultralytics network access is disabled"
        )

    def no_update_available():
        return False

    def not_online():
        return False

    bindings = [
        (
            ul_checks,
            "check_font",
            _offline_font_finder(ul_utils.USER_CONFIG_DIR),
        ),
        (ul_downloads, "is_url", offline_is_url),
        (ul_downloads, "safe_download", offline_safe_download),
        (ul_downloads, "get_github_assets", _network_blocked),
        (ul_downloads, "get_google_drive_file_info", _network_blocked),
        (ul_checks, "check_latest_pypi_version", _no_network_answer),
        (ul_checks, "check_pip_update_available", no_update_available),
        (ul_utils, "is_online", not_online),
        (ul_events, "_post", _no_network_answer),
        (cb_platform, "resolve_platform_uri", _network_blocked),
        (ul_hub_utils, "request_with_credentials", _network_blocked),
        (ul_hub_utils, "requests_with_progress", _network_blocked),
        (ul_hub_utils, "smart_request", _network_blocked),
        (ul_hub, "login", _network_blocked),
        (ul_hub, "reset_model", _network_blocked),
        (ul_hub, "export_model", _network_blocked),
        (ul_hub, "get_export", _network_blocked),
    ]
    originals = [getattr(mod, attr) for mod, attr, _ in bindings]
    by_id = {id(old): new for old, (_, _, new) in zip(originals, bindings)}
    for name, mod in list(sys.modules.items()):
        if mod is not None and (
            name == "ultralytics" or name.startswith("ultralytics.")
        ):
            for attr, value in list(vars(mod).items()):
                if id(value) in by_id:
                    setattr(mod, attr, by_id[id(value)])
    ul_session.HUBTrainingSession.create_session = classmethod(_network_blocked)
    ul_auth.Auth.authenticate = _network_blocked
    ul_auth.Auth.auth_with_cookies = _network_blocked
    ul_events.events.enabled = False
    cb_hub.callbacks, cb_platform.callbacks, cb_platform._api_key = {}, {}, None
    ul_utils.AUTOINSTALL = ul_checks.AUTOINSTALL = False
    return bindings


def assert_network_guard() -> None:
    """Check that setup_ultralytics has isolated Ultralytics in this process.

    Raises:
        RuntimeError: If a guard is missing.
    """
    if not _guarded:
        raise RuntimeError(
            "the ultralytics network guard is not installed (call"
            " setup_ultralytics first)"
        )
    import ultralytics.utils as ul_utils
    import ultralytics.utils.callbacks.hub as cb_hub
    import ultralytics.utils.callbacks.platform as cb_platform
    import ultralytics.utils.checks as ul_checks
    import ultralytics.utils.events as ul_events

    bad = [
        f"{mod.__name__}.{attr}"
        for mod, attr, new in _guarded
        if getattr(mod, attr) is not new
    ]
    bad += [
        what
        for what, on in (
            ("events", ul_events.events.enabled),
            ("AUTOINSTALL", ul_utils.AUTOINSTALL),
            ("checks.AUTOINSTALL", ul_checks.AUTOINSTALL),
            ("hub callbacks", cb_hub.callbacks),
            ("platform callbacks", cb_platform.callbacks),
        )
        if on
    ]
    if bad:
        raise RuntimeError(f"ultralytics network guard broken: {bad}")


def assert_ultralytics_module(mod) -> None:
    """Check the imported Ultralytics package.

    Args:
        mod: The imported ultralytics module.

    Raises:
        VersionGuardError: Unless it is version 8.4.66 from this interpreter's
            site-packages.
    """
    site = {
        Path(sysconfig.get_paths()[k]).resolve() for k in ("purelib", "platlib")
    }
    where = Path(getattr(mod, "__file__", "") or "/").resolve()
    if getattr(mod, "__version__", None) != REQUIRED_ULTRALYTICS or not any(
        where.is_relative_to(s) for s in site
    ):
        raise VersionGuardError(
            f"ultralytics {getattr(mod, '__version__', None)} from {where}:"
            f" expected {REQUIRED_ULTRALYTICS} from {sorted(map(str, site))}"
        )


def setup_ultralytics(runs_root: Path) -> None:
    """Isolate Ultralytics before its first import.

    Settings under <runs_root>/_ultralytics_cfg, offline, no auto-install,
    loggers off, the weights, runs and datasets folders under runs_root, the AMP
    check skipped and every network path blocked. Calling it again with the same
    folder does nothing.

    Args:
        runs_root: Folder that holds the Ultralytics settings and folders.

    Raises:
        RuntimeError: If Ultralytics was imported before without this isolation.
    """
    global _isolated_root, _guarded
    root = Path(runs_root).resolve()
    if "ultralytics" in sys.modules:
        if _isolated_root == root:
            return
        raise RuntimeError(
            "ultralytics was imported before setup_ultralytics(); its settings"
            " may come from the user's settings file"
        )
    cfg = root / ULTRALYTICS_CFG_NAME
    cfg.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(cfg)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import ultralytics
    import ultralytics.engine.trainer as ul_trainer
    import ultralytics.utils as ul_utils

    assert_ultralytics_module(ultralytics)
    if not Path(ul_utils.SETTINGS_FILE).resolve().is_relative_to(root):
        raise RuntimeError(
            f"ultralytics settings file {ul_utils.SETTINGS_FILE} is not under"
            f" {root}"
        )
    if ul_utils.ONLINE:
        raise RuntimeError("ultralytics reports ONLINE despite YOLO_OFFLINE")
    dirs = dict(
        RUNS_DIR=root,
        WEIGHTS_DIR=root / "_weights",
        DATASETS_DIR=root / "_datasets",
    )
    ul_utils.SETTINGS.update(
        sync=False,
        hub=False,
        clearml=False,
        comet=False,
        dvc=False,
        mlflow=False,
        neptune=False,
        raytune=False,
        tensorboard=False,
        wandb=False,
        weights_dir=str(dirs["WEIGHTS_DIR"]),
        runs_dir=str(dirs["RUNS_DIR"]),
        datasets_dir=str(dirs["DATASETS_DIR"]),
    )
    for name, mod in list(sys.modules.items()):
        if mod is not None and (
            name == "ultralytics" or name.startswith("ultralytics.")
        ):
            for const in _ULTRA_DIRS:
                if isinstance(getattr(mod, const, None), Path):
                    setattr(mod, const, dirs[const])
    _guarded = _guard_network(ul_utils)
    # Keep AMP on without Ultralytics' check, which would download a test model.
    ul_trainer.check_amp = _amp_check_stub
    _isolated_root = root
    assert_network_guard()
