"""Persistent snapshots ("pins") of completed inference results.

A pin is self-contained: the LR, SR and optional HR images are copied into
``data/sr_infer/pins/<pin_id>/`` together with a ``meta.json``.  Rendering a
pin never loads a model or touches the GPU.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path

from .browse import thumbnail_bytes
from .config import IMAGE_EXTS, Settings
from .paths import display_path
from .runs import scan_runs

logger = logging.getLogger("sr_infer.pins")

_PIN_ID_RE = re.compile(r"^[0-9A-Za-z_-]+$")
_VALID_ROLES = ("lr", "sr", "hr")


class PinStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()

    @property
    def root(self) -> Path:
        return self.settings.pins_dir

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Validation / lookup
    # ------------------------------------------------------------------

    def _pin_dir(self, pin_id: str) -> Path:
        if not _PIN_ID_RE.fullmatch(pin_id or ""):
            raise ValueError("非法的固定结果 ID")
        path = (self.root / pin_id).resolve()
        try:
            path.relative_to(self.root.resolve())
        except ValueError:
            raise ValueError("非法的固定结果路径") from None
        return path

    def _read_meta(self, pin_id: str) -> dict[str, object]:
        path = self._pin_dir(pin_id) / "meta.json"
        if not path.is_file():
            raise FileNotFoundError("固定结果不存在")
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"固定结果元数据损坏：{exc}") from exc
        if not isinstance(meta, dict):
            raise ValueError("固定结果元数据格式错误")
        meta["id"] = pin_id
        return meta

    def _iter_metas(self):
        root = self.root
        if not root.is_dir():
            return
        for child in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
            if not child.is_dir() or child.name.startswith("."):
                continue
            try:
                yield self._read_meta(child.name)
            except (FileNotFoundError, ValueError):
                logger.warning("skip invalid pin directory: %s", child)

    def _find_existing(self, result: dict[str, object]) -> dict[str, object] | None:
        lr_path = str(result.get("lr_path") or "")
        sr_path = str(result.get("sr_path") or "")
        checkpoint_path = str(result.get("checkpoint_path") or "")
        for meta in self._iter_metas():
            source = meta.get("source")
            if not isinstance(source, dict):
                continue
            if (
                str(source.get("lr_path") or "") == lr_path
                and str(source.get("sr_path") or "") == sr_path
                and str(source.get("checkpoint_path") or "") == checkpoint_path
            ):
                return meta
        return None

    # ------------------------------------------------------------------
    # Create / list / detail / delete
    # ------------------------------------------------------------------

    def _training_snapshot(self, run_name: str) -> tuple[dict, dict]:
        if not run_name:
            return {}, {}
        for run in scan_runs(self.settings):
            if run.get("name") == run_name:
                info = run.get("info")
                log = run.get("log")
                return (
                    info if isinstance(info, dict) else {},
                    log if isinstance(log, dict) else {},
                )
        return {}, {}

    def create_from_result(
        self, result: dict[str, object], job_id: str
    ) -> tuple[dict[str, object], bool]:
        """Copy a completed job result into a pin.

        Returns ``(detail, already_pinned)``.  Pinning the same source result
        again returns the existing pin instead of creating a duplicate.
        """
        lr_abs = Path(str(result.get("lr_abs_path") or ""))
        sr_abs = Path(str(result.get("sr_abs_path") or ""))
        if not lr_abs.is_file():
            raise ValueError(f"LR 原图不存在，无法固定：{lr_abs}")
        if not sr_abs.is_file():
            raise ValueError(f"SR 结果不存在，无法固定：{sr_abs}")

        hr = result.get("hr")
        hr_meta = hr if isinstance(hr, dict) else {}
        hr_abs = (
            Path(str(hr_meta.get("abs_path")))
            if hr_meta.get("abs_path")
            else None
        )
        if hr_abs is not None and not hr_abs.is_file():
            logger.warning("HR image missing at pin time: %s", hr_abs)
            hr_abs = None

        self.ensure()
        pin_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
        pin_dir = self._pin_dir(pin_id)

        lr_ext = lr_abs.suffix.lower()
        if lr_ext not in IMAGE_EXTS:
            lr_ext = ".png"
        lr_file = f"lr{lr_ext}"
        sr_file = "sr.png"

        dataset = result.get("dataset") if isinstance(result.get("dataset"), dict) else None
        lr_type = str((dataset or {}).get("lr_type") or "")
        title_parts = [str(result.get("lr_name") or lr_abs.name)]
        if lr_type:
            title_parts.append(lr_type)
        title_parts.append(f"{result.get('run')}/{result.get('checkpoint')}")
        title = " · ".join(title_parts)

        training, training_log = self._training_snapshot(str(result.get("run") or ""))

        with self._lock:
            # Re-check under the lock so two simultaneous pin requests cannot
            # create duplicates.
            existing = self._find_existing(result)
            if existing is not None:
                return self.detail(str(existing["id"])), True

            pin_dir.mkdir(parents=True, exist_ok=False)
            try:
                shutil.copy2(lr_abs, pin_dir / lr_file)
                shutil.copy2(sr_abs, pin_dir / sr_file)

                images: dict[str, dict[str, object]] = {
                    "lr": {
                        "file": lr_file,
                        "name": result.get("lr_name") or lr_abs.name,
                        "width": result.get("lr_width"),
                        "height": result.get("lr_height"),
                    },
                    "sr": {
                        "file": sr_file,
                        "name": result.get("sr_name") or sr_abs.name,
                        "width": result.get("sr_width"),
                        "height": result.get("sr_height"),
                    },
                }

                if hr_abs is not None:
                    hr_ext = hr_abs.suffix.lower()
                    if hr_ext not in IMAGE_EXTS:
                        hr_ext = ".png"
                    hr_file = f"hr{hr_ext}"
                    shutil.copy2(hr_abs, pin_dir / hr_file)
                    images["hr"] = {
                        "file": hr_file,
                        "name": hr_meta.get("name") or hr_abs.name,
                        "width": hr_meta.get("width"),
                        "height": hr_meta.get("height"),
                    }

                created_at = datetime.now().isoformat(timespec="seconds")
                meta: dict[str, object] = {
                    "version": 1,
                    "id": pin_id,
                    "title": title,
                    "note": "",
                    "created_at": created_at,
                    "model": {
                        "model": result.get("model"),
                        "scale": result.get("scale"),
                        "run": result.get("run"),
                        "checkpoint": result.get("checkpoint"),
                        "checkpoint_path": result.get("checkpoint_path"),
                        "device": result.get("device"),
                        "elapsed_seconds": result.get("elapsed_seconds"),
                        "tile": result.get("tile"),
                        "tile_overlap": result.get("tile_overlap"),
                    },
                    "input": {
                        "lr_path": result.get("lr_path"),
                        "lr_abs_path": result.get("lr_abs_path"),
                        "lr_name": result.get("lr_name"),
                        "width": result.get("lr_width"),
                        "height": result.get("lr_height"),
                        "dataset": dataset,
                        "lr_type": lr_type or None,
                    },
                    "images": images,
                    "metrics": result.get("metrics"),
                    "metrics_note": result.get("metrics_note"),
                    "training": training,
                    "training_log": training_log,
                    "source": {
                        "job_id": job_id,
                        "lr_path": result.get("lr_path"),
                        "sr_path": result.get("sr_path"),
                        "hr_path": hr_meta.get("path"),
                        "checkpoint_path": result.get("checkpoint_path"),
                        "lr_abs_path": result.get("lr_abs_path"),
                        "sr_abs_path": result.get("sr_abs_path"),
                        "hr_abs_path": hr_meta.get("abs_path"),
                    },
                }

                tmp = pin_dir / "meta.json.tmp"
                tmp.write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                tmp.replace(pin_dir / "meta.json")
            except Exception:
                shutil.rmtree(pin_dir, ignore_errors=True)
                raise

        logger.info(
            "pinned %s (%s) LR=%s SR=%s HR=%s",
            pin_id,
            title,
            lr_file,
            sr_file,
            "yes" if hr_abs is not None else "no",
        )
        return self.detail(pin_id), False

    def list_pins(self) -> list[dict[str, object]]:
        pins: list[dict[str, object]] = []
        for meta in self._iter_metas():
            images = meta.get("images")
            if not isinstance(images, dict):
                continue
            sr = images.get("sr")
            if not isinstance(sr, dict):
                continue
            model = meta.get("model") if isinstance(meta.get("model"), dict) else {}
            input_info = meta.get("input") if isinstance(meta.get("input"), dict) else {}
            dataset = input_info.get("dataset") if isinstance(input_info.get("dataset"), dict) else {}
            pin_id = str(meta.get("id") or "")
            pins.append(
                {
                    "id": pin_id,
                    "title": meta.get("title") or pin_id,
                    "created_at": meta.get("created_at"),
                    "lr_name": input_info.get("lr_name"),
                    "lr_type": input_info.get("lr_type"),
                    "dataset": dataset.get("dataset") if isinstance(dataset, dict) else None,
                    "run": model.get("run"),
                    "checkpoint": model.get("checkpoint"),
                    "model": model.get("model"),
                    "scale": model.get("scale"),
                    "metrics": meta.get("metrics"),
                    "has_hr": "hr" in images,
                    "thumb_url": f"/api/pins/{pin_id}/image/sr?variant=thumb",
                    "sr_width": sr.get("width"),
                    "sr_height": sr.get("height"),
                }
            )
        pins.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return pins

    def detail(self, pin_id: str) -> dict[str, object]:
        meta = self._read_meta(pin_id)
        images = meta.get("images")
        if not isinstance(images, dict):
            raise ValueError("固定结果缺少图片信息")

        input_info = meta.get("input") if isinstance(meta.get("input"), dict) else {}
        model = meta.get("model") if isinstance(meta.get("model"), dict) else {}
        lr_type = str(input_info.get("lr_type") or "")
        lr_label = f"LR 推理输入（{lr_type}）" if lr_type else "LR 推理输入"

        labels = {
            "lr": lr_label,
            "sr": "SR 推理输出",
            "hr": "HR 高清真值",
        }
        detail_images: dict[str, dict[str, object]] = {}
        for role in _VALID_ROLES:
            info = images.get(role)
            if not isinstance(info, dict):
                continue
            detail_images[role] = {
                "role": role,
                "label": labels[role],
                "name": info.get("name"),
                "width": info.get("width"),
                "height": info.get("height"),
                "url": f"/api/pins/{pin_id}/image/{role}",
                "thumb_url": f"/api/pins/{pin_id}/image/{role}?variant=thumb",
            }

        if "lr" not in detail_images or "sr" not in detail_images:
            raise ValueError("固定结果缺少 LR/SR 图片")

        sr_info = detail_images.get("sr") or {}
        result = {
            "pinned": True,
            "pin_id": pin_id,
            "model": model.get("model"),
            "scale": model.get("scale"),
            "run": model.get("run"),
            "checkpoint": model.get("checkpoint"),
            "sr_width": sr_info.get("width"),
            "sr_height": sr_info.get("height"),
            "lr_width": input_info.get("width"),
            "lr_height": input_info.get("height"),
            "metrics": meta.get("metrics"),
            "metrics_note": meta.get("metrics_note"),
            "dataset": input_info.get("dataset"),
            "elapsed_seconds": model.get("elapsed_seconds"),
        }

        return {
            "id": pin_id,
            "title": meta.get("title") or pin_id,
            "note": meta.get("note") or "",
            "created_at": meta.get("created_at"),
            "meta": meta,
            "images": detail_images,
            "result": result,
        }

    def delete(self, pin_id: str) -> None:
        pin_dir = self._pin_dir(pin_id)
        if not pin_dir.is_dir():
            raise FileNotFoundError("固定结果不存在")
        with self._lock:
            shutil.rmtree(pin_dir)
        logger.info("deleted pin %s", pin_id)

    def image(self, pin_id: str, role: str) -> tuple[Path, dict[str, object]]:
        if role not in _VALID_ROLES:
            raise ValueError("非法的图片角色")
        meta = self._read_meta(pin_id)
        images = meta.get("images")
        if not isinstance(images, dict) or not isinstance(images.get(role), dict):
            raise FileNotFoundError("固定结果中没有这张图片")
        info = images[role]
        path = (self._pin_dir(pin_id) / str(info.get("file") or "")).resolve()
        try:
            path.relative_to(self._pin_dir(pin_id))
        except ValueError:
            raise ValueError("非法的固定图片路径") from None
        if not path.is_file():
            raise FileNotFoundError("固定图片文件不存在")
        return path, info

    def thumbnail(self, pin_id: str, role: str) -> tuple[bytes, str]:
        path, _ = self.image(pin_id, role)
        return thumbnail_bytes(self.settings, display_path(self.settings, path))

    def count(self) -> int:
        return sum(1 for _ in self._iter_metas())
