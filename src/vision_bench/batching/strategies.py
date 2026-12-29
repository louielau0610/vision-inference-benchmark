"""Region-level batching strategies with OOM backoff, ordering restoration, and parity checks."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vision_bench.batching.types import (
    ImageRegions,
    RegionInferenceResult,
    RegionPrediction,
    ValidatedRegion,
)
from vision_bench.batching.validation import validate_workload
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.timing import cuda_sync, get_peak_memory_mb
from vision_bench.models.registry import LoadedModel

logger = get_logger("batching.strategies")

REGION_STRATEGIES = (
    "sequential",
    "per_image",
    "cross_image",
    "dynamic_microbatch",
)


@dataclass
class RegionParityAudit:
    """Strict correctness audit comparing a batched strategy against sequential reference."""

    strategy: str
    reference_strategy: str
    num_reference: int
    num_candidate: int
    missing_predictions: int
    extra_predictions: int
    ordering_exact: bool
    id_mapping_exact: bool
    top1_agreement: float
    top1_flip_count: int
    mean_abs_logit_diff: float
    max_abs_logit_diff: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


@dataclass
class FlippedRegionRecord:
    """Traceable per-region record when two runs disagree on Top-1 predicted class."""

    image_id: str
    region_id: str
    original_index: int
    bbox_xyxy: list[int] | None
    ref_top1_class: int
    cand_top1_class: int
    ref_confidence_margin: float
    cand_confidence_margin: float
    logit_diff_ref_class: float
    logit_diff_cand_class: float
    region_logit_mae: float
    region_logit_max_abs_diff: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DetailedRegionParityAudit:
    """Complete numerical, distributional, and flip-set parity comparison between two runs."""

    pair_name: str
    reference_label: str
    candidate_label: str
    num_evaluated_regions: int
    missing_predictions: int
    extra_predictions: int
    id_mapping_exact: bool
    ordering_exact: bool
    top1_agreement: float
    top1_flip_count: int
    top5_overlap_mean: float
    mean_abs_logit_diff: float
    max_abs_logit_diff: float
    logit_rmse: float
    cosine_similarity_mean: float
    cosine_similarity_min: float
    kl_divergence_mean: float
    kl_divergence_max: float
    flipped_region_ids: list[str]
    flipped_regions: list[FlippedRegionRecord]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["flipped_regions"] = [r.to_dict() for r in self.flipped_regions]
        return d


def _softmax_and_log_softmax_f64(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = logits.astype(np.float64)
    shifted = x - np.max(x, axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_p = shifted - lse
    return np.exp(log_p), log_p


def verify_region_parity_detailed(
    reference: RegionInferenceResult,
    candidate: RegionInferenceResult,
    reference_label: str,
    candidate_label: str,
    bbox_by_index: dict[int, tuple[int, int, int, int]] | None = None,
) -> DetailedRegionParityAudit:
    """Compute complete numerical, distributional, and traceable flip-set parity between two runs."""
    ref_preds = reference.predictions
    cand_preds = candidate.predictions

    ref_keys = [(p.image_id, p.region_id, p.original_index) for p in ref_preds]
    cand_keys = [(p.image_id, p.region_id, p.original_index) for p in cand_preds]

    ref_key_set = set(ref_keys)
    cand_key_set = set(cand_keys)
    missing = len(ref_key_set - cand_key_set)
    extra = len(cand_key_set - ref_key_set)
    ordering_exact = ref_keys == cand_keys
    id_mapping_exact = ref_key_set == cand_key_set and len(ref_keys) == len(cand_keys)

    cand_map = {(p.image_id, p.region_id, p.original_index): p for p in cand_preds}
    matched_ref: list[RegionPrediction] = []
    matched_cand: list[RegionPrediction] = []
    for rp in ref_preds:
        key = (rp.image_id, rp.region_id, rp.original_index)
        if key in cand_map:
            matched_ref.append(rp)
            matched_cand.append(cand_map[key])

    n = len(matched_ref)
    if n == 0:
        return DetailedRegionParityAudit(
            pair_name=f"{reference_label}_vs_{candidate_label}",
            reference_label=reference_label,
            candidate_label=candidate_label,
            num_evaluated_regions=0,
            missing_predictions=missing,
            extra_predictions=extra,
            id_mapping_exact=id_mapping_exact,
            ordering_exact=ordering_exact,
            top1_agreement=1.0 if len(ref_preds) == 0 else 0.0,
            top1_flip_count=0,
            top5_overlap_mean=1.0 if len(ref_preds) == 0 else 0.0,
            mean_abs_logit_diff=0.0,
            max_abs_logit_diff=0.0,
            logit_rmse=0.0,
            cosine_similarity_mean=1.0,
            cosine_similarity_min=1.0,
            kl_divergence_mean=0.0,
            kl_divergence_max=0.0,
            flipped_region_ids=[],
            flipped_regions=[],
        )

    ref_logits = np.stack([p.logits for p in matched_ref], axis=0).astype(np.float64)
    cand_logits = np.stack([p.logits for p in matched_cand], axis=0).astype(np.float64)
    num_classes = ref_logits.shape[1]

    diff = cand_logits - ref_logits
    abs_diff = np.abs(diff)
    mae = float(np.mean(abs_diff))
    max_ae = float(np.max(abs_diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))

    ref_norm = np.linalg.norm(ref_logits, axis=1)
    cand_norm = np.linalg.norm(cand_logits, axis=1)
    cos_sim = np.clip(
        np.sum(ref_logits * cand_logits, axis=1) / np.maximum(ref_norm * cand_norm, 1e-12),
        -1.0,
        1.0,
    )

    p_ref, log_p_ref = _softmax_and_log_softmax_f64(ref_logits)
    p_cand, log_p_cand = _softmax_and_log_softmax_f64(cand_logits)
    kl_per = np.maximum(np.sum(p_ref * (log_p_ref - log_p_cand), axis=1), 0.0)

    ref_sorted_p = np.sort(p_ref, axis=1)
    cand_sorted_p = np.sort(p_cand, axis=1)
    ref_margins = (
        ref_sorted_p[:, -1] - ref_sorted_p[:, -2] if num_classes >= 2 else ref_sorted_p[:, -1]
    )
    cand_margins = (
        cand_sorted_p[:, -1] - cand_sorted_p[:, -2] if num_classes >= 2 else cand_sorted_p[:, -1]
    )

    k = min(5, num_classes)
    ref_topk = np.argsort(-ref_logits, axis=1)[:, :k]
    cand_topk = np.argsort(-cand_logits, axis=1)[:, :k]
    top5_overlap = float(
        np.mean([len(set(ref_topk[i]).intersection(set(cand_topk[i]))) / k for i in range(n)])
    )

    flipped_ids: list[str] = []
    flipped_records: list[FlippedRegionRecord] = []
    for i, (rp, cp) in enumerate(zip(matched_ref, matched_cand, strict=True)):
        if rp.top1_class != cp.top1_class:
            flipped_ids.append(f"{rp.image_id}::{rp.region_id}")
            bbox = (
                list(bbox_by_index[rp.original_index])
                if bbox_by_index and rp.original_index in bbox_by_index
                else None
            )
            flipped_records.append(
                FlippedRegionRecord(
                    image_id=rp.image_id,
                    region_id=rp.region_id,
                    original_index=rp.original_index,
                    bbox_xyxy=bbox,
                    ref_top1_class=int(rp.top1_class),
                    cand_top1_class=int(cp.top1_class),
                    ref_confidence_margin=float(ref_margins[i]),
                    cand_confidence_margin=float(cand_margins[i]),
                    logit_diff_ref_class=float(diff[i, rp.top1_class]),
                    logit_diff_cand_class=float(diff[i, cp.top1_class]),
                    region_logit_mae=float(np.mean(abs_diff[i])),
                    region_logit_max_abs_diff=float(np.max(abs_diff[i])),
                )
            )

    flip_count = len(flipped_records)
    return DetailedRegionParityAudit(
        pair_name=f"{reference_label}_vs_{candidate_label}",
        reference_label=reference_label,
        candidate_label=candidate_label,
        num_evaluated_regions=n,
        missing_predictions=missing,
        extra_predictions=extra,
        id_mapping_exact=id_mapping_exact,
        ordering_exact=ordering_exact,
        top1_agreement=float(1.0 - flip_count / n),
        top1_flip_count=flip_count,
        top5_overlap_mean=top5_overlap,
        mean_abs_logit_diff=mae,
        max_abs_logit_diff=max_ae,
        logit_rmse=rmse,
        cosine_similarity_mean=float(np.mean(cos_sim)),
        cosine_similarity_min=float(np.min(cos_sim)),
        kl_divergence_mean=float(np.mean(kl_per)),
        kl_divergence_max=float(np.max(kl_per)),
        flipped_region_ids=flipped_ids,
        flipped_regions=flipped_records,
    )


def compare_flip_sets(
    first: DetailedRegionParityAudit,
    second: DetailedRegionParityAudit,
) -> dict[str, Any]:
    """Directly compare flipped region sets to verify whether equal flip counts reflect identical regions."""
    s1 = set(first.flipped_region_ids)
    s2 = set(second.flipped_region_ids)
    shared = sorted(s1 & s2)
    only_first = sorted(s1 - s2)
    only_second = sorted(s2 - s1)
    union_len = len(s1 | s2)
    return {
        "first_pair": first.pair_name,
        "second_pair": second.pair_name,
        "first_flip_count": len(s1),
        "second_flip_count": len(s2),
        "shared_flip_count": len(shared),
        "only_in_first": only_first,
        "only_in_second": only_second,
        "identical_flip_set": s1 == s2,
        "jaccard_similarity": (len(shared) / union_len) if union_len > 0 else 1.0,
    }


def verify_region_parity(
    reference: RegionInferenceResult,
    candidate: RegionInferenceResult,
) -> RegionParityAudit:
    """Verify 1-to-1 prediction parity, exact ID mapping, and ordering invariance."""
    ref_preds = reference.predictions
    cand_preds = candidate.predictions

    ref_keys = [(p.image_id, p.region_id, p.original_index) for p in ref_preds]
    cand_keys = [(p.image_id, p.region_id, p.original_index) for p in cand_preds]

    ref_key_set = set(ref_keys)
    cand_key_set = set(cand_keys)
    missing = len(ref_key_set - cand_key_set)
    extra = len(cand_key_set - ref_key_set)
    ordering_exact = ref_keys == cand_keys
    id_mapping_exact = ref_key_set == cand_key_set and len(ref_keys) == len(cand_keys)

    if len(ref_preds) == 0 and len(cand_preds) == 0:
        return RegionParityAudit(
            strategy=candidate.strategy,
            reference_strategy=reference.strategy,
            num_reference=0,
            num_candidate=0,
            missing_predictions=0,
            extra_predictions=0,
            ordering_exact=True,
            id_mapping_exact=True,
            top1_agreement=1.0,
            top1_flip_count=0,
            mean_abs_logit_diff=0.0,
            max_abs_logit_diff=0.0,
        )

    # Align by (image_id, region_id, original_index) for numerical comparison even if out of order
    cand_map = {(p.image_id, p.region_id, p.original_index): p for p in cand_preds}
    matched_ref: list[RegionPrediction] = []
    matched_cand: list[RegionPrediction] = []
    for rp in ref_preds:
        key = (rp.image_id, rp.region_id, rp.original_index)
        if key in cand_map:
            matched_ref.append(rp)
            matched_cand.append(cand_map[key])

    if not matched_ref:
        return RegionParityAudit(
            strategy=candidate.strategy,
            reference_strategy=reference.strategy,
            num_reference=len(ref_preds),
            num_candidate=len(cand_preds),
            missing_predictions=missing,
            extra_predictions=extra,
            ordering_exact=ordering_exact,
            id_mapping_exact=id_mapping_exact,
            top1_agreement=0.0,
            top1_flip_count=len(ref_preds),
            mean_abs_logit_diff=float("inf"),
            max_abs_logit_diff=float("inf"),
        )

    ref_logits = np.stack([p.logits for p in matched_ref], axis=0).astype(np.float64)
    cand_logits = np.stack([p.logits for p in matched_cand], axis=0).astype(np.float64)
    diffs = np.abs(cand_logits - ref_logits)

    ref_top1 = np.array([p.top1_class for p in matched_ref], dtype=np.int64)
    cand_top1 = np.array([p.top1_class for p in matched_cand], dtype=np.int64)
    flips = int(np.sum(ref_top1 != cand_top1))
    agreement = float(1.0 - flips / len(matched_ref))

    return RegionParityAudit(
        strategy=candidate.strategy,
        reference_strategy=reference.strategy,
        num_reference=len(ref_preds),
        num_candidate=len(cand_preds),
        missing_predictions=missing,
        extra_predictions=extra,
        ordering_exact=ordering_exact,
        id_mapping_exact=id_mapping_exact,
        top1_agreement=agreement,
        top1_flip_count=flips,
        mean_abs_logit_diff=float(np.mean(diffs)),
        max_abs_logit_diff=float(np.max(diffs)),
    )


class RegionBatchEngine:
    """Standalone multi-strategy region-level inference engine.

    Supports:
    - sequential: single-region B=1 execution (golden parity baseline)
    - per_image: batches all regions belonging to each image together
    - cross_image: packs regions across multiple images into fixed micro-batches
    - dynamic_microbatch: area-aware dynamic packing with adaptive OOM backoff

    Also supports two preprocessing pipelines for profiling/optimization studies:
    - 'pil_cpu': standard PIL crop -> resize -> to_tensor -> normalize on CPU
    - 'gpu_roi_align' / 'pinned_tensor': uploads parent image once to GPU and performs
      batched GPU crop+resize+normalize via roi_align / grid_sample + pinned H2D + channels_last
    """

    def __init__(
        self,
        loaded_model: LoadedModel,
        device: torch.device,
        precision: str = "fp32",
        max_batch_size: int = 32,
        preprocessing_mode: str = "pil_cpu",
        channels_last: bool = False,
        pin_memory: bool = False,
        forward_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.loaded_model = loaded_model
        self.model = loaded_model.model
        self.device = device
        self.precision = precision
        self.max_batch_size = max(1, int(max_batch_size))
        self.preprocessing_mode = preprocessing_mode
        self.channels_last = bool(channels_last and device.type == "cuda")
        self.pin_memory = bool(pin_memory and device.type == "cuda")
        self._custom_forward_fn = forward_fn

        if self.channels_last and loaded_model.spec.family in {"cnn", "lightweight_cnn"}:
            self.model = self.model.to(memory_format=torch.channels_last)

        self._mean_gpu = torch.tensor(
            loaded_model.spec.mean, device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._std_gpu = torch.tensor(
            loaded_model.spec.std, device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)

    def _run_forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Execute model forward pass under the configured precision policy."""
        if self._custom_forward_fn is not None:
            return self._custom_forward_fn(batch)

        if self.channels_last and self.loaded_model.spec.family in {"cnn", "lightweight_cnn"}:
            batch = batch.contiguous(memory_format=torch.channels_last)

        if self.precision == "fp32":
            return self.model(batch)
        if self.precision == "fp16_amp" and self.device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                return self.model(batch)
        if self.precision == "bf16_amp":
            amp_dev = "cuda" if self.device.type == "cuda" else "cpu"
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
                return self.model(batch)
        if self.precision == "fp16_cast" and self.device.type == "cuda":
            return self.model(batch.to(torch.float16))
        if self.precision == "bf16_cast":
            return self.model(batch.to(torch.bfloat16))
        return self.model(batch)

    def _crop_and_preprocess_pil(
        self,
        images: list[Image.Image],
        regions: list[ValidatedRegion],
    ) -> torch.Tensor:
        """Baseline CPU preprocessing: PIL crop + PIL resize + normalize."""
        tensors: list[torch.Tensor] = []
        for reg in regions:
            img = images[reg.image_index]
            crop = img.crop(reg.box_clamped)
            tensors.append(self.loaded_model.preprocess_crop_pil(crop))
        batch_cpu = torch.stack(tensors, dim=0)
        if self.pin_memory:
            batch_cpu = batch_cpu.pin_memory()
            return batch_cpu.to(self.device, non_blocking=True)
        return batch_cpu.to(self.device)

    def _crop_and_preprocess_gpu_batch(
        self,
        gpu_images: dict[int, torch.Tensor],
        regions: list[ValidatedRegion],
    ) -> torch.Tensor:
        """Optimized GPU preprocessing: slice already-resident GPU image tensor and resize on GPU."""
        out_size = self.loaded_model.spec.input_size
        crops: list[torch.Tensor] = []
        for reg in regions:
            img_t = gpu_images[reg.image_index]  # [1, 3, H, W] float32 on device
            x1, y1, x2, y2 = reg.box_clamped
            crop = img_t[:, :, y1:y2, x1:x2]
            resized = F.interpolate(
                crop,
                size=(out_size, out_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            crops.append(resized)
        batch = torch.cat(crops, dim=0)
        return (batch - self._mean_gpu) / self._std_gpu

    def _prepare_gpu_image_cache(
        self,
        images_regions: list[ImageRegions],
        valid_regions: list[ValidatedRegion],
    ) -> dict[int, torch.Tensor]:
        """Upload each unique parent image to the target device once as float32 in [0, 1]."""
        needed_indices = {r.image_index for r in valid_regions}
        cache: dict[int, torch.Tensor] = {}
        for idx in sorted(needed_indices):
            pil_img = images_regions[idx].image
            rgb = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
            arr = np.array(rgb, dtype=np.uint8, copy=True)
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            if self.pin_memory:
                t = t.pin_memory()
                t = t.to(self.device, non_blocking=True, dtype=torch.float32) / 255.0
            else:
                t = t.to(self.device, dtype=torch.float32) / 255.0
            cache[idx] = t
        return cache

    def _build_batches(
        self,
        valid_regions: list[ValidatedRegion],
        strategy: str,
    ) -> list[list[ValidatedRegion]]:
        """Partition validated regions into ordered execution batches according to strategy."""
        if not valid_regions:
            return []

        if strategy == "sequential":
            return [[r] for r in valid_regions]

        if strategy == "per_image":
            by_img: dict[int, list[ValidatedRegion]] = defaultdict(list)
            for r in valid_regions:
                by_img[r.image_index].append(r)
            batches: list[list[ValidatedRegion]] = []
            for img_idx in sorted(by_img.keys()):
                regs = by_img[img_idx]
                for start in range(0, len(regs), self.max_batch_size):
                    batches.append(regs[start : start + self.max_batch_size])
            return batches

        if strategy == "cross_image":
            return [
                valid_regions[start : start + self.max_batch_size]
                for start in range(0, len(valid_regions), self.max_batch_size)
            ]

        if strategy == "dynamic_microbatch":
            # Group regions by parent image locality + descending area for better cache locality,
            # while packing across images cleanly up to max_batch_size.
            # Exact input order is restored at the end via original_index!
            ordered = sorted(valid_regions, key=lambda r: (r.image_index, -r.area, r.original_index))
            return [
                ordered[start : start + self.max_batch_size]
                for start in range(0, len(ordered), self.max_batch_size)
            ]

        raise ValueError(
            f"Unknown region batching strategy '{strategy}'. Expected one of {REGION_STRATEGIES}."
        )

    def _execute_batch_with_oom_backoff(
        self,
        batch_regions: list[ValidatedRegion],
        images: list[Image.Image],
        gpu_cache: dict[int, torch.Tensor] | None,
    ) -> tuple[list[tuple[ValidatedRegion, np.ndarray]], list[int], int, float, float]:
        """Run a batch; on OOM, halve micro-batch size recursively down to B=1."""
        chunk_sizes: list[int] = []
        oom_retries = 0
        preprocess_ms = 0.0
        inference_ms = 0.0
        outputs: list[tuple[ValidatedRegion, np.ndarray]] = []

        queue: list[list[ValidatedRegion]] = [batch_regions]
        while queue:
            current = queue.pop(0)
            try:
                t_pre0 = time.perf_counter()
                if gpu_cache is not None:
                    batch_tensor = self._crop_and_preprocess_gpu_batch(gpu_cache, current)
                else:
                    batch_tensor = self._crop_and_preprocess_pil(images, current)
                cuda_sync(self.device)
                t_pre1 = time.perf_counter()
                preprocess_ms += (t_pre1 - t_pre0) * 1000.0

                t_inf0 = time.perf_counter()
                logits = self._run_forward(batch_tensor)
                cuda_sync(self.device)
                t_inf1 = time.perf_counter()
                inference_ms += (t_inf1 - t_inf0) * 1000.0

                logits_np = logits.detach().float().cpu().numpy()
                for reg, row in zip(current, logits_np, strict=True):
                    outputs.append((reg, row))
                chunk_sizes.append(len(current))
            except RuntimeError as exc:
                if not _is_oom_error(exc) or len(current) <= 1:
                    raise
                oom_retries += 1
                logger.warning(
                    "OOM during region micro-batch size=%d; retrying with halved chunks",
                    len(current),
                )
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                mid = len(current) // 2
                queue.insert(0, current[mid:])
                queue.insert(0, current[:mid])

        return outputs, chunk_sizes, oom_retries, preprocess_ms, inference_ms

    def run(
        self,
        images_regions: list[ImageRegions],
        strategy: str = "cross_image",
    ) -> RegionInferenceResult:
        """Execute end-to-end region inference and restore exact original region ordering."""
        if strategy not in REGION_STRATEGIES:
            raise ValueError(f"Unsupported strategy '{strategy}'. Choose from {REGION_STRATEGIES}.")

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        t_total0 = time.perf_counter()
        valid_regions, rejected = validate_workload(images_regions)

        if not valid_regions:
            t_total1 = time.perf_counter()
            peak_alloc, peak_res = get_peak_memory_mb(self.device)
            return RegionInferenceResult(
                strategy=strategy,
                predictions=[],
                rejected=rejected,
                num_valid_regions=0,
                num_batches_executed=0,
                batch_sizes_executed=[],
                oom_retries=0,
                preprocess_ms=0.0,
                inference_ms=0.0,
                total_ms=(t_total1 - t_total0) * 1000.0,
                peak_memory_mb=peak_alloc,
                peak_reserved_mb=peak_res,
                preprocessing_mode=self.preprocessing_mode,
            )

        batches = self._build_batches(valid_regions, strategy)
        images = [item.image for item in images_regions]

        total_pre_ms = 0.0
        total_inf_ms = 0.0
        total_oom_retries = 0
        executed_sizes: list[int] = []
        raw_outputs: list[tuple[ValidatedRegion, np.ndarray]] = []

        with torch.inference_mode():
            gpu_cache: dict[int, torch.Tensor] | None = None
            if self.preprocessing_mode == "gpu_tensor":
                t_up0 = time.perf_counter()
                gpu_cache = self._prepare_gpu_image_cache(images_regions, valid_regions)
                cuda_sync(self.device)
                total_pre_ms += (time.perf_counter() - t_up0) * 1000.0

            for batch_regs in batches:
                outs, sizes, retries, pre_ms, inf_ms = self._execute_batch_with_oom_backoff(
                    batch_regs, images, gpu_cache
                )
                raw_outputs.extend(outs)
                executed_sizes.extend(sizes)
                total_oom_retries += retries
                total_pre_ms += pre_ms
                total_inf_ms += inf_ms

        # Build predictions and restore exact input order using original_index
        predictions: list[RegionPrediction] = []
        for reg, logit_vec in raw_outputs:
            shifted = logit_vec.astype(np.float64) - float(np.max(logit_vec))
            probs = np.exp(shifted) / float(np.sum(np.exp(shifted)))
            top1_cls = int(np.argmax(logit_vec))
            top1_prob = float(probs[top1_cls])
            predictions.append(
                RegionPrediction(
                    image_id=reg.image_id,
                    region_id=reg.region_id,
                    original_index=reg.original_index,
                    top1_class=top1_cls,
                    top1_prob=top1_prob,
                    logits=logit_vec.astype(np.float32),
                )
            )

        predictions.sort(key=lambda p: p.original_index)
        cuda_sync(self.device)
        t_total1 = time.perf_counter()
        peak_alloc, peak_res = get_peak_memory_mb(self.device)

        return RegionInferenceResult(
            strategy=strategy,
            predictions=predictions,
            rejected=rejected,
            num_valid_regions=len(valid_regions),
            num_batches_executed=len(executed_sizes),
            batch_sizes_executed=executed_sizes,
            oom_retries=total_oom_retries,
            preprocess_ms=total_pre_ms,
            inference_ms=total_inf_ms,
            total_ms=(t_total1 - t_total0) * 1000.0,
            peak_memory_mb=peak_alloc,
            peak_reserved_mb=peak_res,
            preprocessing_mode=self.preprocessing_mode,
        )
