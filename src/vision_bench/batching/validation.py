"""Bounding-box validation, clamping, and duplicate tracking for region inference."""

from __future__ import annotations

import math

from vision_bench.batching.types import (
    ImageRegions,
    RegionBox,
    RejectedRegion,
    ValidatedRegion,
)


def validate_box(
    box: RegionBox,
    image_width: int,
    image_height: int,
) -> tuple[tuple[int, int, int, int] | None, bool, str | None]:
    """Validate and clamp a bounding box to integer pixel bounds [0, W] x [0, H].

    Returns:
        (clamped_xyxy or None, was_clamped, rejection_reason or None)
    """
    coords = (box.x1, box.y1, box.x2, box.y2)
    if any(not math.isfinite(v) for v in coords):
        return None, False, "non_finite_coordinates"

    if image_width <= 0 or image_height <= 0:
        return None, False, "invalid_image_dimensions"

    if box.x2 <= box.x1 or box.y2 <= box.y1:
        return None, False, "inverted_or_zero_area_box"

    # Completely outside the image canvas
    if box.x2 <= 0 or box.y2 <= 0 or box.x1 >= image_width or box.y1 >= image_height:
        return None, False, "completely_out_of_bounds"

    cx1 = max(0, min(image_width, int(math.floor(box.x1))))
    cy1 = max(0, min(image_height, int(math.floor(box.y1))))
    cx2 = max(0, min(image_width, int(math.ceil(box.x2))))
    cy2 = max(0, min(image_height, int(math.ceil(box.y2))))

    was_clamped = (
        box.x1 < 0 or box.y1 < 0 or box.x2 > image_width or box.y2 > image_height
    )

    if cx2 <= cx1 or cy2 <= cy1:
        return None, was_clamped, "degenerate_after_clamping"

    return (cx1, cy1, cx2, cy2), was_clamped, None


def validate_workload(
    images_regions: list[ImageRegions],
) -> tuple[list[ValidatedRegion], list[RejectedRegion]]:
    """Validate all regions across images, preserving exact original ordering indices.

    Edge cases explicitly handled:
    - Empty image list or images with empty region lists
    - Invalid bounding boxes (NaN/Inf, inverted, zero-area)
    - Partially out-of-bounds boxes (clamped) vs completely out-of-bounds (rejected)
    - Heterogeneous image dimensions
    - Duplicate bounding boxes (flagged via is_duplicate_box, preserved 1-to-1 in output)
    """
    valid: list[ValidatedRegion] = []
    rejected: list[RejectedRegion] = []
    seen_boxes: set[tuple[str, tuple[int, int, int, int]]] = set()
    global_idx = 0

    for img_idx, item in enumerate(images_regions):
        w, h = item.image.size
        for box in item.regions:
            clamped, was_clamped, reason = validate_box(box, w, h)
            if clamped is None:
                rejected.append(
                    RejectedRegion(
                        image_id=item.image_id,
                        region_id=box.region_id,
                        original_index=global_idx,
                        reason=reason or "invalid_box",
                    )
                )
            else:
                key = (item.image_id, clamped)
                is_dup = key in seen_boxes
                seen_boxes.add(key)
                area = (clamped[2] - clamped[0]) * (clamped[3] - clamped[1])
                valid.append(
                    ValidatedRegion(
                        image_id=item.image_id,
                        region_id=box.region_id,
                        image_index=img_idx,
                        original_index=global_idx,
                        box_clamped=clamped,
                        area=area,
                        was_clamped=was_clamped,
                        is_duplicate_box=is_dup,
                    )
                )
            global_idx += 1

    return valid, rejected
