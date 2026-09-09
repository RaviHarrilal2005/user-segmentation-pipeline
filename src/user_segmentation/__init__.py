"""Auditable batch user-segmentation pipeline."""

from .config import BusinessOutcomeApproval, SegmentationConfig
from .modeling import SegmentationRun, train_and_select

__all__ = [
    "BusinessOutcomeApproval",
    "SegmentationConfig",
    "SegmentationRun",
    "train_and_select",
]
