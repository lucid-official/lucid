"""Config validation the four YOLO generations share."""

from typing import Protocol

from lucid.models._utils._common import check_non_negative, check_positive, check_probability

__all__ = ["check_yolo_head"]


class _YOLOHeadConfig(Protocol):
    """What every YOLO config says about its classes, decoding and no-object loss."""

    @property
    def num_classes(self) -> int: ...
    @property
    def in_channels(self) -> int: ...
    @property
    def score_thresh(self) -> float: ...
    @property
    def nms_thresh(self) -> float: ...
    @property
    def lambda_noobj(self) -> float: ...


def check_yolo_head(config: _YOLOHeadConfig) -> None:
    """Refuse a YOLO head whose class count, thresholds or no-object weight cannot be used.

    Parameters
    ----------
    config : YOLOConfig or YOLOV2Config or YOLOV3Config or YOLOV4Config
        Any YOLO generation's configuration.

    Raises
    ------
    ValueError
        If ``num_classes`` or ``in_channels`` is not positive, a score or NMS
        threshold is outside ``[0, 1]``, or the no-object weight is negative.
    """
    owner = type(config).__name__
    check_positive(owner, num_classes=config.num_classes, in_channels=config.in_channels)
    check_probability(owner, score_thresh=config.score_thresh, nms_thresh=config.nms_thresh)
    check_non_negative(owner, lambda_noobj=config.lambda_noobj)
