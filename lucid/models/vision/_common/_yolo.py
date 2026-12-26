"""Config validation the four YOLO generations share."""

import warnings
from typing import Protocol, Self, override

from lucid.models._base import ModelConfig
from lucid.models._utils._common import check_non_negative, check_positive, check_probability

__all__ = ["LossWeightedYOLOConfig", "check_yolo_head"]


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


class LossWeightedYOLOConfig(ModelConfig):
    """Base of the YOLO configs whose ``lambda_coord`` / ``lambda_noobj`` defaults moved.

    YOLOv2 and YOLOv3 configs saved with the former defaults, 5.0 and 0.5,
    load with those values kept and a warning.
    """

    @override
    @classmethod
    def from_dict(cls, d: dict[str, object]) -> Self:
        """Rebuild a saved config, as :meth:`ModelConfig.from_dict` does.

        Parameters
        ----------
        d : dict[str, object]
            Field-name to value mapping, as :meth:`ModelConfig.to_dict` writes it.

        Returns
        -------
        Self
            The config, with the saved values unchanged.

        Warns
        -----
        UserWarning
            If it holds ``lambda_coord=5.0`` with ``lambda_noobj=0.5``.
        """
        config = super().from_dict(d)
        saved = (getattr(config, "lambda_coord", None), getattr(config, "lambda_noobj", None))
        if saved == (5.0, 0.5):
            warnings.warn(
                f"{cls.__name__}: the loaded config has lambda_coord=5.0 and "
                "lambda_noobj=0.5, the old defaults, and the loss applies them.  The "
                "current defaults are 1.0 and 1.0; pass lambda_coord=1.0, "
                "lambda_noobj=1.0 (or edit the saved config) to use those.",
                UserWarning,
                stacklevel=2,
            )
        return config
