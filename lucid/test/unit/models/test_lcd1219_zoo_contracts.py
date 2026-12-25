"""Three small zoo contracts (LCD-1219).

YOLOv1/v2 ignored the image size and returned detections in class order;
Score SDE read ``steps=0`` as "the default"; EfficientDet's batch norms used
the library's constants rather than the paper's.
"""

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.models._output import ObjectDetectionOutput

_YOLO = ["yolo_tiny", "yolo_v2"]


def _two_detections() -> ObjectDetectionOutput:
    """A weak box that leaves a 100x100 image, then a strong one inside it."""
    logits = lucid.zeros(1, 2, 3)
    logits[0, 0, 0] = 2.0
    logits[0, 1, 1] = 9.0
    boxes = lucid.tensor([[[-10.0, -10.0, 600.0, 600.0], [20.0, 20.0, 30.0, 30.0]]])
    return ObjectDetectionOutput(logits=logits, pred_boxes=boxes)


@pytest.fixture(scope="module", params=_YOLO)
def detector(request: pytest.FixtureRequest) -> nn.Module:
    return create_model(request.param, num_classes=3, score_thresh=0.7)


@pytest.mark.parametrize(
    ("args", "kwargs", "corner"),
    [
        (((100, 100),), {}, [100.0, 100.0]),
        (([(50, 80)],), {}, [80.0, 50.0]),
        ((), {"image_sizes": [(50, 80)]}, [80.0, 50.0]),
        ((), {"image_size": (100, 100)}, [100.0, 100.0]),
        ((), {}, [600.0, 600.0]),
    ],
)
def test_yolo_postprocess_clips_and_sorts(
    detector: nn.Module,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    corner: list[float],
) -> None:
    found = detector.postprocess(_two_detections(), *args, **kwargs)[0]
    scores = found["scores"].tolist()
    assert scores == sorted(scores, reverse=True)
    assert found["labels"].tolist() == [1, 0]
    assert found["boxes"][1, 2:].tolist() == corner
    assert (found["boxes"][1, 0].item() == 0.0) == bool(args or kwargs)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"image_sizes": []}, ValueError),
        ({"image_sizes": [(9, 9), (9, 9)]}, ValueError),
        ({"image_size": (9, 9), "image_sizes": [(9, 9)]}, TypeError),
    ],
)
def test_yolo_postprocess_refuses_bad_sizes(
    detector: nn.Module, kwargs: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        detector.postprocess(_two_detections(), **kwargs)


@pytest.mark.parametrize("method", ["pc", "euler", "ode"])
@pytest.mark.parametrize("steps", [0, -1])
def test_score_sde_refuses_steps_below_one(method: str, steps: int) -> None:
    model = create_model(
        "score_sde_vp_gen",
        sample_size=8,
        base_channels=8,
        channel_mult=(1,),
        num_res_blocks=1,
        resnet_groups=4,
        attention_resolutions=(),
    ).eval()
    with pytest.raises(ValueError, match="steps must be positive"):
        model.generate(method=method, steps=steps)


def test_efficientdet_batch_norms_use_the_paper_constants() -> None:
    model = create_model("efficientdet_d0", num_classes=3)
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert norms
    assert {(m.eps, m.momentum) for m in norms} == {(1e-3, 0.01)}
