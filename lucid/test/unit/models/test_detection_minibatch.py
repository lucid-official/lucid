"""An image's share of an R-CNN training step does not depend on its content.

Faster and Mask R-CNN sample the same number of RoIs from an image without
objects as from one with them and keep more proposals while training; R-CNN
samples 32 positive and 96 background windows for its classifier (LCD-1238).
"""

import dataclasses

import pytest

import lucid
import lucid.nn as nn
from lucid.models import FasterRCNNConfig, MaskRCNNConfig, RCNNConfig, create_model
from lucid.models._utils._detection import (
    BalancedPositiveNegativeSampler,
    Matcher,
    assign_anchors_to_targets,
    select_training_samples,
)

_RESNET = {"backbone_layers": (1, 1, 1, 1), "fpn_out_channels": 32}
_HEADS: dict[str, dict[str, object]] = {
    "faster_rcnn_resnet50_fpn": {"roi_representation_size": 32},
    "mask_rcnn_resnet50_fpn": {
        "roi_representation": 32,
        "mask_hidden_channels": 16,
        "mask_num_convs": 1,
        "mask_predictor_hidden": 16,
    },
}


def _grid_boxes(count: int) -> lucid.Tensor:
    return lucid.tensor(
        [
            [float(i % 40) * 8, float(i // 40) * 8, float(i % 40) * 8 + 16, float(i // 40) * 8 + 16]
            for i in range(count)
        ]
    )


def _objects() -> dict[str, lucid.Tensor]:
    return {"boxes": lucid.tensor([[0.0, 0.0, 16.0, 16.0]]), "labels": lucid.tensor([1]).long()}


def _empty() -> dict[str, lucid.Tensor]:
    return {"boxes": lucid.zeros((0, 4)), "labels": lucid.zeros((0,)).long()}


class TestBoxHeadSampling:
    def test_an_empty_image_contributes_as_many_rois_as_one_with_objects(self) -> None:
        props = _grid_boxes(1000)
        boxes, labels, regression, matched = select_training_samples(
            [props, props],
            [_objects(), _empty()],
            Matcher(0.5, 0.5),
            BalancedPositiveNegativeSampler(512, 0.25),
            (10.0, 10.0, 5.0, 5.0),
            lucid.float32,
        )
        assert [int(b.shape[0]) for b in boxes] == [512, 512]
        assert labels[1].tolist() == [0] * 512
        assert matched[1].tolist() == [0] * 512
        assert tuple(regression[1].shape) == (512, 4)
        assert float(regression[1].abs().sum().item()) == 0.0

    @pytest.mark.parametrize("target", [_empty(), _objects()], ids=["empty", "objects"])
    def test_an_image_without_proposals(self, target: dict[str, lucid.Tensor]) -> None:
        boxes, labels, regression, matched = select_training_samples(
            [lucid.zeros((0, 4))],
            [target],
            Matcher(0.5, 0.5),
            BalancedPositiveNegativeSampler(512, 0.25),
            (10.0, 10.0, 5.0, 5.0),
            lucid.float32,
        )
        n = int(target["boxes"].shape[0])  # ground truth joins the proposals
        assert int(boxes[0].shape[0]) == n
        assert int(labels[0].shape[0]) == int(matched[0].shape[0]) == n
        assert tuple(regression[0].shape) == (n, 4)

    def test_cross_boundary_anchors_are_ignored_without_objects_too(self) -> None:
        anchors = lucid.tensor([[0.0, 0.0, 10.0, 10.0], [-5.0, 0.0, 10.0, 10.0]])
        labels, _ = assign_anchors_to_targets(
            anchors, lucid.zeros((0, 4)), Matcher(0.7, 0.3), (64, 64), ignore_cross_boundary=True
        )
        assert labels.tolist() == [0, -1]


class _Stop(Exception):
    """Ends a forward once the proposal layer was called."""


@pytest.mark.parametrize("factory", list(_HEADS))
class TestProposalCounts:
    def test_defaults_match_the_reference(self, factory: str) -> None:
        config_class = FasterRCNNConfig if factory.startswith("faster") else MaskRCNNConfig
        cfg = config_class()
        assert (cfg.rpn_pre_nms_top_n_train, cfg.rpn_post_nms_top_n_train) == (2000, 2000)
        assert (cfg.rpn_pre_nms_top_n, cfg.rpn_post_nms_top_n) == (1000, 1000)

    def test_a_saved_config_without_the_training_fields_loads(self, factory: str) -> None:
        config_class = FasterRCNNConfig if factory.startswith("faster") else MaskRCNNConfig
        saved = config_class(rpn_post_nms_top_n=7).to_dict()
        del saved["rpn_pre_nms_top_n_train"], saved["rpn_post_nms_top_n_train"]
        loaded = config_class.from_dict(saved)
        assert loaded.rpn_post_nms_top_n == 7
        assert loaded.rpn_post_nms_top_n_train == 2000

    @pytest.mark.parametrize("name", ["rpn_pre_nms_top_n_train", "rpn_post_nms_top_n_train"])
    def test_the_training_fields_are_validated(self, factory: str, name: str) -> None:
        config_class = FasterRCNNConfig if factory.startswith("faster") else MaskRCNNConfig
        with pytest.raises(ValueError, match=name):
            config_class(**{name: 0})

    def test_a_training_step_selects_the_proposal_count(self, factory: str) -> None:
        lucid.manual_seed(0)
        model = create_model(
            factory,
            num_classes=3,
            **_RESNET,
            **_HEADS[factory],
            rpn_post_nms_top_n=3,
            rpn_post_nms_top_n_train=6,
        )
        logits = [lucid.randn(1, 1, 8, 8)]
        deltas = [lucid.zeros(1, 4, 8, 8)]
        anchors = [_grid_boxes(64)]
        counts = []
        for training, for_loss in ((True, True), (True, False), (False, True)):
            model.train(training)
            proposals = model._rpn_proposals(  # type: ignore[operator]
                logits, deltas, anchors, (400, 400), for_loss
            )
            counts.append(int(proposals[0].shape[0]))
        assert counts == [6, 3, 3]

    @pytest.mark.parametrize("with_targets", [True, False])
    def test_the_forward_says_whether_there_are_targets(
        self, factory: str, with_targets: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lucid.manual_seed(0)
        model = create_model(factory, num_classes=3, **_RESNET, **_HEADS[factory])
        seen: list[object] = []

        def stop(*args: object) -> None:
            seen.append(args[-1])
            raise _Stop

        monkeypatch.setattr(type(model), "_rpn_proposals", stop)
        target = {
            "boxes": lucid.tensor([[4.0, 4.0, 40.0, 40.0]]),
            "labels": lucid.tensor([1]),
            "masks": lucid.ones(1, 64, 64),
        }
        with pytest.raises(_Stop):
            model(lucid.zeros(1, 3, 64, 64), targets=[target] if with_targets else None)
        assert seen == [with_targets]


@pytest.fixture(scope="module")
def rcnn_model() -> nn.Module:
    lucid.manual_seed(0)
    return create_model("rcnn", num_classes=3, roi_size=67, context_pad=0)


class TestRCNNClassifierMinibatch:
    @staticmethod
    def _proposals(positives: int, total: int) -> lucid.Tensor:
        near = [[0.0, 0.0, 16.0, 16.0]] * positives
        far = [[100.0, 100.0, 116.0, 116.0]] * (total - positives)
        return lucid.tensor(near + far)

    @staticmethod
    def _rows_read(
        model: nn.Module, proposals: lucid.Tensor, target: dict[str, lucid.Tensor]
    ) -> tuple[list[int], float]:
        n = int(proposals.shape[0])
        logits = nn.Parameter(lucid.zeros(n, 4))
        cls_loss, reg_loss = model._stage_losses(  # type: ignore[operator]
            logits, lucid.zeros(n, 12), proposals, target
        )
        cls_loss.backward()
        rows = logits.grad.abs().sum(dim=1).tolist()
        return [i for i, v in enumerate(rows) if v > 0], float(reg_loss.item())

    @pytest.mark.parametrize("positives, expected", [(100, 32), (5, 5)])
    def test_32_positive_and_the_rest_background(
        self, rcnn_model: nn.Module, positives: int, expected: int
    ) -> None:
        rows, _ = self._rows_read(rcnn_model, self._proposals(positives, 400), _objects())
        assert len(rows) == 128
        assert sum(1 for i in rows if i < positives) == expected

    def test_an_image_without_objects_draws_the_same_count(self, rcnn_model: nn.Module) -> None:
        rows, reg = self._rows_read(rcnn_model, self._proposals(0, 400), _empty())
        assert len(rows) == 128
        assert reg == 0.0

    def test_an_empty_minibatch_adds_no_loss(self) -> None:
        model = create_model("rcnn", num_classes=3, roi_size=67, context_pad=0, positive_fraction=0)
        rows, _ = self._rows_read(model, self._proposals(4, 4), _objects())
        assert rows == []

    def test_an_image_without_proposals_adds_no_loss(self, rcnn_model: nn.Module) -> None:
        cls_loss, reg_loss = rcnn_model._stage_losses(  # type: ignore[operator]
            lucid.zeros(0, 4), lucid.zeros(0, 12), lucid.zeros((0, 4)), _empty()
        )
        assert float(cls_loss.item()) == float(reg_loss.item()) == 0.0

    def test_minibatch_fields(self) -> None:
        cfg = RCNNConfig()
        assert (cfg.batch_size_per_image, cfg.positive_fraction) == (128, 0.25)
        saved = dataclasses.asdict(cfg)
        del saved["batch_size_per_image"], saved["positive_fraction"]
        assert RCNNConfig(**saved) == cfg
        with pytest.raises(ValueError, match="batch_size_per_image"):
            RCNNConfig(batch_size_per_image=0)
