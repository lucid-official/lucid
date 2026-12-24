"""``subtract_mutated_init``: the change an adapter made since initialisation, as LoRA factors (private)."""

from collections.abc import Mapping

import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.peft._state_dict import get_peft_model_state_dict
from lucid.peft.tuners.lora._inits import _rank_axis, _stacked


class _SubtractsInit:
    """The member a LoRA-family tuner shares: trained factors minus the initial ones, as one LoRA."""

    def subtract_mutated_init(
        self,
        output_state_dict: Mapping[str, Tensor],
        adapter_name: str,
        kwargs: Mapping[str, object] | None = None,
    ) -> dict[str, Tensor]:
        r"""The factors of :math:`\Delta W = AB - A_0B_0` as one LoRA of twice the rank.

        For a start that rewrote the base weight (PiSSA, OLoRA), whose trained factors are only
        right beside the rewritten base: ``output_state_dict`` holds the trained :math:`A, B` and
        the adapter named ``adapter_name`` in this model holds the initial :math:`A_0, B_0`
        (or ``kwargs["state_dict"]``, a state dict of this model, holds them under that name).
        The result is :math:`[A;\\,A_0]` along the rank axis and :math:`[B\\;{-B_0}]`, which
        adds to the pristine base.  Only the factor tensors come back; the adapter's config is not
        touched, so a config reading them needs twice the ``r`` and twice the ``lora_alpha``
        (``PeftModel.save_pretrained(path_initial_model_for_weight_conversion=...)`` writes both).

        Parameters
        ----------
        output_state_dict : dict of str to Tensor
            The trained adapter's tensors under file keys, from
            :func:`~lucid.peft.get_peft_model_state_dict` on the ``PeftModel`` or on this tuner.
        adapter_name : str
            The adapter of this model that holds the initial factors.
        kwargs : dict of str to object, optional
            ``state_dict``: a state dict of this tuner to read the initial factors from instead
            of its live parameters.

        Returns
        -------
        dict of str to Tensor
            The widened ``lora_A`` and ``lora_B`` tensors, under the keys of ``output_state_dict``.

        Raises
        ------
        ValueError
            There is no such adapter, or its factors do not pair with the trained ones (a layer
            missing, or a different shape).
        TypeError
            ``kwargs["state_dict"]`` is not a mapping.

        Examples
        --------
        >>> import lucid.nn as nn
        >>> from lucid.peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        >>> config = LoraConfig(r=2, target_modules=["0"])
        >>> peft = get_peft_model(nn.Sequential(nn.Linear(6, 6)), config)
        >>> peft.add_adapter("initial", config)
        >>> plain = peft.base_model.subtract_mutated_init(
        ...     get_peft_model_state_dict(peft), "initial")
        >>> plain["base_model.model.0.lora_A.weight"].shape
        (4, 6)
        """
        assert isinstance(self, nn.Module)  # the tuners that mix this in are modules
        given = (kwargs or {}).get("state_dict")
        if given is not None and not isinstance(given, Mapping):
            raise TypeError(f"state_dict must be a mapping, got {type(given).__name__}")
        initial = get_peft_model_state_dict(self, state_dict=given, adapter_name=adapter_name)
        trained = {k: v for k, v in output_state_dict.items() if _rank_axis(k) is not None}
        # This tuner's keys start at its own ``model``; a ``PeftModel``'s start one level above.
        start = {
            key: initial[name]
            for key in trained
            if (name := key.removeprefix("base_model.")) in initial
        }
        return _stacked(trained, start)
