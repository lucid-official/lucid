"""``subtract_mutated_init``: what a base-rewriting start put in an adapter, taken out again (private)."""

import os
from collections.abc import Mapping

from lucid._tensor.tensor import Tensor
from lucid.peft._adapter_file import _AdapterFile
from lucid.peft._adapter_reading import _read_adapter
from lucid.peft._config import PeftConfig, PeftType
from lucid.peft.tuners.lora._config import LoraConfig, _LoraFields
from lucid.peft.tuners.lora._inits import _Init

_INITIAL = "path_initial_model_for_weight_conversion"


class _SubtractsInit:
    """The member a LoRA-family tuner shares: its state dict as a plain LoRA of the pristine base."""

    peft_config: dict[str, PeftConfig]

    def subtract_mutated_init(
        self,
        output_state_dict: Mapping[str, Tensor],
        adapter_name: str,
        kwargs: Mapping[str, object] | None = None,
    ) -> dict[str, Tensor]:
        r"""``output_state_dict`` with the effect of a base-rewriting start taken out of it.

        A ``"pissa"`` or ``"olora"`` start rewrote the base weight, so the trained factors are
        right only beside the rewritten base.  Given the adapter as it was saved right after
        initialisation, the change since then, :math:`s(BA - B_0A_0)`, is returned as the factors
        of a plain LoRA of twice the rank, :math:`[B\\;{-B_0}]` and :math:`[A;\\,A_0]`, which
        adds to the pristine base.  Any other start left the base alone, and the tensors are
        returned unchanged.

        Only tensors are returned.  The config that reads them has ``r`` and ``lora_alpha``
        doubled and ``init_lora_weights=True``;
        ``PeftModel.save_pretrained(path_initial_model_for_weight_conversion=...)`` writes both.
        The reference rewrites the live config here, which would no longer describe the layers;
        this leaves the model and ``output_state_dict`` as they are.

        Parameters
        ----------
        output_state_dict : dict of str to Tensor
            The adapter's tensors under their file keys, as
            :func:`~lucid.peft.get_peft_model_state_dict` gives them for a ``PeftModel``.
        adapter_name : str
            The adapter the tensors belong to.
        kwargs : dict of str to object, optional
            ``path_initial_model_for_weight_conversion``: the directory the adapter was saved to
            right after initialisation.  Needed for a ``"pissa"`` or ``"olora"`` start only.

        Returns
        -------
        dict of str to Tensor
            A new state dict.

        Raises
        ------
        ValueError
            There is no such adapter, the directory is not given for a start that needs it, or
            the adapter in it does not match (DoRA cannot be converted).
        FileNotFoundError
            The directory holds no adapter.

        Examples
        --------
        >>> import lucid
        >>> import lucid.nn as nn
        >>> from lucid.peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        >>> peft = get_peft_model(nn.Sequential(nn.Linear(6, 6)),
        ...                       LoraConfig(r=2, target_modules=["0"]))
        >>> state = get_peft_model_state_dict(peft)
        >>> plain = peft.base_model.subtract_mutated_init(state, "default")
        >>> sorted(plain) == sorted(state)
        True
        """
        config = self.peft_config.get(adapter_name)
        if config is None:
            raise ValueError(
                f"Adapter {adapter_name!r} not found; the model holds {list(self.peft_config)}."
            )
        assert isinstance(config, _LoraFields)  # the tuners that mix this in hold no other
        strategy = _Init.of(config.init_lora_weights)
        if not strategy.factorises:
            return dict(output_state_dict)
        directory = (kwargs or {}).get(_INITIAL)
        if directory is None:
            raise ValueError(
                f"init_lora_weights={config.init_lora_weights!r} rewrote the base weight; pass "
                f"kwargs={{{_INITIAL!r}: <the adapter saved right after initialisation>}}"
            )
        if not isinstance(directory, (str, os.PathLike)):
            raise TypeError(f"{_INITIAL} must be a path, got {type(directory).__name__}")
        initial = _read_adapter(directory)
        assert isinstance(config, LoraConfig)  # only LoRA has a start that rewrites the base
        if initial.config.peft_type != PeftType.LORA:
            raise ValueError(f"the adapter in {os.fspath(directory)!r} is not a LoRA adapter")
        assert isinstance(initial.config, LoraConfig)
        converted = strategy.to_plain(
            _AdapterFile(config, dict(output_state_dict)),
            _AdapterFile(initial.config, initial.state),
        )
        return converted.state
