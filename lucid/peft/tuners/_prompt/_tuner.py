"""What the three prompt-learning methods share: a tuner that holds prompts beside the model.

Prompt tuning, prefix tuning and p-tuning put nothing into the model's tree.
Each adapter is an encoder (``prompt_encoder[name]``) kept on the tuner, and
the tuner hooks the model's call sites (``lucid.peft.tuners._prompt._sites``)
so the active adapter's prompt is in front of the input — or in the
attention cache — whenever the model runs, through ``forward`` or its own
``generate`` alike.  What the method adds to that — the encoder, where the
prompt enters — is two class attributes of a subclass:

    class PromptTuningModel(_PromptLearningTuner, peft_type=PeftType.PROMPT_TUNING):
        _config_class = PromptTuningConfig
        _encoder_class = PromptEmbedding
"""

import copy
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import partial
from typing import ClassVar, Final, override

import lucid
import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.nn.hooks import RemovableHandle
from lucid.peft._config import PeftConfig, PromptLearningConfig, TaskType
from lucid.peft._conventions import _LAYER_ORDER_KEY
from lucid.peft._modules_to_save import ModulesToSaveWrapper
from lucid.peft._slots import _adapter_slots, _as_names, _outermost_slots
from lucid.peft.tuners._host import _AdapterHost, _TakeBack
from lucid.peft.tuners._layer import _check_adapter_name
from lucid.peft.tuners._plan import _Placement, _plan_modules_to_save, _set_submodule, _unplace
from lucid.peft.tuners._files import _FileContext, _FileFormat
from lucid.peft.tuners._prompt._encoder import _Injection, _PromptEncoder, _shares_decoder_layers
from lucid.peft.tuners._prompt._geometry import _fill_sizes
from lucid.peft.tuners._prompt._layout import _input_table, _is_encoder_decoder_layout, _Layout
from lucid.peft.tuners._prompt._sites import _Applied, _Hook
from lucid.utils.cache import Cache

#: The key an adapter file stores the prompt under, whatever the method.
_PROMPT_KEY: Final = "prompt_embeddings"


def _in_original(module: nn.Module, saved: Sequence[ModulesToSaveWrapper]) -> nn.Module:
    """``module``, or its counterpart in the original of the saved module it is or is under."""
    for wrapper in saved:
        if module is wrapper:
            return wrapper.original_module
        for path, below in wrapper._active_module().named_modules():
            if below is module:
                return wrapper.original_module.get_submodule(path)
    return module


class _PromptLearningTuner(_FileFormat, _AdapterHost):
    """Holds one prompt encoder per adapter and hooks the model so the active one is applied."""

    #: The config class this tuner takes, and the module that makes its prompt.
    _config_class: ClassVar[type[PromptLearningConfig]]
    _encoder_class: ClassVar[type[_PromptEncoder]]
    #: Rows a ``generate`` runs each prompt as; a model pickled before it was kept reads one.
    _per_prompt: int = 1
    #: The task the hooks were placed for; a model pickled before it was kept does not hold it.
    _hooked_task: TaskType | str | None

    def __init__(
        self,
        model: nn.Module,
        peft_config: PeftConfig,
        adapter_name: str = "default",
        low_cpu_mem_usage: bool = False,
        state_dict: dict[str, Tensor] | None = None,
    ) -> None:
        """Prompt ``model`` with ``peft_config`` under the name ``adapter_name``.

        The prompt encoder trains and the model is frozen.  ``ValueError`` if the model already
        holds adapters: ``unload()`` them first, or add the prompt to the ``PeftModel`` that holds them.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be an nn.Module, got {type(model).__name__}")
        kind = type(self)._config_class
        if not isinstance(peft_config, kind):
            raise TypeError(f"config must be a {kind.__name__}, got {type(peft_config).__name__}")
        if "peft_config" in model.__dict__:
            raise ValueError(
                "the model already holds adapters; unload() them before adding a prompt, "
                "or add the prompt to the PeftModel that holds them"
            )
        adapter_name = _check_adapter_name(adapter_name)
        super().__init__(model, peft_config, adapter_name, low_cpu_mem_usage, state_dict)
        self.model = model
        self.peft_config: dict[str, PeftConfig] = {}
        self.active_adapter = adapter_name
        self.prompt_encoder: nn.ModuleDict[_PromptEncoder] = nn.ModuleDict()
        # Public scalars, as the LoRA layer keeps its own (LCD-703): the sites branch on them, and
        # ``lucid.compile`` keys an executable on a module's public scalar attributes.
        self.disable_adapters = False
        self._task_ids: Tensor | None = None
        self._per_prompt = 1  # rows a ``generate`` runs each prompt as
        self._requires_grad_before = {
            name: param.requires_grad
            for name, param in model.named_parameters(remove_duplicate=False)
        }
        self._handles: list[RemovableHandle] = []
        try:
            self._add(adapter_name, peft_config)
            self._hooked_task = peft_config.task_type
            self._hook_sites(_Layout.for_task(self._hooked_task))
            model.peft_config = self.peft_config
            self._mark_only_adapters_as_trainable()
        except BaseException:
            # A layout that refuses the model (no head to cut, no encoder to hook) comes after
            # ``modules_to_save`` wrapped the heads: take it all out, so the model is as given.
            self.unload()
            raise

    # ── what the sites ask ────────────────────────────────────────────────

    def _applying(self) -> _Applied | None:
        """The active adapter, unless adapters are off or none is left."""
        names = self.active_adapters
        if self.disable_adapters or not names:
            return None
        config = self.peft_config[names[0]]
        assert isinstance(config, PromptLearningConfig)  # add_adapter admits no other
        return _Applied(config, self.prompt_encoder[names[0]], self._task_ids, self._per_prompt)

    @override
    @contextmanager
    def _task_scope(self, task_ids: Tensor | None, per_prompt: int = 1) -> Iterator[None]:
        """Within the block, the prompt is the one of the task each batch row belongs to.

        Raises
        ------
        ValueError
            ``task_ids`` is given and the active adapter's prompt is not made per task.
        """
        if task_ids is None:
            yield
            return
        names = self.active_adapters
        if not names or not self.prompt_encoder[names[0]].per_task:
            raise ValueError(
                f"task_ids choose a prompt per task, which {type(self).__name__} does not have"
            )
        self._task_ids, self._per_prompt = task_ids, per_prompt
        try:
            yield
        finally:
            self._task_ids, self._per_prompt = None, 1

    def _model_dtype(self) -> lucid.dtype:
        return next(iter(self.model.parameters())).dtype

    @property
    @override
    def active_adapters(self) -> list[str]:
        """The adapter the model is prompted with, as a list.

        Prompt learning applies one at a time.
        """
        return _as_names(self.active_adapter)

    def _prompt(
        self,
        adapter_name: str,
        batch_size: int,
        task_ids: Tensor | None = None,
        dtype: lucid.dtype | None = None,
    ) -> Tensor | Cache:
        """What the adapter puts in front of ``batch_size`` rows: the prompt rows, or a cache holding its prefix.

        The rows are ``(batch_size, rows, token_dim)`` for a method that goes in front of the input
        embeddings; a method that goes in the attention gives the key/value cache (in ``dtype`` when
        given) a decoder starts from.
        """
        self._require_known([adapter_name])
        config = self.peft_config[adapter_name]
        assert isinstance(config, PromptLearningConfig)  # add_adapter admits no other
        encoder = self.prompt_encoder[adapter_name]
        if encoder.injection == _Injection.KEY_VALUES:
            return _Applied(config, encoder, task_ids).cache(batch_size, dtype)
        return encoder.prompts(batch_size, task_ids)

    def _prompt_to_save(self, adapter_name: str) -> Tensor:
        """The adapter's prompt as its file stores it, on the CPU."""
        self._require_known([adapter_name])
        return self.prompt_encoder[adapter_name].prompt_embeddings().cpu()

    def _layer_order_matters(self, adapter_name: str) -> bool:
        """Whether the two ``_LayerOrder`` readings of the adapter's prefix differ."""
        config = self.peft_config[adapter_name]
        return _shares_decoder_layers(config) and getattr(config, "num_layers", None) != 1

    def _set_layer_order(self, adapter_name: str, layer_order: str) -> None:
        """Set how the adapter's prefix is shared out over an encoder-decoder's decoder layers."""
        self._require_known([adapter_name])
        if layer_order not in ("reference", "per_layer"):
            raise ValueError(f"layer_order must be 'reference' or 'per_layer', got {layer_order!r}")
        if not self._layer_order_matters(adapter_name):
            raise ValueError(
                f"adapter {adapter_name!r} is not a prefix of two or more layers for an "
                "encoder-decoder, which is all a layer order applies to"
            )
        encoder = self.prompt_encoder[adapter_name]
        encoder.layer_order = "per_layer" if layer_order == "per_layer" else "reference"

    def _file_metadata(self, adapter_name: str) -> dict[str, str]:
        """What the adapter's weights file says beside its tensors."""
        if not self._layer_order_matters(adapter_name):
            return {}
        return {_LAYER_ORDER_KEY: self.prompt_encoder[adapter_name].layer_order}

    # ── building an adapter ───────────────────────────────────────────────

    def _complete(self, config: PromptLearningConfig) -> PromptLearningConfig:
        """A copy of ``config`` with every size the model knows filled in."""
        if config.num_virtual_tokens is None:
            raise ValueError("`num_virtual_tokens` must be set to build a prompt")
        stored = copy.deepcopy(config)
        injection = type(self)._encoder_class.injection
        _fill_sizes(self.model, stored, key_values=injection == _Injection.KEY_VALUES)
        if stored.num_transformer_submodules is None:
            two = stored.task_type == TaskType.SEQ_2_SEQ_LM
            stored.num_transformer_submodules = 2 if two else 1
        # ``encoder_hidden_size`` is the width of a projection some methods put in the encoder.
        if hasattr(stored, "encoder_hidden_size") and stored.encoder_hidden_size is None:
            stored.encoder_hidden_size = stored.token_dim
        stored.modules_to_save = list(stored.modules_to_save or []) or None
        return stored

    def _word_embeddings(self) -> nn.Module | None:
        return _input_table(self.model)

    def _saved_modules(self) -> list[ModulesToSaveWrapper]:
        return [
            slot for _, slot in _adapter_slots(self.model) if isinstance(slot, ModulesToSaveWrapper)
        ]

    def _hook_sites(self, layout: type[_Layout]) -> None:
        """Hook the layout's modules: a saved one on its original, and so on each copy of it."""
        saved = self._saved_modules()
        for module, site in layout.sites(self, self.model, type(self)._encoder_class.injection):
            held = _in_original(module, saved)
            self._handles.append(held.register_forward_pre_hook(site, with_kwargs=True))
        self._hook_copies()

    def _hook_copies(self) -> None:
        """Give every copy the hooks its original has, in the original's order."""
        for wrapper in self._saved_modules():
            for path, original in wrapper.original_module.named_modules():
                order = list(original._forward_pre_hooks.items())
                for place, (_, hook) in enumerate(order):
                    if not (isinstance(hook, _Hook) and hook._tuner is self):
                        continue
                    for whole in wrapper.modules_to_save.values():
                        copied = whole.get_submodule(path)
                        if hook in copied._forward_pre_hooks.values():
                            continue
                        handle = copied.register_forward_pre_hook(hook, with_kwargs=True)
                        self._handles.append(handle)
                        for key, _ in order[place + 1 :]:
                            if key in copied._forward_pre_hooks:
                                copied._forward_pre_hooks.move_to_end(key)

    @contextmanager
    def _sites_aside(self) -> Iterator[None]:
        """Within the block no module holds this tuner's hooks; each then goes back to its place.

        For copying a module: a copy of one of the hooks would hold a copy of the tuner,
        whose prompt never trains.
        """
        aside = []
        for module in self.model.modules():
            hooks = module._forward_pre_hooks
            own = {k: h for k, h in hooks.items() if isinstance(h, _Hook) and h._tuner is self}
            if own:
                aside.append((hooks, list(hooks), own))
                for key in own:
                    del hooks[key]
        try:
            yield
        finally:
            for hooks, order, own in aside:
                for key in order:
                    if key in own:
                        hooks[key] = own[key]
                    elif key in hooks:
                        hooks.move_to_end(key)

    def _add(self, adapter_name: str, config: PromptLearningConfig) -> list[_Placement]:
        """Build the adapter's encoder and ``modules_to_save`` copies; the model is as it was if that fails.

        Returns the wrappers it put in the tree, each with the module it stands in for.
        """
        stored = self._complete(config)
        encoder = type(self)._encoder_class.from_config(stored, self._word_embeddings())
        device = next(iter(self.model.parameters())).device
        encoder.to(device)
        if _shares_decoder_layers(stored):
            encoder.layer_order = "reference"
        saved = _plan_modules_to_save(self.model, stored)
        held = {key: self.model.get_submodule(key) for key in saved}
        # Nothing is copied without a module to save, and then the hooks stay as they are.
        with self._sites_aside() if held else nullcontext():
            # Everything new to the tree is built before the first change to it.
            placements = [
                _Placement(key, ModulesToSaveWrapper(module, adapter_name), module)
                for key, module in held.items()
                if not isinstance(module, ModulesToSaveWrapper)
            ]
            self.peft_config[adapter_name] = stored
            self.prompt_encoder[adapter_name] = encoder
            try:
                for module in held.values():
                    if isinstance(module, ModulesToSaveWrapper):
                        module.update(adapter_name)
                for placement in placements:
                    _set_submodule(self.model, placement.key, placement.slot)
            except BaseException:
                self._withdraw(adapter_name, placements)
                raise
        self._hook_copies()
        return placements

    def _withdraw(self, adapter_name: str, placements: list[_Placement]) -> None:
        """Take an added adapter out: its encoder and config, its copies, the wrappers it put in the tree."""
        self.peft_config.pop(adapter_name, None)
        if adapter_name in self.prompt_encoder:
            del self.prompt_encoder[adapter_name]
        for _, slot in _adapter_slots(self.model):
            slot.delete_adapter(adapter_name)
        _unplace(self.model, placements)

    def _mark_only_adapters_as_trainable(self) -> None:
        trainable: set[int] = set()
        for name, encoder in self.prompt_encoder.items():
            on = name in self.active_adapters and not self.peft_config[name].inference_mode
            encoder.requires_grad_(on)
            if on:
                for _, slot in _adapter_slots(self.model):
                    trainable.update(id(p) for p in slot._adapter_parameters(name))
        for param in self.model.parameters():
            param.requires_grad_(id(param) in trainable)

    # ── the host's contract ───────────────────────────────────────────────

    def _require_hooked_layout(self, adapter_name: str, config: PeftConfig) -> None:
        """Raise ``ValueError`` if ``config``'s task reads a prompt in another layout than the hooks'.

        The one rule of which adapters a tuner takes beside each other: the hooks are placed for
        the first adapter's task, on a single stack or on an encoder and a decoder.  Tasks of one
        layout may differ, as the reference allows.
        """
        if "_hooked_task" in self.__dict__:
            hooked = self._hooked_task
        elif self.peft_config:
            hooked = next(iter(self.peft_config.values())).task_type
        else:
            return
        if _is_encoder_decoder_layout(config.task_type) != _is_encoder_decoder_layout(hooked):
            given, held = (
                None if task is None else TaskType(task).value
                for task in (config.task_type, hooked)
            )
            raise ValueError(
                f"adapter {adapter_name!r} is for task_type={given!r}, but this model's prompt "
                f"hooks are placed for task_type={held!r}: one reads an encoder-decoder's "
                "stacks and the other a single stack"
            )

    @override
    def _admit(self, adapter_name: str, peft_config: PeftConfig) -> str:
        adapter_name = super()._admit(adapter_name, peft_config)
        self._require_hooked_layout(adapter_name, peft_config)
        return adapter_name

    @override
    def add_adapter(self, adapter_name: str, config: PeftConfig) -> None:
        """Add a prompt beside the ones held; it starts frozen, and ``set_adapter`` switches to it.

        Raises
        ------
        ValueError
            The name is taken, the config is another method's, or its ``task_type`` is an
            encoder-decoder's where the model's prompt hooks were placed for a single stack, or
            the other way round.
        """
        self._add_adapter(adapter_name, config)

    @override
    def _add_adapter(self, adapter_name: str, config: PeftConfig) -> _TakeBack:
        adapter_name = self._admit(adapter_name, config)
        assert isinstance(config, PromptLearningConfig)  # _admit checked the class
        placements = self._add(adapter_name, config)
        self.set_requires_grad(adapter_name, False)
        return partial(self._withdraw, adapter_name, placements)

    @override
    def set_adapter(self, adapter_name: str | list[str], inference_mode: bool = False) -> None:
        """Apply the named prompt — one at a time — and train it unless ``inference_mode``."""
        names = _as_names(adapter_name)
        if len(names) != 1:
            raise ValueError(f"prompt learning applies one adapter at a time, got {names}")
        self._require_known(names)
        self._require_hooked_layout(names[0], self.peft_config[names[0]])
        for _, slot in _adapter_slots(self.model):
            slot.set_adapter(names[0], inference_mode)
        self.active_adapter = names[0]
        for held, encoder in self.prompt_encoder.items():
            encoder.requires_grad_(held == names[0] and not inference_mode)

    @override
    def set_requires_grad(
        self, adapter_names: str | Sequence[str], requires_grad: bool = True
    ) -> None:
        """Set ``requires_grad`` on the named adapters' encoders and ``modules_to_save`` copies."""
        names = _as_names(adapter_names)
        self._require_known(names)
        for name in names:
            self.prompt_encoder[name].requires_grad_(requires_grad)
        for _, slot in _adapter_slots(self.model):
            slot.set_requires_grad(names, requires_grad)

    @override
    def delete_adapter(self, adapter_name: str) -> None:
        """Remove a prompt and its ``modules_to_save`` copies; another takes over if it was in use."""
        if adapter_name not in self.peft_config:
            raise ValueError(f"Adapter {adapter_name} does not exist")
        del self.peft_config[adapter_name]
        del self.prompt_encoder[adapter_name]
        for _, slot in _adapter_slots(self.model):
            slot.delete_adapter(adapter_name)
        if adapter_name not in self.active_adapters:
            return
        if not self.peft_config:
            self.active_adapter = []
            return
        successor = sorted(self.peft_config)[0]
        warnings.warn(
            f"Adapter {adapter_name} was active which is now deleted. "
            f"Setting active adapter to {successor}.",
            stacklevel=3,
        )
        self.set_adapter(successor)

    @override
    def unload(self) -> nn.Module:
        """Take the hooks and the ``modules_to_save`` copies out and give every parameter its old ``requires_grad``."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        model = self.model
        for key, slot in _outermost_slots(model):
            _set_submodule(model, key, slot._unwrap(False))
        for name, param in model.named_parameters(remove_duplicate=False):
            before = self._requires_grad_before.get(name)
            if before is not None:
                param.requires_grad_(before)
        model.__dict__.pop("peft_config", None)
        return model

    @override
    def merge_and_unload(
        self,
        progressbar: bool = False,
        safe_merge: bool = False,
        adapter_names: list[str] | None = None,
    ) -> nn.Module:
        """Refused: a prompt has no weight to fold into the model."""
        del progressbar, safe_merge, adapter_names
        raise NotImplementedError(
            "a prompt-learning adapter changes the input, not a weight, so there is nothing "
            "to merge; unload() removes it"
        )

    @override
    def enable_adapter_layers(self) -> None:
        """Prompt the model again, and run the trained ``modules_to_save`` copies."""
        self.disable_adapters = False
        for _, slot in _adapter_slots(self.model):
            slot.enable_adapters(True)

    @override
    def disable_adapter_layers(self) -> None:
        """Stop prompting.

        The model runs as the base does, and its ``modules_to_save`` modules run their originals.
        """
        self.disable_adapters = True
        for _, slot in _adapter_slots(self.model):
            slot.enable_adapters(False)

    @override
    def _mixed_batch(
        self, adapter_names: Sequence[str], num_beams: int = 1
    ) -> AbstractContextManager[None]:
        del adapter_names, num_beams
        raise NotImplementedError(
            f"{type(self).__name__} cannot send the rows of a batch through different prompts"
        )

    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        """Call the model.

        The prompt is put in by hooks on the model's own call, so nothing is applied here.
        """
        return self.model(*args, **kwargs)

    @classmethod
    @override
    def _extra_trainable_names(cls, model: nn.Module, config: PeftConfig) -> list[str]:
        return []

    @classmethod
    @override
    def _adapt_in_place(
        cls,
        model: nn.Module,
        config: PeftConfig,
        adapter_name: str,
        low_cpu_mem_usage: bool = False,
        state_dict: dict[str, Tensor] | None = None,
    ) -> None:
        raise TypeError(
            f"{cls.__name__} keeps its prompt beside the model, which a bare model has no place "
            "for; adapt with get_peft_model"
        )

    @classmethod
    @override
    def _check_loadable(cls, config: PeftConfig, is_trainable: bool) -> None:
        if is_trainable:
            raise ValueError(
                "Cannot set a prompt learning adapter to trainable when loading pretrained adapter."
            )

    # ── the adapter file ──────────────────────────────────────────────────

    @classmethod
    def _holder(cls, context: _FileContext) -> _PromptLearningTuner:
        """The tuner in ``context.model``, whether that is a ``PeftModel`` or the tuner itself."""
        model = context.model
        holder = model if isinstance(model, _PromptLearningTuner) else model.base_model
        assert isinstance(holder, _PromptLearningTuner)
        return holder

    @classmethod
    @override
    def _shared_keys(cls, context: _FileContext) -> dict[str, str]:
        held = f"{context.host}prompt_encoder.{context.adapter}."
        return {held + own: disk for own, disk in cls._encoder_class.stored.items()}

    @classmethod
    @override
    def _to_file(cls, context: _FileContext, state: dict[str, Tensor]) -> dict[str, Tensor]:
        """The prompt as the encoder makes it, and the model's own keys without the tuner's ``model.`` level."""
        encoder = cls._holder(context).prompt_encoder[context.adapter]
        own = set(cls._encoder_class.stored.values())
        out: dict[str, Tensor] = {}
        for key, value in state.items():
            if key == _PROMPT_KEY:
                out[key] = value if encoder.stores_prompt else encoder.prompt_embeddings()
            elif key in own:
                out[key] = value
            else:
                out[context.host + key.removeprefix(context.prefix)] = value
        return out

    @classmethod
    @override
    def _from_file(cls, context: _FileContext, state: Mapping[str, Tensor]) -> Mapping[str, Tensor]:
        encoder = cls._holder(context).prompt_encoder[context.adapter]
        if _PROMPT_KEY in state and not encoder.stores_prompt:
            raise ValueError(
                "this adapter is built to train, so its embedding is not the prompt a file holds; "
                "load the file as an inference adapter (PeftModel.from_pretrained)"
            )
        own = set(cls._encoder_class.stored.values())
        return {
            (key if key in own else context.prefix + key.removeprefix(context.host)): value
            for key, value in state.items()
        }
