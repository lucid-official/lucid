# Migrating from Lucid 3.16.4 to 3.17.0

Most of 3.17.0 is fixes. Many of them change what your code gets back: an input that used to be accepted now raises, or a number comes out different. This guide lists those changes.

How to read an entry: what 3.16.4 did, what 3.17.0 does, and what to change. "Same code" means no change is needed unless you depended on the old result.

## The ten changes most likely to break ordinary code

**How they were chosen.** Three tests, in this order. (1) The call is something ordinary training, evaluation or inference code writes. (2) 3.16.4 accepted it, so the code exists in the wild. (3) 3.17.0 raises, or silently returns something else. Niche ops, rare dtypes, detection-only and research-model changes come later. The ranking is a judgement, not a measurement: there is no usage data behind it. Each of the ten was run on the 3.17.0 development build and on the published 3.16.4 wheel.

### 1. `mean`, `std`, `var` and softmax refuse integer and bool tensors

3.16.4 computed them in floating point: `(preds == labels).mean()` returned the accuracy. 3.17.0 raises (`DtypeMismatch`, or `NotImplementedError` for softmax). `sum` still works. The same applies to many activations (not `relu`, `sigmoid` or `tanh`), normalisation layers, `quantile`, adaptive pools and `interpolate`.

```python
acc = (preds == labels).mean()          # 3.16.4
acc = (preds == labels).float().mean()  # 3.17.0
```

### 2. `softmax`, `log_softmax`, `cumsum` and friends need `dim`

3.16.4 defaulted `dim` for `lucid.softmax(x)`, `x.softmax()`, `lucid.cumsum(x)` and `x.cumsum()`. 3.17.0 raises `TypeError`. This covers `cumsum`, `cumprod`, `cummax`, `cummin`, `softmax`, `log_softmax`, `logsumexp` and the in-place `cumsum_` / `cumprod_`. `nn.functional.softmax(x)` and `log_softmax(x)` still work, with a warning.

```python
p = x.softmax()         # 3.16.4
p = x.softmax(dim=-1)   # 3.17.0; for logsumexp use dim=tuple(range(x.ndim))
```

### 3. `x.transpose()` with no dimensions raises

3.16.4 reversed the axes. 3.17.0 raises `TypeError`. Use `x.T` to reverse every axis, or name two: `x.transpose(0, 1)`.

### 4. `dot` and `vdot` accept vectors only

This is `lucid.linalg.dot`, `x.dot` and `lucid.vdot`. 3.16.4 treated two matrices as a matrix product. 3.17.0 raises `ShapeMismatch` ("1D tensors expected"). Write `a @ b` or `lucid.mm(a, b)`.

### 5. You can no longer assign a list or tuple by index

3.16.4 accepted `x[0:2] = [1, 2]`. 3.17.0 raises `TypeError` (ranges and arrays too).

```python
x[0:2] = [1, 2]                 # 3.16.4
x[0:2] = lucid.tensor([1, 2])   # 3.17.0
```

### 6. `generate` pads finished rows with the end token, not 0

Silent change. With no `pad_token_id`, 3.16.4 filled a finished row with token 0. 3.17.0 uses the first end token (50256 for GPT-2) and warns for a batch without `attention_mask`. If you strip padding by looking for 0, look for the end token instead, or pass `pad_token_id=0`.

### 7. ViT, I-JEPA and CLIP require exactly `image_size` pixels

3.16.4 accepted a slightly larger image (47x47 for a 32-pixel model with 16-pixel patches) and silently dropped the border. 3.17.0 raises `ValueError`. Resize or crop to `image_size` first.

### 8. `quantile` no longer takes a list for `q`

3.16.4 accepted `lucid.quantile(x, [0.25, 0.75])` and `x.quantile((0.5,))`. 3.17.0 raises `TypeError`.

```python
q = lucid.tensor([0.25, 0.75], dtype=x.dtype, device=x.device)
lucid.quantile(x, q)
```

### 9. A GPT-2 config with a small vocabulary raises

3.16.4 accepted `create_model("gpt2_small_lm", vocab_size=32)` although the default start and end ids (50256) pointed past the table. 3.17.0 raises `ValueError`.

```python
create_model("gpt2_small_lm", vocab_size=32, bos_token_id=None, eos_token_id=None)
```

### 10. `generate` raises when the prompt already fills `max_length`

3.16.4 returned the prompt unchanged (the default `max_length` is 20). 3.17.0 raises `ValueError`. Pass `max_new_tokens=n`, or a larger `max_length`.

## Tensor and top-level functions

### Dtypes that are now refused

- **Integer and bool inputs** (LCD-1026). See item 1. Also: many activations, layer/group/batch/instance/RMS norm, adaptive pools, `max_pool1d` (see nn and losses), `interpolate`, `grid_sample`, `poisson`, `multinomial`, `histogram`, `linalg.matrix_exp` and `vecdot`. `one_hot` takes int64 only, `masked_select` a bool mask only, `scaled_dot_product_attention` no integer mask. Integer operands of losses raise `NotImplementedError` or `DtypeMismatch` instead of `TypeError`, so widen `except TypeError`. Cast with `x.float()`.
- **More bool refusals** (LCD-1013, LCD-1025). Before: `mean`, `std`, `quantile`, `cov`, `corrcoef`, `gradient`, `frexp`, `linear`, convolutions and dropout accepted a bool or raised different errors. Now: `NotImplementedError` or `RuntimeError`. Cast to float.
- **Complex inputs** (LCD-1182, LCD-1184, LCD-1150). `atan2` returned meaningless values and now raises `NotImplementedError`. Losses and real-only special functions raise `NotImplementedError` instead of `TypeError`.
- **Half precision** (LCD-1200, LCD-1104, LCD-1066). `polar` of float16 or bfloat16, `complex` of bfloat16, and `quantile`, `histogram`, `histogramdd` on half types now raise (outside autocast where autocast applies). `quantile` also refuses complex. Call `x.float()` first. `histogramdd` now returns the input's dtype and device, not float64.
- **Mixed dtypes** (LCD-1075, LCD-1079). `polar`, `cdist`, `grid_sample`, `cross`, `heaviside`, `complex`, `vecdot`, `linalg.solve` and `householder_product` require both operands to share a dtype (`DtypeMismatch`). `lerp` of two ends with different dtypes raises too. Convert one side.
- **Index dtypes** (LCD-1075). `take` and `take_along_dim` need int64, `gather` int32 or int64. `ldexp` refuses a bool exponent.

### Arguments that are now required or checked

- `dim` is required for the cumulative and softmax family (item 2, LCD-1193).
- `transpose` needs two dimensions (item 3). `scatter_reduce` needs `reduce=` (write `reduce="sum"` for the old default; `"mean"` on bool raises). `tril_indices` / `triu_indices` need `col` (`tril_indices(n, n)`). `histogramdd` needs `bins` (`bins=10` was the default) (LCD-1200).
- **Integer arguments** (LCD-1064, LCD-1122, LCD-1128). Before: `zeros(True)` built shape `(1,)`, `x.unsqueeze(True)` worked, floats were truncated, and small integer tensors wrapped (`cov(correction=int8(1))` over 200 samples gave 666650 instead of 3350). Now: bool, float and string raise `TypeError`; integer tensors are read as their value; integers beyond 64 bits raise. Pass a Python `int`.
- **Tensors where a number is expected** (LCD-1174, LCD-1176). Before: a tensor requiring grad passed as a slope, probability, `eps`, margin, norm order, `isclose` or `pinv` tolerance, window size, `pad` value, fill value of `full`, or `arange` bound was read as a number and its gradient was lost. Now: `TypeError`. Pass `t.item()` or multiply explicitly. `quantile` now differentiates a `q` that requires grad.
- **`masked_fill` / `index_fill`** (LCD-1174, LCD-1176). A value tensor with dimensions, a value outside the dtype's range, a GPU value for a CPU tensor (`masked_fill` only), and (out of place, on integer or bool tensors) a value requiring grad now raise. `masked_fill` now passes a gradient to its value.
- **Scale factors** `alpha`, `beta`, `value` (LCD-1078, LCD-1088, LCD-1076). A 0-d tensor is read as a number and no longer promotes the result; a floating one on integer tensors raises `RuntimeError`, as the Python float did. A tensor with dimensions or requiring grad raises `TypeError`: write `x + alpha * y`. A number the dtype cannot hold raises `RuntimeError` instead of wrapping or becoming inf. A complex factor on a real tensor raises instead of losing its imaginary part.
- **Tolerances** (LCD-1170). Negative or NaN `rtol` / `atol` in `isclose` / `allclose` raise `RuntimeError`.
- **Autograd in place** (LCD-1130). See "Autograd".

### Error types that changed

- **Out-of-range numbers into integer tensors** (LCD-1065). Before: saturated, wrapped, or raised `OverflowError` / `ValueError`. Now: a plain `RuntimeError` from `fill_`, `full`, `tensor`, assignment, `where`, `masked_fill`, `clamp`, `pad`, `scatter_` and others. Change `except OverflowError` to `except RuntimeError`. Finite numbers past float range raise from `fill_`, `full` and assignment too.
- **Huge Python ints** (LCD-1184, LCD-1086). Outside int64, assignment and integer `tensor` raise `ValueError`, and `full` raises `RuntimeError` (`OverflowError` outside `[-2**63, 2**64)`); 3.16.4 raised `OverflowError`. Outside `[-2**63, 2**64)` as a scalar operand: `OverflowError` (was read as a float).
- **Complex Python scalars** (LCD-1080). `0j` is stored as zero. A non-zero imaginary part into a real tensor raises `RuntimeError` (was `TypeError`). `index_fill` on a real tensor refuses any complex value, `0j` included.
- **Others** (LCD-1065, LCD-1200). `view_as_real` / `imag` of a real tensor raise dtype errors instead of `NotImplementedError`; `bincount` of bool, float or complex raises `NotImplementedError` instead of `TypeError`; `arange` with an imaginary part raises `RuntimeError`; a complex or bool `dx` in `trapezoid` and a complex `frexp` raise `RuntimeError`.
- **`arange`** (LCD-1175). A step pointing away from `end` raised nothing and returned empty; now it raises.

### Operations that now behave differently

- **`kron`, `hstack`, `vstack`, `block_diag`** (LCD-1060): 0-d operands are ranked as in the reference, so some result dtypes change (`kron` of int16 scalar and int8 vector no longer wraps).
- **`max(a, b)` / `min(a, b)`** (LCD-1073). Before: a tensor second argument failed, except a 0-d integer tensor, which was read as an axis. Now: it means elementwise maximum. Use `dim=` for an axis.
- **`lerp`** (LCD-1101): uses two formulas chosen by the weight, so `lerp(a, b, 1) == b` exactly. Last bits can differ.
- **`addcmul`, `addcdiv`, `addr`** (LCD-1102) multiply the scalar into the first factor first. **`addmm`, `addbmm`, `baddbmm`, `addcmul`, `addcdiv`, `lerp` on half types** (LCD-1087) compute in float32 and round once: `addmm(ones(1, 1), ones(1, 2), ones(2, 1), alpha=300.7)` in bfloat16 is 604, not 600.
- **`linspace`, `logspace`** (LCD-1172) round like the reference and raise for ends the dtype cannot hold (`linspace(0, 200, 3, dtype=int8)` gave `[0, 100, -56]`). Integer `arange` returns the reference's elements: a fractional step is truncated, so `arange(0, 5, 0.5, dtype=int32)` is all zeros where 3.16.4 gave `[0, 0, 1, 1, …]` (LCD-1175).
- **Histograms** (LCD-1133): samples on bin edges, zero-width ranges, NaN and empty input follow the reference. Counts can move between bins.
- **`quantile`** (item 8, LCD-1135, LCD-1066): `q` must be a number or a 0-d / 1-D tensor of the input's dtype and device, inside [0, 1].
- **`finfo`** (LCD-1156) returns exact IEEE values; they differ from the old rounded ones after a few digits.
- **`equalize`** (LCD-897) no longer carries a gradient.
- **`get_default_device()`** (LCD-857) returns a `lucid.device`, not a `str`. Comparing it with `"metal"` still works; use `.type` where you need a string.
- **Complex arithmetic** (LCD-1090, LCD-1091, LCD-1137, LCD-1136, LCD-1149, LCD-1082). Results at zeros, infinities, NaN and branch cuts follow the reference: complex powers with exponents 0, 1, 2, 3, -1, -2, 0.5, -0.5; multiply and divide on the CPU; `number / tensor`; Metal divide, `sqrt`, `rsqrt` and zero-base `pow`; `asinh`, `acosh`, `atanh` return the principal value (3.16.4 ran them on Metal only, where `acosh` had the wrong branch over the left half plane and `asinh(-1e4)` was `-inf`). Same code.
- **Complex `asin`, `acos`, `atan`** (LCD-1152) now run on the CPU too (3.16.4 raised `NotImplementedError`) and are accurate over the whole plane; on Metal, `asin(-1e4)` was `inf j`. Where the reference is inaccurate, Lucid's finite results now differ from it: `asin(100j)` is `5.298342j`, not `5.298867j`. `log2`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh` and `pow` on Metal answer infinities, NaN and signed zeros as the CPU does.
- **`conj()` of a real tensor** (LCD-1280) returns the tensor itself, so writing to the result always writes the original. Use `x.conj().clone()` for a separate tensor.

## nn and losses

- **`binary_cross_entropy_with_logits`** (LCD-1074) returns the target's dtype. **`binary_cross_entropy` / `nn.BCELoss`** refuse a float target of another dtype (outside autocast). Use `target.to(input.dtype)`.
- **Loss operands** (LCD-1024, LCD-667, LCD-1085, LCD-1213, LCD-1214). A bool target raises `DtypeMismatch` rather than `TypeError`. A class weight of another dtype and float `ctc_loss` lengths computed in 3.16.4 and now raise `DtypeMismatch`. `multilabel_soft_margin_loss` refuses a 0-d input; `cross_entropy` raises `IndexError` for one. `soft_margin_loss` raises `RuntimeError` for a complex target. Complex pairs are now accepted by several losses.
- **Margin losses with NaN** (LCD-1213): `multi_margin_loss` and `multilabel_margin_loss` ignore a NaN score where they returned NaN. Check with `lucid.isnan`.
- **Complex inputs** (LCD-1150): `relu`, `leaky_relu`, `elu`, `gelu`, `softplus`, `softmax`, most other activations, and `round`, `floor`, `ceil`, `trunc`, `sign`, `frac` raise `NotImplementedError` on both devices; 3.16.4 answered several of them on Metal. `sigmoid`, `silu` and `tanh` accept complex input.
- **`prelu`** (LCD-1214) refuses weight shapes the reference refuses (two or more dimensions, or a count that is not the channel count).
- **`grid_sample` / `affine_grid`** (LCD-1066) refuse complex inputs instead of using the real part.
- **`max_pool1d`** (LCD-1066, LCD-1164): an integer input without `return_indices=True` raises `NotImplementedError`, where 3.16.4 returned the values. Cast with `x.float()`.
- **`LogSigmoid`** (LCD-1176) refuses bool and integer inputs.
- **`hardtanh`, `softshrink`** (LCD-1192): NaN or infinite bounds on integer tensors and `lambd` raise `ValueError`.

## optim

No behaviour changes are recorded for `lucid.optim`. Parameter gradient hooks now survive `Module.to` and `param.data = ...`, so a hook you registered before a device move starts firing.

## linalg and special

- **Right-hand side must be 2-D** (LCD-1083) in `solve_triangular`, `lu_solve`, `ldl_solve`. `linalg.solve` still takes a vector.

```python
x = lucid.linalg.lu_solve(LU, piv, b.unsqueeze(-1)).squeeze(-1)
```

- **Dtypes must match** (LCD-940, LCD-1060, LCD-1096, LCD-1097) in `solve`, `solve_ex`, `tensorsolve`, `householder_product`, `cross`, `ldl_solve`, `lu_solve` and `lstsq`.
- **Bool and integer operands** (LCD-1116, LCD-1071, LCD-1105) are refused with the reference's error class (`RuntimeError` / `DtypeMismatch` in places that raised `NotImplementedError`). `inv` of an empty bool or integer matrix and `cross` of bools no longer return a result. `isin` refuses complex.
- **Shapes** (LCD-940, LCD-1214, LCD-1117, LCD-1180): `householder_product` refuses more columns than rows, or more reflectors than columns, with `ShapeMismatch` (a `RuntimeError` and a `ValueError`); 3.16.4 returned a result. `inv` refuses an empty non-square matrix, `multi_dot` more than 2-D operands. `matrix_rank` / `cond` errors are now both `RuntimeError` and `ValueError`.
- **Order-0 norm** (LCD-1215): `backward()` runs and leaves `x.grad` as `None` instead of raising.
- **`special.multigammaln`** (LCD-1020) refuses a bool.

## Distributions

- `kl_divergence` of a Dirichlet of size 1 against size K reads it as K equal components, where 3.16.4 returned a negative KL (LCD-1051).

## Autograd

No entry is filed under autograd alone. These affect it:

- `copy_` and in-place comparisons on a tensor that requires grad keep it in the graph; 3.16.4 made it a leaf without grad, so a later `backward` raised. `fill_` with a value tensor of one or more dimensions raises (LCD-1130).
- Ops now raise for a tensor requiring grad where they used to drop its gradient (LCD-1174, above).
- Writing in place to a view made under `no_grad()` of a computed tensor raises while autograd records (LCD-1269). The gradient of the overwritten part used to become 0 without an error. A custom `Function` that returns a view of its input, such as `a.view(-1)`, gives such a view while its input is alive; there the old gradient was right, and the write raises all the same. Clone the view first:

  ```python
  h = w * 2
  with lucid.no_grad():
      v = h[0:2].clone()   # was: v = h[0:2]
  v.mul_(3)
  ```

  The clone leaves `h` as it was. To keep writing into `h`, put the in-place call under `no_grad()` as well.
- A view of `x.detach()` or `x.data` no longer joins the graph of `x` (LCD-1269). A write through it leaves the gradients of `x` as they were, and its `requires_grad` stays `False`.
- Many gradients that were NaN, zero or infinite are now finite and correct. Training curves can differ.

## lucid.compile

- **`nn.LSTM` is no longer compiled** (LCD-1195). The whole forward pass that uses one runs eagerly, and the fallback report says so. The old compiled LSTM lost small states. Expect the LSTM to take 1.0 to 2.0x as long, and the rest of that forward to lose its speed-up. Same code.
- Compiled programs now fall back to eager instead of freezing state your forward changes. You may see new fallback warnings.
- **Files from `save_compiled` made with `dynamic=True`** no longer load (LCD-1285): a result that does not follow the batch could get the wrong size. Compile and save them again. Files made without `dynamic=True` load as before.
- **Complex tensors** (LCD-1152): a compiled function that uses complex `sin`, `cos`, `sinh`, `cosh`, or a `matmul` or `outer` with a single row or column, runs eagerly, because the compiled results differed at infinities and NaN.

## Core ML

- `export` refuses integer `matmul`, `tensordot` and `prod`, which Core ML would round, and `predict` raises for int64 inputs outside int32. Cast to float before export.

## PEFT

- A partial merge that LN tuning cannot apply raises instead of changing the output (LCD-971). Make the adapter you want the only active one, `model.base_model.set_adapter("default")`, then merge.
- `prepare_inputs_for_generation` raises `NotImplementedError`, not `AttributeError`, when the base lacks it (LCD-968).
- `target_modules="all-linear"` now treats BERT's and RoFormer's masked-LM decoder as the output head and leaves an untied one unadapted (LCD-1111). Name it explicitly if you want it adapted.

`lucid.peft` now follows release 0.22.0 of the reference adapter library (LCD-1266):

- **Unfit adapter keys warn.** `from_pretrained` and `load_adapter` used to raise `ValueError` for unexpected keys; missing keys already only warned. Both now warn. Pass `strict_adapter_check="error"` to raise a `RuntimeError` for either. `set_peft_model_state_dict` returns both lists without raising or warning; a shape mismatch still raises. `load_adapter` lists only the adapter's own keys in `missing_keys`, not the base model's.
- **`peft_model.set_adapter(["a", "b"])` raises `TypeError`.** Use `peft_model.base_model.set_adapter(["a", "b"])`.
- **`prepare_model_for_kbit_training`**: the third argument is now `activation_checkpointing_kwargs`. `gradient_checkpointing_kwargs=` still works and warns.
- **`LoraConfig` and `AdaLoraConfig` have a new field**, `astra_config`, between `corda_config` and `lora_ga_config`. Positional arguments from `lora_ga_config` on shift by one. Calls with keywords are not affected.
- **`pre_classifier` is trained and saved** with the classifier when you wrap a model that has one with a classification `task_type`. Adapters saved without it load as they did.
- **`pissa`, `olora` and `lora_ga` refuse a tied weight.** They used to change the other module that shares it. Untie the weights first. They also refuse to start beside another adapter, because they rewrite the base weights that adapter relies on (LCD-1279). Create the model with that adapter first, then add the others. Loading a trained adapter is not affected.
- **`inference_mode=True`** also puts the adapter's modules in eval mode, so its dropout stops (LCD-1279). `model.train()` turns it on again.
- **`merge_and_unload(adapter_names=["b"])`** keeps the trained head of `b`, not of the active adapter. Naming two adapters that both train the head raises `ValueError` (LCD-1279).
- **`add_weighted_adapter`** combines `lora_bias` adapters. DoRA and `target_parameters` adapters raise `ValueError`, not `NotImplementedError` (LCD-1279).
- **`rank_pattern` and `alpha_pattern` keys that match no layer** warn (LCD-1279).
- **Loading another method's config** through `LoraConfig.from_pretrained` or `from_dict` returns that method's config class. It used to raise `NotImplementedError`.
- **Attention adapters from the reference older than 0.22.0**: `lora_B` of an `nn.MultiheadAttention` `out_proj` is doubled by `from_pretrained` and `load_adapter`, with a warning, because its scale was wrong there. A file whose writer cannot be told raises, and the message says how to mark it. Adapters saved by Lucid load as they did.

## Model zoo

### Configs and inputs that are now refused

Most of these built or ran before and then failed later, or silently did something else.

- **Vision, detection, segmentation** (LCD-1109, LCD-1113, LCD-1118, LCD-1129, LCD-1132): non-divisible image sizes or head counts, wrong stage counts, zero or negative widths and class counts, negative depths, out-of-range rates, thresholds or `nan` / `inf` values, unknown layout names. Fix the value named in the error.
- **Token ids** (LCD-1132, LCD-1146, LCD-1151): special-token ids must lie inside the vocabulary (item 9).
- **String options** (LCD-1165): a misspelt `act_fn`, `beta_schedule`, `solver` option, `hidden_act`, NCSN `backbone` and the like raises instead of picking a default.
- **Group and head counts** (LCD-1147, LCD-1157, LCD-1162): must divide the layer widths.
- **Image size** (LCD-1107): item 7. Swin now pads an off-grid image instead of cropping it (LCD-1115).
- **Detection targets** (LCD-1201): every detector raises for bad class ids, mismatched counts, inverted or empty boxes, non-integer labels or a missing key. MaskFormer refuses class ids of `num_classes` or above.
- **`reset_classifier(n)`** needs `n >= 1` (LCD-1106).
- **`config.json`** with none of the config's fields raises (LCD-1243). `from_pretrained` prefers an existing folder over a registered name (LCD-1245).
- **VQ-VAE** sides must be a multiple of `2 ** num_downsample_layers` (LCD-1206).
- **Integer config fields** refuse a float or a `bool` with a `TypeError` that names the field, integral floats such as `8.0` included (LCD-1277). Write `int(width * 1.5)`, not `width * 1.5`.

### Text generation

- Item 6 (end-token padding, LCD-1250) and item 10 (`max_length`, LCD-1252). End, pad and start ids must be integers inside the vocabulary.
- Sampling arguments are validated: `temperature > 0`, `top_p` in [0, 1], `top_k` positive (0 turns it off), known `cache_implementation`; negative `max_new_tokens` raises (LCD-1108, LCD-1110).
- Top-k / top-p can no longer return a filtered token, so seeded samples can differ (LCD-1223).
- `extended_attention_mask` uses `-inf`, not `-1e4`; a float mask keeps values above 0.5 (LCD-1251).
- Resizing the vocabulary raises `NotImplementedError` when the head cannot follow (DoRA, merged or quantized heads) (LCD-1255).
- GPT / GPT-2 sequence classifiers need `attention_mask` or `config.pad_token_id` for a batch of more than one (LCD-1204).
- `TransformerModel.get_output_embeddings()` returns `None`; use `model.tgt_tok_emb` (LCD-1111).

### Single-output classifiers

A text classifier with `num_labels=1` or an image classifier with `num_classes=1` is now a regression head trained by mean squared error (LCD-1216). BERT text classifiers already were; in GPT, GPT-2, Transformer and image classifiers the loss was always zero. For binary classification use two outputs.

### Loading checkpoints

With the default `strict=True`, loading a task checkpoint into a backbone (or the reverse) accepts an absent head and warns; `AutoModel.from_pretrained` returns the backbone; a checkpoint where no weight name matches raises (LCD-1247).

A folder or `config.json` of another family raises a `TypeError` that names both `model_type`s, in `from_pretrained` (with `strict=False` too) and in `<Family>Config.load` (LCD-1277). Files saved as `mobilenet_v1` or `yolo_v1`, the names before 3.9.0, still load.

### Detection

- YOLOv1 / v2 `postprocess(..., image_sizes=[(h, w), ...])` is required; `image_size` is gone (LCD-1219).

```python
model.postprocess(out, image_sizes=[(height, width)] * batch)
```

- **Loss values change, so retune learning rates and loss weights**: YOLOv2, v3, v4 (LCD-1240, LCD-1235, LCD-1224: larger or rescaled by batch size; `lambda_coord` / `lambda_noobj` default to 1.0), EfficientDet (LCD-1224, LCD-1239: per-batch normalisation, box term a quarter as large, `iou_bg_thresh` 0.5), MaskFormer and Mask2Former (LCD-1224).
- **R-CNN family**: 2000 training proposals by default (`rpn_pre_nms_top_n_train`, `rpn_post_nms_top_n_train`; lower them too if you had lowered the old fields) (LCD-1238); boxes are clipped before NMS and empty boxes dropped (LCD-1222); Mask R-CNN mask pasting and multi-image features changed (LCD-1222, LCD-1220).
- **EfficientDet** batch norm uses `eps=1e-3`, `momentum=0.01`; set `eps=1e-5` on each `BatchNorm2d` to reproduce weights you trained before (LCD-1219). `efficientdet_d7` now has 51.5M parameters, not 74.3M, so old D7 checkpoints do not load (LCD-884).
- MaskFormer semantic `targets` is a list of `{"labels", "masks"}` per image (LCD-1206).
- Mask R-CNN mask targets average the mask under each bin, as the reference does, so a mask loss can differ from 3.16.4 (LCD-1277).
- Half-precision detection returns float32 boxes, proposals, areas and anchors (LCD-1264, LCD-1258).

### Generative and world models

- **MeanFlow moved**: import from `lucid.models.generative.meanflow`, not `...generative.mean_flow`. The registry `family` is `"meanflow"`. Factory names (`mean_flow_base_2` and the others), `model_type` and weight names are unchanged, so saved configurations and weights load.
- **DreamerV3** (LCD-950, LCD-993, LCD-951): new actor head and initialisation (`dense_init="default"` restores the old start); batches must use the new reward/continue alignment.
- **All Dreamer versions**: `backward` adds to gradients, so call `zero_grad` each step (LCD-1226). DreamerV2/V3 state dicts gain two counters; load new checkpoints into 3.16.4 with `strict=False` (LCD-1218).
- **Rollouts** (LCD-951): an episode of `n` steps has `n + 1` entries. For `reward_end_loss` pass `actions[:, 1:]` and `rewards[:, 1:]`.
- **Flow and diffusion**: fixed-step solvers need `steps=` or `solver_steps` (LCD-1173, saved Neural ODE configs included); the configured solver is actually used (LCD-1168); ODEs run through `lucid.diffeq` and Score SDE takes exactly `steps` (LCD-1262); DiT timesteps, Score SDE samplers and DDIM / PNDM step limits changed (LCD-1223); Flow Matching's variance and time range changed (LCD-1233).
- **VQ-VAE losses** (LCD-1277): `codebook_loss` and `commitment_loss` are summed over the code dimensions and averaged over the latents, as in the paper, so both are `embedding_dim` (256 by default) times larger, and so are their gradients. `recon_loss` and `nn.VectorQuantizer` are unchanged. For the old commitment weight set `commitment_cost=0.25 / embedding_dim`; for the old total use `out.recon_loss + (out.codebook_loss + beta * out.commitment_loss) / embedding_dim`.
- **`act_fn`** is now applied (LCD-1166): if you trained DDPM, NCSN, Score SDE or Flow Matching with another name set, the weights were trained with SiLU; load them with `act_fn="silu"`.
- **Class dropout** happens only in training mode in DiT, MeanFlow and TVM; pass `labels=None` for an unconditional eval loss (LCD-1217). MeanFlow no longer guides unlabelled samples, and four `mean_flow` presets use the paper's guidance (LCD-1231).
- **DIAMOND** imagination uses the action just sampled (LCD-1230).
- **V-JEPA 2-AC** freezes its encoder (LCD-1232).

## C++ extensions

The engine ABI goes from 46 in 3.16.4 to 66. Rebuild every extension compiled against Lucid's C++ headers; a stale build fails to import.

The engine module no longer exposes `engine.transpose`, `compile_fused_training_step`, `OptimizerSpec`, `OptimizerKind` or `use_manual_vjp*` (LCD-1189). The public Python API is unchanged.

## Numbers can differ without any error

Seeded results and saved reference outputs may not match 3.16.4 bit for bit: interpolation and window functions, pooling-independent reductions on very long rows, GroupNorm / BatchNorm gradients, `F.normalize`, `erfc`, the gamma and Beta families, and everything listed above. Compare with a tolerance.
