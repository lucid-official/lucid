# Changelog

All notable changes to **Lucid** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Scope.** Lucid is an Apple Silicon-only ML framework with PyTorch-compatible
> Python surface, MLX/Accelerate-native backend, and a custom C++ engine.
> Categories below follow Keep-a-Changelog plus two project-specific buckets:
> **Performance** (measured speed/memory wins) and **Tooling** (dev-only changes
> that don't affect runtime — CI, lints, scaffolding).

---

## [Unreleased]

### Fixed

- boxes from a half-precision detector are no longer rounded to the model dtype, which moved them by up to about 10 px in bfloat16 for YOLOv3 and YOLOv4 (LCD-1264).

- Faster and Mask R-CNN no longer round proposals to bfloat16 before NMS and RoIAlign (LCD-1261).

- CvT's last LayerNorm now transfers between the classifier and the backbone checkpoint (LCD-1260).

- a compiled function no longer reuses a program traced under `autocast("cpu")` for a call under `autocast("metal")` of the same dtype, or the reverse (LCD-1259).

- a compiled function retraces after the default dtype or default device changes, so a factory in the forward that names neither follows the new default (LCD-1259).

- DoRA returned NaN for a weight row or channel that is all zero (e.g. BERT's tied decoder). Such a unit is now a plain LoRA unit, and `merge(safe_merge=True)` accepts the layer (LCD-1263).

- OFT with `coft=True, eps=0` and CPT with a projection epsilon of 0 returned NaN (LCD-1263).

- `PeftModel.num_parameters` left out the prompt encoder of prompt-learning adapters (LCD-1263).

- the model zoo's attention hid padded and future tokens with a finite penalty (-1e4, or -100 in Swin and Mask2Former), so large scores let them change the output. A hidden position now has a weight of exactly zero, in GPT, GPT-2, BERT, RoFormer, T5, Transformer, Swin, MaxViT and Mask2Former (LCD-1251).

- `generate(cache_implementation="static")` no longer raises, and `"compiled"` no longer returns other tokens, under prompt tuning, P-tuning, prefix tuning and multitask prompt tuning, for causal and T5 models. The caches and the position limit count the rows the adapter adds; `max_cache_len` still counts the sequence only (LCD-1253).

- prompt tuning and P-tuning read the model's current token table after `set_input_embeddings` or `resize_token_embeddings`, and so does the gradient-checkpointing hook (LCD-1256).

- `resize_token_embeddings` and `set_input_embeddings` resize an output head that has LoRA adapters or is held in `modules_to_save`, with every saved copy, and keep a tie (LCD-1255).

- a float16 or bfloat16 flow model is integrated in float32. With 512 bfloat16 Euler steps the state of Flow Matching, Rectified Flow and Neural ODE did not move (LCD-1262).

- `ScoreSDEForImageGeneration.log_likelihood` no longer adds gradients to the model's parameters, and works under `no_grad` (LCD-1262).

- detection in float16 and bfloat16 (`.half()` and autocast): box areas, IoU, encoding, anchors and FPN levels are computed in float32, so a large box no longer gives NaN IoU, a surviving NMS duplicate, or a wrong anchor, proposal or level. YOLOv2 and MaskFormer losses are no longer infinite or NaN (LCD-1258).

- areas of int8 and int16 boxes no longer overflow (LCD-1258).

- `scaled_dot_product_attention` in float16 and bfloat16 computes its scores and softmax in float32 on every route (plain, dropout, `need_weights`, `create_graph=True`, compiled). On Metal, bfloat16 gradients were off by up to 14 %, and float16 returned NaN once a score passed 65504 (LCD-1257).

- `from_pretrained` loads the backbone's weights when a task checkpoint goes into its backbone or a backbone checkpoint into a task model. With `strict=False` it used to load nothing and say nothing (LCD-1247).

- `eos_token_id` takes a list, tuple, set or 1-D integer tensor in `generate` and in the text configs, and a row stops at any of them. A list used to be ignored, so generation never stopped (LCD-1250).

- `static` and `compiled` caches accept every length `dynamic` does, and the Transformer refuses a cache longer than its position table (LCD-1252).

- T5 and Transformer `generate` refuse a source that is not 2-D integer ids, an empty source and a mask of the wrong shape by name (LCD-1252).

- int8 and int16 results of an exported Core ML package wrap as eager does, and saturate when converted from a float (LCD-1248).

- `F.pad` on integer and bool tensors exports a Core ML package that loads (LCD-1248).

- an int32 input passed straight to a Core ML output no longer saturates past 2**23 (LCD-1248).

- `binary_cross_entropy_with_logits` on CPU no longer reads past the end of a broadcast `weight` or `pos_weight` in its backward, and the engine loss and bilinear kernels refuse a vector of the wrong shape (LCD-1249).

- `from_pretrained`, the `AutoModelFor*` classes, `AutoConfig` and `ModelConfig.load` read a folder downloaded from the `lucid-dl` hub. Its nested `config.json` used to be ignored, and a model of default size was built. A folder whose config disagrees with its checkpoint warns once, and is refused if a weight would have another size (LCD-1243).

- `save_pretrained` into a folder that holds the other weight format removes that file, so the earlier weights no longer load in place of the new ones. A failed save keeps the old model whole or installs the new weights, and symbolic links and file permissions are kept (LCD-1245).

- `lucid.coreml.export` refuses `linear`, `matmul`, `conv`, `bilinear`, `tensordot` and `prod` over integers with `UnsupportedOp`. Core ML computes them in float32, so results past 2**24 were rounded and results past int32 saturated. Cast to a float first to export (LCD-1244).

- `CoreMLModel.predict` warns when an integer input passes 2**24. Core ML integers are promised exact only within ±2**24, because some chips compute them in float32 (LCD-1244).

- `CoreMLModel.predict` raises `ValueError` for an int64 input outside int32. It used to wrap (LCD-1244).

- a saved `yolo_v3_tiny` loads through `AutoModelForObjectDetection` (LCD-1246).

- `F.linear` takes every bias shape the reference takes, such as `()` and `(1,)`, for matrix and vector weights. A vector weight no longer accepts a bias with a single axis longer than 1 (LCD-1242).

- `F.bilinear` refuses a bias whose first dimension is not `out_features`. On CPU it used to read past the end of a shorter one (LCD-1242).

- FCN, U-Net and Attention U-Net with `num_classes=1` train on binary masks. The loss was always zero (LCD-1241).

- YOLOv4 training assigns each object to its best of all nine priors and to every other prior of shape IoU above 0.213, weighs the box term by 0.07, and uses darknet's box gradients clipped at 5. The loss no longer turns into `nan` with float16 heads at large logits, or into `inf` on a large float16 batch (LCD-1235).

- `interpolate` (linear, bilinear, trilinear, bicubic) computes sample weights from exact positions, rounded once, on CPU, Metal and in compiled code. On long axes this is closer to the exact value than the reference, so the last digits can differ from it (LCD-1177).

- the volumetric `affine_grid` uses the same pixel centres as the 2-D one (LCD-1177).

- Faster and Mask R-CNN sample the same number of regions from an image without objects as from one with objects. Such an image used to send all its proposals to the loss (LCD-1238).

- R-CNN computes its classifier loss on 32 positive and 96 background proposals per image (new `batch_size_per_image`, `positive_fraction`) instead of on every proposal (LCD-1238).

- EfficientDet training gives every object its best anchor, also when that anchor already matched another object (LCD-1239).

- BERT, RoFormer and Transformer token classifiers with `num_labels=1` train by mean squared error over the tokens that are not ignored. The loss was always zero (LCD-1236).

- `F.linear` takes a 1-D weight and returns `input @ weight`, with a bias where the reference takes one (LCD-1237).

- `F.normalize` with `p < 1` returned `nan` gradients at zero elements (every element at `p=0`, whose value was also wrong for a single `dim`) (LCD-1229).

- `lucid.cdist` and `pdist` with `p=0` are on the graph and `backward` leaves zero gradients; `pdist` of fewer than two rows no longer drops the graph (LCD-1229).

- VAE and VQ-VAE with `recon_loss="bce"` now compute the cross-entropy from logits. A confidently wrong pixel gets its gradient, and float16 no longer gives NaN (LCD-1225).

- The `ModelOutput.to_tuple` example runs (LCD-1224).

- The Dreamer examples clear gradients before `backward` (LCD-1226).

- `Kumaraswamy.cdf` has the reference framework's slope at `value = 1` instead of `nan` (LCD-1214).

- An infinite incoming gradient through `lucid.linalg.norm` no longer turns every entry into `nan`; the rescaling factor takes no gradient (LCD-1214).

- `lucid.special.polygamma` is accurate to a few epsilons for large arguments (hundreds to thousands of epsilons before for order 8 in `float32` at `1e5`), and `float32` orders of 35 and above no longer answer `nan` (LCD-1214).

- Operands of mixed dtypes are ranked before they are cast, so the result dtype matches the reference. `special.gammainc` and `gammaincc` of an integer beside a float16 or bfloat16 answer in that half dtype. `addcmul(int32, bool, bool)` is int32, not int64. `trapezoid` and `cumulative_trapezoid` of an integer `y` beside a half `x` are half. `poisson_nll_loss` of an integer input and a 0-d float64 target is float64 (LCD-1089, LCD-1100, LCD-1103).

- `cosine_similarity` takes an integer or bool operand beside a floating one. Only a pair with no floating member, or a complex one, is refused (LCD-1084).

- A `lucid.compile` program given a complex64 operand no longer aborts the process. It did for `cumsum`, `cumprod`, `sort`, `argsort`, `topk`, `tile`, `Tensor.repeat`, `scatter`, pooling, and group and batch normalization. Others compiled to a different answer from eager (`clamp`, `tanh`, `div`, `log`, `sqrt` and more). Such a call now runs eagerly, with the usual fallback warning (LCD-1181).

- A compiled training step whose gradient crosses a complex value runs eagerly. One case, a cast to real, compiled to a wrong gradient. `compiled_step`, which has no eager fallback, raises for such a model (LCD-1181).

- `nn.functional.linear` takes complex operands on the CPU, forward and backward (LCD-1150).

- `PeftModel.generate` on an X-LoRA model works with the default arguments, where it raised `ValueError` after the first step. It runs without a KV cache, whatever `use_cache` says (LCD-968).

- A dilated max pool window that holds no input element answers `-inf` with index `-1`, instead of a value from elsewhere in the input. CPU max pooling of `int64` keeps every bit of a value above 2**53 (LCD-1164).

- `linalg.ldl_solve`, `lu_solve`, `solve`, `solve_ex`, `lstsq` and `multi_dot` refuse a wrong operand with the reference's exception class and wording, in its order of checks. `lu_solve` with a 0-d or 1-D factor no longer raises a raw `IndexError` (LCD-1092, LCD-1093, LCD-1096, LCD-1097).

- `linalg.det`, `slogdet`, `ldl_factor`, `ldl_factor_ex`, `matrix_exp`, `pinv`, `matrix_norm`, `lu`, `lu_factor` and `lu_factor_ex` judge a wrong shape before a wrong dtype; `eig` and `eigvals` judge the dtype first, as the reference does (LCD-1092).

- `linalg.lu`, `lu_factor` and `lu_factor_ex` answer an empty bool or integer matrix, and `multi_dot` answers an empty bool pair (LCD-1117).

- `quantile` and `nanquantile` take the upper sample at the ceiling of the position, computed in the input's precision. With `interpolation="higher"` or `"midpoint"`, a position that lands on a sample answered the next sample, or the mean with it. Infinite samples are mixed as the reference mixes them (LCD-1176).

- `nn.LogSigmoid` stays finite for large negative inputs, where it returned `-inf`. It now calls `F.logsigmoid` (LCD-1176).

- Pop pending unwired trace nodes when an `OpScopeFull` unwinds on an exception before `on_op_io` (such as shape-mismatched `cat`, invalid `gather`, or refused `dropout_stateful`), so refused ops leave `Tracer.op_count()` unchanged and `lucid.compile` callers that catch the refusal compile without falling back to eager; forbid bare `GradMode::set_enabled(`, `set_inference_enabled(`, and `set_current_tracer(` calls outside their guard owners and bindings in `tools/check_cpp_layers.py` (LCD-1045).
- Coerce single-element integer tensor count, bound, and dimension arguments through a single-owner `_as_int` helper across tensor and random factories (`randperm`, `randint`, `randint_like`, `eye`, `empty_strided`, `linspace`, `logspace`, `zeros`, `ones`, `empty`, `full`, `rand`, `randn`, `normal`, and `Tensor.new_*`), preventing narrow-width integer tensors (`int8`/`int16`/`int32`) from wrapping 64-bit bounds checks and refusing bool tensors with `InvalidArgument` (`RuntimeError`) and float/complex/multi-element tensors with `TypeError` (LCD-1064).
- `multinomial(input, num_samples)` reads a tensor `num_samples` as the integer it holds, through the same `_as_int` helper as the factories. Before, the bounds check ran in the tensor's own width, so an int8, int16 or int32 0-d `num_samples` wrapped the category count (200 categories read as -56 in int8). A bool or float tensor leaked a `TypeError` from an internal `reshape`, and a multi-element tensor leaked `RuntimeError: Boolean value of Tensor ... is ambiguous`. Now a bool raises `InvalidArgument` and a float or multi-element value raises `TypeError`, as the reference does (LCD-1121).
- equalize is non-differentiable and detaches (LCD-897)
- scale each qr column before its reflector (LCD-862)

- refuse a trace that rebinds a slot a later call reads

- ask a SlotWatch for what each trace rebound, not the call

- open only built-in containers; pin the watch's lifetime

- record a copy derived from a tensor the call did not make

- carry a decode step's writes to outside tensors

- leave a parameter the loss never reaches None in a segment

- refuse a host read of a tensor from outside the call

- a write that reads a kept tensor is not a constant one

- refuse a feed another thread computed during the call

- keep the old wording in the off-thread refusal

- complete the call when a traced forward raises

- walk the object a bound method or callable is bound to

- key a segmented step's eager verdict to its signature

- compiled extremum ops keep NaN and split ties as eager

- compiled activation gradients take eager's side at kinks

- max/min backward follows the reference through a NaN slice

- a removed tensor hook counts as no hook

- a node hook on a traced value sends the call to eager

- a max pool keeps an all -inf window at -inf

- a compiled max pool carries a NaN to its output

- validate guidance_scale and queue, keep drift energy

- reduce a rank-5+ tensor at its fused lower rank

- reduce alternating-axis rank-5+ sum/mean/max/min blockwise

- answer drift_energy in the model's dtype

- get_default_device returns a device (LCD-857)

- an empty Parameter or Buffer takes the default dtype (LCD-924)

- Episode keeps tuple len, step count is num_steps (LCD-869)

- extremum half tie share and zero max/min sign (LCD-879)

- stop putting lucid/ on sys.path at import (LCD-931)

- fmax/fmin rank a signed-zero tie (LCD-929)

- executable cache key covers the compile policy (LCD-922)

- efficientdet_d7 uses the paper's B6 backbone (LCD-884)

- cspnet backbones declare their headless count (LCD-884)

- coatnet base counts and coatnet_6 label (LCD-884)

- efficientformer base declares headless counts (LCD-884)

- dreamer_v3 says its sizes are Table 3's labels (LCD-884)

- optimizer plans key on the compile policy (LCD-932)

- every entry answers eagerly on a first-run MPSGraph fail

- compiled_step applies a tracked norm's statistics

- a refused segment backward answers eagerly (LCD-938)

- slogdet reads the LU diagonal, not det (LCD-939)

- vector_norm and fro share one tiny-magnitude rescale (LCD-940)

- UPLO case-insensitive; householder_product takes k <= n (LCD-940)

- lu takes any shape with its gradient; complete QR refuses Q's tail (LCD-940)

- vector_norm rescale is CPU-only; Metal stays plain (LCD-940)

- solve and householder_product refuse mixed dtypes (LCD-940)

- householder_product refuses a wide input (LCD-940)

- lstsq estimates condition from two starts (LCD-941)

- slogdet's backward is traced into a compiled step (LCD-939)

- saved non-dense Function output keeps its buffer alive (LCD-948)

- lstsq rank test has no fixed-start blind spot (LCD-945)

- householder_product's tau follows a resized H (LCD-940)

- a ceiling's limit sits above the slowest hosted run (LCD-867, LCD-947)

- range-safe scaled p-norm kernel on the GPU stream (LCD-944)

- keep tiny and huge float32 distances in cdist p=2 (LCD-952)

- retry network drops, feed DETR a smooth image (LCD-953)

- slogdet's singular gradient takes its zero from sign

- det forms eager's zero; bound the cofactor at 24 (LCD-946)

- slogdet's gradient comes from its own LU (LCD-954)

- float32 adapters on half bases, one owner (LCD-956)

- OFT on Linear merges to what its forward computes (LCD-957)

- the dead-code and typing counts of the six are zero (LCD-823)

- RoAd and PSOFT satisfy mypy strict (LCD-825)

- a promoted spelling is not a removal or lost cell (LCD-959)

- param gradient hooks survive Module.to / .data = (LCD-962)

- WaveFT refuses bias; parity test skips first (LCD-826)

- OSF hooks hold the frozen factors, not the layer (LCD-963)

- FRoD builds its basis where the weights are (LCD-963)

- a key/value prefix is as wide as the attention (LCD-958)

- a decoder prefix has the decoder's layer count (LCD-958)

- the class-name helper no longer shares a facade name

- a factorising LoRA init is refused on a stacked layer

- api-data build parses lucid/ once, exits when done (LCD-969)

- file a trained bias on a stack where one method files it

- a layer holding DoRA is not an additive term (LCD-965)

- add_weighted_adapter on a mixed model takes LoraModel's args

- read a fused qkv's norms beneath a stack of layers (LCD-966)

- take back what a failed add put in the tree (LCD-972)

- draw an overview page's own members (LCD-973)

- one Attributes heading, long names wrap (LCD-973)

- a merged layer keeps applying what it did not fold (LCD-971)

- refuse a partial merge LN tuning cannot apply (LCD-971)

- clear the ruff errors in the api-data scripts (LCD-970)

- a wide display formula scrolls in its own box (LCD-974)

- one id per section, on its heading (LCD-974)

- start an added adapter from pre-merge weights (LCD-975)

- put a merged layer back with what its merge kept (LCD-975)

- count only the methods that build on the API card (LCD-978)

- show the copy-link icon on sub-package headings (LCD-978)

- EVA rebuilds an adapter at the rank its data gave (LCD-977)

- EVA rank 0 removes only its adapter from a layer (LCD-979)

- copy-link icons reachable by keyboard, one per host (LCD-980)

- EVA reloads each layer by name, refuses all rank 0 (LCD-982)

- TinyLoRA adapter files carry the vectors they read (LCD-984)

- Uni-LoRA adapters each choose save_indices (LCD-984)

- Arrow router survives deletes, owns its init rule (LCD-983)

- receiver position reads forward references (LCD-987)

- the numpy protocol's signature reads without numpy (LCD-987)

- refuse a trace that reads Tensor._version (LCD-986)

- strict index mode raises on Metal like the CPU (LCD-892)

- strict index mode reaches the Python index guards (LCD-892)

- from_numpy reads without numpy via _NumpyArray (LCD-989)

- a refused trace puts the module's state back (LCD-990)

- type the buffer slots SlotWatch restores (LCD-990)

- a replaced buffer gets a verdict, grads go back (LCD-992)

- undo a trace when its entry does not run (LCD-992)

- DreamerV3 actor/reward heads follow the release (LCD-950)

- strict index mode compiles no index op (LCD-991)

- DreamerV3 dense layers start as the release's (LCD-993)

- keep DreamerV3Config's released field order; refresh summaries (LCD-950)

- record the scaled p-norm in a compile trace (LCD-955)

- range-safe lp_normalize backward and CPU norm (LCD-994)

- eager lp_normalize backward honours the eps floor (LCD-994)

- repeat and tile intermediates stay at rank <= 4 (LCD-995)

- range-safe graph-mode lp_normalize backward (LCD-996)

- attest runs each suite in chunks, names a dead one (LCD-999)

- carried wide-integer gathers merge axes first (LCD-997)

- range-safe div and reciprocal backward (LCD-998)

- range-safe half op-math div backward (LCD-998)

- div and reciprocal VJPs never square a divisor (LCD-1004)

- a page enters by fading, it no longer slides its headings

- sidebar reveal scrolls its own area, not the whole page

- a copied section link lands, and the export is visible pre-JS

- review of LCD-1005 - loopback server, listeners, CI steps

- make three ceilings readable by the recorder (LCD-947)

- CPU p-norm kernel and a scale-free PNormBackward (LCD-1003)

- serve the CPU p-norm from the scaled kernel (LCD-1003)

- a zero entry no longer NaNs a recorded p<2 norm (LCD-1003)

- every spelling of every axis takes the p-norm kernel

- bound the session cache by estimated bytes (LCD-1000)

- byte cap review fixes, scope and env parsing (LCD-1000)

- bound each wrapper's signature cache (LCD-1008)

- make SignatureCache pop and listings atomic (LCD-1008)

- pack a cross-device move into its buffer in one pass

- move across devices without densifying the source first

- serve 0 < p < 1 from the p-norm kernel (LCD-1009)

- route the quasi-norms to the range-safe p-norm (LCD-1009)

- keep small-p p-norm terms and root in range (LCD-1009)

- scale the p < 1 norm gradient by the max entry (LCD-1009)

- refuse bool in topk at both ends (LCD-1011)

- wide take merges only for a rank <= 4 answer (LCD-1014)

- rank pass owns the layout of index-taking ops (LCD-1014)

- finite quasi p-norm gradient where N/m overflows (LCD-1017)

- no NaN from the exponent tail at an inf base (LCD-1017)

- CPU argmax/argmin on bool name the cast (LCD-1013)

- exit waits for running first-run workers (LCD-1019)

- range-safe recorded p-norm gradient below p = 2 (LCD-1018)

- the survey's probes put determinism back (LCD-1020)

- exit drain follows forks and capture release (LCD-1023)

- j0 and erfcx derivatives exact over the range (LCD-1030)

- float64 bessel_j0 curvature at the origin (LCD-1030)

- range-safe asinh/acosh/atanh and their slopes (LCD-1028)

- acosh slope stays finite below -1, as the reference's (LCD-1028)

- range-safe log1p, logaddexp, atan2, hypot graphs (LCD-1029)

- hypot axes and infinities, atan2 zero-x slope (LCD-1029)

- tanh inverse by atanh, stable log-det (LCD-1035)

- sinc and logcumsumexp call their canonical ops (LCD-1035)

- expm1 and log1p where the sum rounds to 1 (LCD-1035)

- corr-cholesky log-det is a function of x (LCD-1035)

- multigammaln refuses a bool like the reference (LCD-1020)

- resample a bool mask as float32 (LCD-1020)

- round a sum before a cancelling subtraction (LCD-1033)

- guard C - (C - x); pin the unguarded cases (LCD-1033)

- refuse a bool in linear, conv and dropout (LCD-1025)

- number params follow the tensor dtype (LCD-1040)

- StudentT range-safe in df (LCD-1037)

- StudentT entropy slope, inf and NaN lanes (LCD-1037)

- detach dropout_stateful's tracer through the guard (LCD-1042)

- restore the raw grad flag after a tracked grad add (LCD-1042)

- bool parity in losses, norms, vander and allclose (LCD-1024)

- a bool loss target is a dtype mismatch (LCD-1024)

- broadcast parameters as views, not arithmetic

- check the loss operands the dtype table does not hold

- stable log-beta, log-comb and gamma-family densities

- route InverseGamma, Kumaraswamy, Multinomial via log-beta (LCD-1041)

- search two operands of different dtypes at their common dtype

- build isin's Python operands on the other operand's device

- preserve small incomplete gamma deviances (LCD-1034)

- compute principal complex inverse hyperbolics on Metal (LCD-1036)

- name the ops the emitter tests select, guard a nil op name (LCD-1043)

- read the entropies' G and D by recurrence (LCD-1053)

- never offset an empty tensor's null buffer (LCD-1047)

- keep an empty LSTM batch from offsetting its null gate buffer (LCD-1047)

- return before conjugating an empty complex64 buffer (LCD-1047)

- derive aliases from their target; guard every alias pair

- refuse integers in composites, linalg and samplers as the reference does

- refuse integers in nn.functional entries as the reference does

- refuse integer operands of the losses with the reference's class

- resample integer label masks as float32, cast mix labels to int64

- one owner per (op, dtype), refuse histogramdd integers, drop dead branches

- compile shapeless only through ShapelessFused (LCD-1062)

- rank kron and the stacking ops as dimensioned (LCD-1060)

- cross refuses operands of two dtypes (LCD-1060)

- import the refusal helpers under private names

- exact wrapping integer GEMM on CPU and GPU (LCD-1067)

- take a bool outer product through the elementwise product

- dot takes 1-D only, inner of a 0-d operand is a product

- lerp and addr rank a 0-d operand as the reference does

- column_stack lifts a 0-d input to a column

- outer and ger name a vector that is not 1-D as the reference

- addr keeps a complex alpha and refuses a bad vector or input

- check the extent of every result built by fresh (LCD-1072)

- `max(a, b)` and `min(a, b)`, and the methods `Tensor.max(other)` and `Tensor.min(other)`, with a tensor second argument (positional or `other=`), failed with "item() can only be called on a tensor with one element". They now return the elementwise maximum or minimum, exactly `maximum(a, b)` / `minimum(a, b)`: same promotion, broadcasting, NaN propagation and gradient (LCD-1073).

- `index_add` casts a float `alpha` to an integer tensor's dtype, as the reference does; it raised `DtypeMismatch`. `lerp` with a zero-imaginary complex weight on a float tensor now answers; it raised `TypeError` (LCD-1076).

- `mse_loss`, `l1_loss` and `smooth_l1_loss` rank a 0-d operand as a dimensioned one after broadcasting, as the reference does. A float32 scalar beside a float16 vector now gives float32 (was float16) (LCD-1074).
- `cosine_similarity` broadcasts its operands before taking the norms. `cosine_similarity(tensor(0.5), tensor([1., 2.]), dim=0)` is now `0.9487` (was `1.342`), and a 0-d operand beside a matrix with `dim=1` no longer raises (LCD-1074).
- `gaussian_nll_loss` ranks a 0-d `var` as the dimensioned operand the reference unsqueezes it to (LCD-1074).

- `addmm`, `addmv`, `addbmm` and `baddbmm` accept a bool `alpha` / `beta` (1 or 0); they raised "Boolean alpha only supported for Boolean results." `index_add` on a bool tensor accepts a float or complex `alpha` and reads it as `alpha != 0` (LCD-1078).
- A scale factor the tensor's element type cannot hold raises `RuntimeError: value cannot be converted to type <T> without overflow`, as the reference does. Before, it wrapped (`alpha=300.7` on int8 was 46), leaked Python's OverflowError or ValueError (inf, NaN), or became inf (past float32's range, or past float16's for `add`, `sub`, `addmv`, `addr`, `index_add`). This covers `addmm`, `addmv`, `addbmm`, `baddbmm`, `addr`, `addcmul`, `addcdiv`, `lerp`, `index_add` and the `alpha` of `add` / `sub` / `rsub` (LCD-1078).
- `sub` and `rsub` range-check the negated `alpha`, as the reference does: `128` is an int8 alpha for `sub`, and `-128` is refused (LCD-1078).
- The in-place pow overflow refusal names the reference's C++ type (`int8_t`, `c10::Half`) instead of the engine enum (`I8`, `F16`) (LCD-1078).

- `pow` of a complex64 tensor on Metal answers `std::pow`'s special values at a zero base, as the CPU and the reference do. `0 ** 0` is `nan+nanj` and `0 ** -1` is `inf+nanj`, where MLX gave 0 for every exponent. This covers the tensor, scalar-exponent and scalar-base forms and the zero-base gradient, which had been a finite 0 where the reference is NaN. The patch costs one extra pass over `mx::power` (about 1.5-1.7x the bare op); lanes with a non-zero base are unchanged (LCD-1082).

- `linalg.solve_triangular` refuses a non-square A, a B whose rows (columns with `left=False`) do not fit A, and batches that do not broadcast with the reference's class, message and order of checks (LCD-1083).

- On float16 / bfloat16 tensors, `addmm`, `addbmm`, `baddbmm`, `addcmul`, `addcdiv` and `lerp` (free functions, `Tensor` methods and in-place twins) compute in float32 and round once, as the reference does. Before, they rounded the scalar, each product and each sum to the half type: `addmm(bfloat16, alpha=300.7)` is now 604 (was 600), and `lerp(float16, weight=70000)` is now 1.0 (was NaN). Gradients still reach each operand in its own dtype. float32 and float64 are unchanged (LCD-1087).

- `trapezoid` and `cumulative_trapezoid` accept a 0-d `x`, read as one coordinate along `dim`. Before, they raised "There must be one `x` value for each sample point". Now:
  - a `y` of two samples or fewer integrates to 0 (empty for the cumulative form);
  - a longer `y` is a shape mismatch;
  - a float64 `x` beside a float32 `y` answers float64, as in the reference;
  - `trapezoid` of a `y` with no sample answers in `y`'s own dtype, as the reference does (LCD-1075).

- `reset_classifier(n)` on the zoo's classification models builds the new head with the old head's dtype and device, and updates `config.num_classes`. Before, a float16 or Metal model got a float32 CPU head, and the config still named the old class count. GoogLeNet's and Inception v3's auxiliary heads are resized with the main head. SENet, I-JEPA, V-JEPA, V-JEPA 2 and InceptionNeXt gain a working `reset_classifier`; before, it raised or left the head unchanged (LCD-1106).

- A 0-d tensor passed as a scale factor (`alpha`, `beta`, `value`) is read as the number it holds, through the same rules as a Python number. This matches the reference for `add`, `sub`, `rsub`, `subtract`, `addmm`, `addmv`, `addbmm`, `baddbmm`, `addr`, `addcmul`, `addcdiv`, `index_add` and a non-tensor `lerp` weight, and for their method and in-place forms. Before, it was treated as an operand: a float64 0-d `alpha` could promote the result, and some ops raised. A tensor `lerp` weight is still an operand. The refusal message names the spelling used (`addcmul_()`, `index_add_()`), except `subtract`, which says `sub()` (LCD-1088).

- A negative `max_new_tokens` raises `ValueError` on every `generate` that takes it, before the encoder runs. Before, decoder-only `generate` returned the prompt unchanged (LCD-1110).

- Vision, detection and segmentation configs refuse, when they are constructed and by field name, values their model cannot build. Before, such a value failed later or built a broken model. `ViTConfig` refuses an `image_size` that is not a multiple of `patch_size`, and a `dim` that is not a multiple of `num_heads` (before, a `ShapeMismatch` in the first forward). Swin, CvT, PVT, MaxViT, CoAtNet and CrossViT check their per-stage head splits (LCD-1109).
- `ResNetConfig`, `ResNeXtConfig`, `ResNeStConfig`, `SENetConfig`, `SKNetConfig`, `CoAtNetConfig` and the R-CNN / DETR / MaskFormer `backbone_layers` require exactly the number of stages the builder lays out, each at least 1. Before, a short `hidden_sizes` raised `IndexError` at build, a long `layers` was silently cut, and a 0 entry was silently built as one block. `FCNConfig.backbone` accepts exactly the backbones the model builds (LCD-1109).

- `generate()` (decoder-only, `T5ForSeq2SeqLM`, `TransformerForSeq2SeqLM`) checks its sampling arguments and raises `ValueError` with the reference's messages. Before, a bad value produced NaN-driven tokens or crashed in `topk`. `repetition_penalty` must be strictly positive, greedy or not. Under `do_sample=True`: `temperature` must be strictly positive, `top_k` is `None` or `0` (off) or a positive integer, and `top_p` lies in `[0, 1]`. Greedy decoding still ignores the sampling-only knobs. The arguments are checked before any work: `max_new_tokens=0` no longer skips the check, and the seq2seq models check before the encoder runs (LCD-1108).
- `generate(..., top_k=0)` turns the top-k filter off; it crashed with `ShapeMismatch`. `top_p=0.0` keeps the most likely token; it kept none and sampled uniformly over the vocabulary. `top_p=1.0` is a true no-op. An unknown `cache_implementation` raises `ValueError` on all three loops, whether or not the cache is used; before, it was read as `"dynamic"` (LCD-1108).

- `CSPNetConfig` refuses an unknown `stem_pool` (anything but `"max"` or `""`) and an unknown entry in `block_type` (anything but `"bottle"` or `"dark"`), naming the field and, for the tuple, the index (`block_type[1]`). Before, a typo in either silently built the other layout (`_DarkBlock`, no stem pool) (LCD-1113).
- A negative block count is refused by field name on every vision, detection and segmentation config: `ViTConfig.depth`, the `depths` of Swin, ConvNeXt, CvT, PVT, MaxViT, EfficientFormer, InceptionNeXt, CrossViT (including its per-stage cross-attention depth, named `depths[1][2]`) and CSPNet, `EfficientFormerConfig.num_vit`, the encoder / decoder layer counts of DETR, MaskFormer and Mask2Former, `Mask2FormerConfig.swin_depths`, `EfficientDetConfig.fpn_repeats` / `head_repeats` and `MaskRCNNConfig.mask_num_convs`, and `DenseNetConfig.block_config`. Before, `range(-1)` was empty, so a negative depth built a model with no stack and raised nothing (DenseNet: a ShapeMismatch in the first forward). A depth of 0 is still accepted where the builder handles it. `DETRConfig.num_bbox_layers` and `Mask2FormerConfig.num_decoder_layers` must be at least 1: below that the box head is one layer and the masked decoder is the same empty stack as one layer (LCD-1113).

- ViT, I-JEPA and CLIP's image tower refuse any image that is not `image_size` squared, with one `ValueError` naming the built grid and the size received. Before, ViT's check floor-divided, so any side from N to N+patch-1 passed: the patch conv dropped the border and a 47x47 image answered as its 32x32 crop. I-JEPA and CLIP had no check; they answered 47 the same way and failed at 48 or 64 with an engine ShapeMismatch naming neither size. The reference embeddings refuse the same sizes unless position interpolation is requested (LCD-1107).
- The DiT, MeanFlow, TVM and Drifting latent-size messages gain the "not a multiple of the patch" case. One shared `check_patch_grid` now backs both the vision towers and the generative `check_latent_size` (LCD-1107).

- `lerp` takes the reference's two forms by the weight: `start + weight * (end - start)` for `|weight| < 0.5`, `end - (end - start) * (1 - weight)` otherwise (a `NaN` weight takes the second). `lerp(a, b, 1) == b` now holds exactly (`lerp(1, 1e-8, 1)` was `0` in float32), and an infinite operand gives what its form gives (`lerp(0, inf, 0.5)` is `NaN`, was `inf`). A tensor weight picks the form on the device, with no host read. The gradient is the reference's whichever form the value took: `grad * (1 - weight)`, `grad * weight` and `grad * (end - start)` (LCD-1101).

- `linalg.householder_product` refused a bool or integer input on its 2-D, one-reflector-per-column path only. A batch, fewer reflectors than columns, and no reflectors at all computed the answer in the input's dtype. The reference has no `orgqr` kernel for an integral dtype, and every route now raises `NotImplementedError`, on CPU and Metal, before it picks a route (LCD-1105).
- `linalg.solve` judged shapes before `A`'s dtype, so a bool or integer `A` of the wrong shape, or `left=False` with a 1-D `B`, raised `ShapeMismatch` or `InvalidArgument`, and an integer `A` beside a float `B` raised a dtype-pair error. The reference reports `A`'s dtype first ("Expected a floating point or complex tensor"), and so does Lucid now, for `solve`, `solve_ex` and `tensorsolve`. A bool `A` raises a dtype guard (`DtypeMismatch`) instead of the engine's `NotImplementedError` (LCD-1105).
- `linalg.inv` of an empty integral or bool matrix returned the input unchanged where the reference refuses; it now raises `DtypeMismatch`. A bool square matrix of any size is now `DtypeMismatch` too, where a non-empty one was the engine's `NotImplementedError` (so `inv_ex` and `tensorinv` follow). A non-square input is still a shape error first, as the reference's (LCD-1105).
- `linalg.cross` of two bool tensors computed a bool cross product; the reference has no bool kernel, and Lucid raises `NotImplementedError`. An integer pair is still answered (LCD-1105).
- `linalg.pinv(..., hermitian=True)` and `linalg.matrix_rank(..., hermitian=True)` refused an integral input with the `eigh` kernel's `NotImplementedError`; the reference's `pinv` and `matrix_rank` are a dtype guard on every route, and Lucid now raises `DtypeMismatch` for them on every route, bool included (LCD-1105).
- `linalg.lstsq` of a bool or integer operand raised `DtypeMismatch` whatever the call; the reference raises a dtype guard for a plain call and `NotImplementedError` ("linalg_lstsq_cpu") once `rcond` is given. Lucid now does the same, judged after the shapes (LCD-1105).

- `create_model(5)` / `model_entrypoint(5)` raise `TypeError` for a name that is not a `str` (it was `AttributeError: 'int' object has no attribute 'replace'`); `is_model(5)` answers `False`; `list_models(task=5)` / `list_models(family=5)` raise `TypeError` instead of returning `[]` (LCD-1111).
- `"keys" in out` was `True` and `out["keys"]` returned the bound method for any `ModelOutput`: `[]`, `in`, `keys()` and `get()` now share one lookup, over the dataclass fields that hold a value (LCD-1111).
- `set_input_embeddings` left `config.vocab_size` at the old size (config 100, table and tied head 120), so a `save_pretrained` copy could not load back; the config is replaced on the model and on the trunk inside it, and a config that refuses the new size leaves the model untouched. A `TransformerModel` with separate source and target tables and no `decoder_vocab_size` keeps its target at the old size: the config pins `decoder_vocab_size` instead of letting it follow the source (LCD-1111).
- `generate()` on an empty batch returned `(0, 6)` with an EOS id and `(0, 8)` without: the all-rows-finished early stop is true of zero rows, so it stopped after one step. An empty batch now runs to the length cap either way, for decoder-only and encoder-decoder models (LCD-1111).
- Loading a checkpoint into the wrong class or at the wrong size raised an error that named every missing and unexpected key, hundreds of lines; it now counts each kind of mismatch, names the first few weights and the class the checkpoint was saved from (LCD-1111).
- `AutoModelFor*.from_pretrained` loaded a directory with its own copy of `PretrainedModel.from_pretrained`'s code; both go through one loader, `lucid.models._checkpoint` (LCD-1111).

- Swin zero-pads the right and bottom of an image whose side is not a multiple of `patch_size`, as the reference does, instead of dropping the border: a 35x35 input now sees 9x9 patches, not the 8x8 of its 32x32 crop. Inputs that are already a multiple are bit-identical to before. The Mask2Former Swin backbone shares the same padding helper (LCD-1115).

- Guarded empty-extent and 0-d layout kernels against division by zero, null-pointer `memset`/`memcpy`, null pointer-offset arithmetic, and 0-d underflow: `CpuBackend::pad` (and `GpuBackend::pad` for 0-d scalars), `fill_pad_buffer`, `reverse_along_axis`, `slice_axis`, `insert_axis_slice`, `concatenate`, `stack`, `repeat`, `repeat_backward`, `tile_backward`, and `CpuBackend::expand_and_multiply` (`F.dropout1d`/`2d`/`3d` and `drop_path`) now pass ASan+UBSan cleanly across empty dimensions in every axis position (LCD-1119).

- Remaining vision, multimodal, and generative model configs now refuse negative counts, zero widths, and non-divisible attention heads at construction via the shared helpers in `lucid.models._utils._common`: `DETRConfig`, `MaskFormerConfig`, and `Mask2FormerConfig` check `d_model % n_head` and `num_queries > 0`; `FasterRCNNConfig`, `MaskRCNNConfig`, `FastRCNNConfig`, and `RCNNConfig` validate RPN/RoI counts (sharing `vision/_common/_rcnn.validate_fpn_rcnn_config` while keeping `context_pad=0` and `roi_sampling_ratio=0` accepted); and `CLIPConfig`, `ScoreSDEConfig`, `StableDiffusionConfig`, `DIAMONDConfig`, and `check_patch_grid` refuse negative/zero depths, widths, and divisors (LCD-1118).

- CPU integer arithmetic wraps modulo 2^N at the dtype's width through one helper (`core/WrappingArith.h`) instead of the signed C++ operators, whose overflow is undefined behaviour. The nightly UBSan job had stopped on `vadd_i32` (integer `addmm`) since 12-04. Integer `add`, `sub`, `mul`, floor `div`, `neg`, `abs`, `square`, `cube`, `pow`, `cumsum`, `cumprod`, `trace`, int64 `sum`/`mean`, `scatter_add`, scatter `prod` and the repeat/tile gradients now compute in an unsigned word; results are unchanged wherever nothing overflowed (LCD-1123).
- `neg`, `abs`, `square` and `trace` of an `int64` tensor on the CPU are exact. They went through `double`, so a value above 2^53 lost its low bits and `neg(INT64_MIN)` returned `INT64_MAX` (LCD-1123).

- A tensor whose graph was cut is a leaf again. `Tensor.copy_` of a constant over a tracked tensor, the view-family members an in-place write re-derives, and the non-differentiable in-place path cleared `grad_fn` and `requires_grad` but left `is_leaf` at `False`, so `requires_grad_(True)` was silently ignored and a later `backward()` raised "does not require grad". The leaf flag now follows `grad_fn` in one place (`TensorImpl::is_leaf` / `set_grad_fn` / `clear_grad_fn`); the `Tensor.copy_` docstring writes its equation as a `.. math::` block (LCD-1124).

- A count, dim, bin, length, offset, window size or kernel extent given as a 0-d integer tensor or a NumPy integer is read as the number it holds, through one owner (`lucid/_scalar_args.py`) and the shared readers `_wrap_dim`, `_ntuple`, `_padding_row`, `_adaptive_size`, `_read_lengths` and `_norm_order`. Before, about sixty public ops added, compared or iterated it in the tensor's own width: `cov(correction=int8(1))` over 200 samples gave 666650 instead of 3350; `bincount(minlength=int8)` with an index past 127 raised `IndexError` on CPU and returned shape `(1,)` on Metal; `histogramdd(bins=tensor(4))` raised `iteration over a 0-d tensor`; `diag`/`diagflat`/`diag_embed` with an int8 offset raised "negative dimension -55"; the windows with an int8 size of 127 and `periodic=True` came out empty; and the pools, convolutions, `unfold`/`fold`, `interpolate(size=)`, `moveaxis`, `unravel_index`, `tril_indices` (Metal), the scatters, `gradient`, `ctc_loss(blank=)`, `embedding(padding_idx=)`, `repeat_kv` and `sinusoidal_embedding` failed or wrapped. A real parameter in a 0-d tensor (`huber_loss(delta=)`, `smooth_l1_loss(beta=)`, `bernoulli(p=)`, `gradient(spacing=)`, the `ord`/`p` of `linalg.norm`/`matrix_norm`/`cond`) is read as a number (LCD-1122).
- An integer beyond 64 bits (`eye(2**70)`, `linspace`, `logspace`, `randperm`, every dim, spatial or index argument) raises `ValueError` ("Overflow when unpacking long long"), as the reference does; it leaked the binding's "incompatible function arguments" `TypeError` before. The size-list factories (`zeros`, `full`, `ones`, `empty`, `rand`) now raise `ValueError` too, where the reference raises `TypeError`; that gap is tracked in LCD-1128 (LCD-1122).
- `multinomial` with `num_samples` below 1, or past the category count without replacement, raises `InvalidArgument` (a `ValueError` and a `RuntimeError`); the reference raises `RuntimeError` (LCD-1122).

- Model-zoo configs refuse at construction every count, size and rate the model cannot build or run with, through the shared checks in `lucid.models._utils._common`. `check_divisible` refuses a zero or negative divisor itself (`BERTConfig(num_attention_heads=0)` raised a raw `ZeroDivisionError`, `-1` was accepted); a new `check_dropout` holds every dropout, drop-path, drop-block and drop-connect rate to `[0, 1)` (`class_dropout` stays `[0, 1]`); `Mask2FormerConfig` runs the Swin stage-divisibility check (`swin_embed_dim=100` with heads `(3, 6, 12, 24)` built, then failed in forward); the text, diffusion, flow, DiT and DETR-family configs share `check_unet_trunk`, `check_unet_stages`, `check_ode_solver`, `check_classifier_head` and `validate_detection_transformer_config` instead of per-family copies. A sweep test tries -1 and 0 on every integer field of every registered config (LCD-1129).

- `linalg.lu_factor`, `lu_factor_ex`, `lu`, `lu_solve`, `ldl_factor` and `ldl_factor_ex` raised `NotImplementedError` ("only F32/F64 supported") for a complex matrix, and the CPU `gather`/`diagonal` backward had no complex kernel, so `index_select`, `gather`, `diagonal` and `ldl_solve` of a complex tensor could not be differentiated on the CPU stream (LCD-1098).

- The CPU engine no longer calls `memset`/`memcpy` on the null buffer of an empty tensor or adds an offset to it, finishing the LCD-1119 sweep over every CPU backend method, the LAPACK/vDSP/norm helpers and the kernel primitives. Newly covered: `sdpa` with a zero key length, `embedding` with a zero width, and `zeros`/`eye`/`diag`/`clone` of an empty shape. Every byte copy and zeroing in `backend/cpu` and `kernel` now goes through `backend/cpu/NullSafeBytes.h`; `test_engine_pointer_offsets.py` fails on any raw `memset`/`memcpy`/`memmove` outside it, and `check_cpp_layers` rule 9 also rejects a bare `PhantomMode::set_enabled` (LCD-1126).

- Integer and real scalar arguments across the rest of the Python surface go through the single owner `lucid._scalar_args`, which keeps the reference's two integer parsers apart: the plain one (a Python `int`, a NumPy integer or a 0-d integer tensor) and the size/index/list one (`sized=True`, which also reads a one-element tensor of any shape, an array and an `__index__` object). `dim`, counts and offsets of `unsqueeze`, `cat`, `stack`, `transpose`, `topk`, `chunk`, `narrow`, `tril`/`triu`, `sort`, `cumsum`, `softmax`, `select` and the rest no longer pass through `int(dim)`; `Tensor.size`/`stride`/`unfold`/`sum_to_size`, `lucid.fft.*` (`n`, `s`, `dim`, `d`), `nn.Conv*` modules (NumPy integer kernels), `func.vmap`/`jacrev` `chunk_size` (an `int8` value wrapped and never finished), `nn.init.sparse_`/`dirac_`, `cross_entropy`/`nll_loss` `ignore_index`, `vander`, `vecdot`, `one_hot`, `group_norm` and the convolution `groups` read through it too. `special.polygamma(n)`, `special.multigammaln(p)` and `diff(n=)` with an integer beyond int64 raise instead of hanging. The class guard now enumerates 697 live parameters over 12 modules (LCD-1128).

- A refused `quantized_matmul` (an inference-mode weight, scale or bias with an activation that requires grad) no longer leaves an unwired `quantized_matmul` node (`inputs=[]`) in an active `lucid.compile` / Core ML trace, so `Tracer.op_count()` is unchanged by the refusal and a caller that catches it keeps recording. Every by-hand mint of a trace node now goes through `compile::PendingNode`, which settles through the same rule `OpScopeFull` uses (LCD-1125, follow-up to LCD-1045).

- `F.max_pool1d(x, k, return_indices=True)` (and `F.max_pool1d_with_indices`, `nn.MaxPool1d(return_indices=True)`) now answers an integer input (int8 / int16 / int32 / int64) in its own dtype with int64 indices, as the reference does. The plain 1-D form still refuses an integer, as the reference does; a bool is refused in both forms. The 2-D and 3-D pools and the adaptive pools were already in line with the reference. (LCD-1066)

- `F.grid_sample` read a complex image or grid as its real part: the imaginary part was dropped silently and a float32 tensor came back. A complex image is now refused with `NotImplementedError` and a complex grid with a dtype `RuntimeError`, as the reference does. `F.affine_grid` does the same for a complex `theta`: `ValueError` for both 4-D and 5-D (the 4-D case raised `NotImplementedError`, the 5-D one answered). The `_as_real` cast helper is gone. (LCD-1066)

- `lucid.histogram` and `lucid.histogramdd` refuse a float16 or bfloat16 input with `NotImplementedError`, as the reference does (autocast included). `lucid.histogramdd` answers in its input's dtype and on its device (it answered float64, and on Metal left an unweighted result on the CPU). (LCD-1066)

- `lucid.quantile` / `lucid.nanquantile` (and the Tensor methods) refuse a complex input with a dtype `RuntimeError` (they raised `NotImplementedError` from `argsort`) and refuse a float16 / bfloat16 input unless autocast widens it first. (LCD-1066)

- `lucid.quantile` / `lucid.nanquantile` read `q` before the input and refuse a `q` outside `[0, 1]` (a NaN too, every element of a tensor or sequence); `q=-1` used to answer the second-largest element, `q=-0.1` an extrapolated value, and `q>1` raised an `IndexError`. (LCD-1066)

- The Core ML sparsify export and the training-time pruning mask read the magnitude cutoff of a float16 / bfloat16 weight through float32, since `quantile` no longer takes a half. (LCD-1066)

- `dtype_contract.json` listed no verdict for `lucid.histogramdd` and, once `quantile`'s probing call was refused, none for `quantile` / `nanquantile`: both are measured now, and every symbol the generator cannot replay on the reference is listed under a new `unmeasured` key instead of vanishing. (LCD-1066)

- `F.avg_pool2d` / `avg_pool3d` `divisor_override`, `F.pixel_shuffle` / `pixel_unshuffle` factors, `F.channel_shuffle` `groups` and `F.multi_head_attention_forward` `embed_dim_to_check` / `num_heads` read their integers through the shared scalar-argument owner: a bool, a float or a many-element tensor is refused with `TypeError`, as the reference refuses it. (LCD-1128)

- An in-place write into a tensor that is in the autograd graph keeps it there, as the reference does, instead of cutting it out. `Tensor.copy_` of a constant over a tracked tensor (`buf = w * 1; buf.copy_(const)`) returned a tensor with no `grad_fn` and `requires_grad=False`, so a loss built from it raised "does not require grad" at `backward()`; the reference keeps it with a copy node and a zero gradient toward its old position. The same cut hit `fill_` / `zero_` through the engine's assignment path, and the in-place comparison and logical ops (`eq_`, `ne_`, `ge_`, `gt_`, `le_`, `lt_`, `greater_`, `less_`, `logical_and_`, `logical_or_`, `logical_xor_`, `logical_not_`, ...) through the Python in-place writer. One owner now decides: `lucid.autograd._overwritten.land` wraps any source that carries no graph into the "write" node (zero toward the old value, the source's gradient routed through when the source requires grad), and the engine's two silent cuts (`TensorImpl::assign_from`, `inplace::overwrite_and_bump`) are fail-safes — the first refuses a graph-less source for a tracked tensor before any value changes, the second keeps the tensor in the graph with a zero derivative. `buf.copy_(src)` with a grad-requiring `src` still routes the gradient to `src`, and the old position's `.grad` is zeros where it used to be `None` (LCD-1130).

- `Tensor.fill_`, `Tensor.index_fill_` and `index_fill` (`Tensor.index_fill`, `lucid.index_fill`) take a 0-d tensor value that requires grad and route its gradient (`b.fill_(w[0])` gives `w.grad == [n, 0, 0]`); the value used to be read as a constant. The signatures are `fill_(value: Tensor | float)` and `index_fill(..., value: Tensor | float)`; the value is cast to the input's dtype and device without leaving the graph. A value tensor that is not 0-d now raises `RuntimeError`, as the reference does, worded once in `lucid.autograd._overwritten.scalar_value` (LCD-1130).

- The CPU stream's complex multiply no longer recovers an infinity from `inf * NaN`. `std::complex`'s `*` and `/` follow C99 Annex G, so `lucid.tensor([-1+0j, 1+1j]) * lucid.tensor([inf+nanj, inf+nanj])` was `[-inf+nanj, inf+infj]` on the CPU where the reference and Metal give `[nan+nanj, nan+nanj]`. A Python number divided by a complex tensor (`2.5 / a`, and `lucid.div` / `divide` / `true_divide` with the number first, so every spelling answers alike) now takes the reference operator's route, `a.reciprocal() * 2.5` (the two differ at a divisor that is zero in both lanes: `nan+nanj` against `inf+nanj`), and the CPU stream gained complex `reciprocal` (the quotient `1 / z`; it raised "dtype not supported"). Every CPU kernel that multiplies or divides complex values now takes the plain product `(ac - bd) + (ad + bc)i` and the reference's quotient from one owner, `backend/cpu/ComplexArith.h`: element-wise `*` and `/` (and a complex multiplied or divided by a real scalar), `prod`, `cumprod`, `scatter_reduce(prod)`, `inner` and `tensordot`, and with them the backward of each. The CPU gradient of `pow` at a zero base, which multiplies by `inf + nan j`, now matches the reference (`-inf` where it was NaN, at six exponents for the base and four for the exponent). Known differences, kept: Accelerate's `cblas_cgemm` / `cblas_zgemm` takes a different path for a 1x1 product and is not the plain formula there at an infinite or NaN operand (a lane the textbook formula leaves infinite can come back NaN); a BLAS is not rewritten for non-finite operands. Metal's complex divide and `cumprod` also differ from the reference at such operands (MLX). (LCD-1091).

- The CPU stream answers a complex64 / complex128 tensor for `square`, `sqrt`, `rsqrt` and `exp` (LCD-1136). Each raised `NotImplementedError: <op>: dtype not supported` on the CPU where Metal and the reference answered (`lucid.exp(lucid.tensor([1+1j], dtype=lucid.complex64))`). `sqrt` and `exp` are the `std::` function of the element, the call the reference's CPU kernel makes; `square` is the plain product `x * x`, the kernel `a * a` runs; `rsqrt` is `1 / sqrt(x)` through the reference's quotient (`complex_div`), not `std::complex`'s `/`. At every value of `{inf, -inf, nan, 0, -0, 1, -2}^2` (49 values, both widths) each agrees with the reference lane by lane.
- The same CPU rows now exist for `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan` and `log2` (complex64 / complex128; `log2` divides by `ln 2 + 0j` as the reference does), and so for the composites built on `exp` and `sqrt` (`expm1`, `asinh`, `acosh`). Their gradients follow the conjugate convention of `autograd/ComplexGrad.h`: `CpuBackend::mul_scalar` takes complex64 / complex128 as a complex product by `scalar + 0j`, which the backward formulas of `sqrt`, `rsqrt`, `square` and the trigonometric family reach with a chain-rule constant.

- **Complex `asinh` / `acosh` / `atanh` return the principal value on the CPU and for `complex128`** (LCD-1149). Only Metal's `complex64` had it; every other complex input took the textbook `log(z + sqrt(z*z ± 1))` / `log((1 + z) / (1 - z)) / 2`, which lands on the other sheet for `Re z < 0` (`acosh(-2+1j)` was `-1.469-2.634j`, the answer is `1.469+2.634j`; 35 of 72 grid points were wrong), cancels to `-inf` for a large negative real part (`acosh(-1e4)`, `asinh(-1e4)`), took the wrong sign of a zero real part (`asinh(-0+2j)`) and was NaN at the poles of `atanh` (`atanh(±1±0j)`). One composite (`_complex_inverse_hyperbolic`) now serves {CPU, Metal} x {complex64, complex128}: branch cuts and the lips of a signed zero, infinities, NaN lanes and values up to 1e300 (past where `z*z` overflows) agree with C99 Annex G (to 3 ulp on a value lattice) and with the reference wherever the reference is itself right. The radii where a formula changes form are set per width (float32's 2^20 applied to complex128 was 6e5 ulp off). The derivative (`1 / sqrt(1 + z²)` etc. read on the lip of a cut) is the same on every placement.

- `tools/bench_conv_pool_metal.py` and the `lucid.benchmarks` `train` suite no longer time unevaluated Metal graphs. Per-op cells in the conv/pool sections read a flat ~0.05 ms because the timed call's result was dropped before `lucid.metal.synchronize()`, which only runs tensors still alive; `forward_backward` / `full_step` forced only the forward logits. Both now force every output through the shared `lucid.benchmarks._core.force`; the Metal `train` and `models` baseline numbers are re-recorded on the Studio (LCD-1148).

- The model-suite benchmark (`lucid.benchmarks.bench_models`) and the README figure script (`lucid.test.perf.bench_readme_figure`) now force the backward pass and the optimizer update before stopping the clock on Metal, so Metal `step_mean_ms` / `step_p95_ms` and the figure's training-step panel time the whole step instead of the forward alone (LCD-1154, follow-up of LCD-1148). The recorded Metal `train` / `models` baseline predates the fix and is flagged stale in `baseline.json` until it is re-saved.

- Quality gate: the jscpd duplication collector no longer counts a clone pair that is mostly an import header (an import statement or `#include`/`#import` and at most 3 logic lines on both sides; a docstring tail or opening cut by jscpd's window does not count as logic). Adopting a shared helper in several files no longer raises D2 and blocks the commit. 41 of 1854 pairs were ignored on 2026-12-20; D2 baseline 2406 -> 2324 (LCD-1144).

- The vulture whitelist lost 15 entries that hid nothing, so `tools/test_quality_gate.py::test_every_whitelist_entry_is_needed` is green again; it now names every stale entry with its line. CI's `quality-gate` job runs the gate's own tests (`tools/test_quality_gate.py`, `tools/test_engine_stamp.py`), which no job ran before, and a new test fails when a `tools/**/test_*.py` is in no CI job (LCD-1155).

- On Metal, complex64 `a / b`, `reciprocal`, `sqrt` and `rsqrt` give the reference's value at an infinite, NaN or zero operand, where MLX's complex kernels answered NaN. One owner, `backend/gpu/ComplexDiv.h`, evaluates the reference's scaled quotient (`ComplexArith.h`'s `complex_div`, the CPU stream's) in a single custom kernel pass: `(1+0j) / (0+0j)` is `inf+nanj` (was `nan+nanj`), `1 / (inf+0j)` is `0` where it was NaN, and `number / tensor` follows through `reciprocal` as on the CPU. `sqrt` takes the `std::sqrt` value at an infinite or zero lane (`sqrt(-inf+0j) = 0+infj`, was `nan+infj`; `sqrt(-0-0j)` keeps its signed zero), and `rsqrt` is `1 / sqrt(z)` through the same quotient. Over the 7x7 special pool (2401 pairs) divide differed in 416 pairs, a number over a tensor in 784, reciprocal in 980, sqrt in 686 and rsqrt in 588; all now agree, signs of zero included. (LCD-1137.)

- Rectified Flow now refuses a `resnet_groups` that gives some GroupNorm a group count that does not divide its width when the config is made (for example `base_channels=24, resnet_groups=5`), not later with a GroupNorm error when the model is built. The count is `min(width // 4, resnet_groups)` as before; the config checks the stem width, every stage width and every decoder skip-concat width, and the network reads the same function. Flow Matching no longer carries a `min(groups, channels)` fallback inside its GroupNorm blocks; the config guarantees the count. The config also checks `base_channels` against `resnet_groups` (the stem and the last skip-concat read it even when `channel_mult[0] != 1`). (LCD-1147)

- `import lucid.diffeq` no longer sets the importing thread's `decimal` precision to 60 (it silently moved every later `Decimal` computation from 28 to 60 digits). The collocation tableaux are derived inside their own `decimal.Context`, and the derived tableaux are bit-identical to before. (LCD-1156)

- `lucid.finfo(...)` for `float16`, `bfloat16` and `float32` now returns the exact IEEE constants (`eps`, `max`, `min`, `tiny`, `smallest_normal`) instead of 8-digit decimal roundings, so the values equal the reference framework's field for field (for example `finfo(float16).tiny` is `6.103515625e-05`, not `6.1035e-05`; `finfo(float32).max` is `3.4028234663852886e+38`, not `3.4028235e+38`, which lay above the largest finite float32). `float64` is unchanged. (LCD-1156)

- `tools/check_dead_config_fields` no longer reports `ClassVar` annotations (`bert.signed_token_ids`, `roformer.signed_token_ids`, `t5.token_id_fields`) as dead config fields (LCD-1151).

- The gradient of a complex `scatter_reduce(..., "prod")` is now conjugated (`z.grad = dL/dx + i dL/dy`, the same convention as every other op) on CPU and Metal; it used to return the real-dtype chain rule `g * others` instead of `g * conj(others)`. Real dtypes are unchanged. (LCD-1138)

- A complex tensor raised to a Python number takes the reference's exponent table on both devices, for every spelling (`lucid.pow`, `Tensor.pow`, `**`, `pow_`, `**=`, `lucid.float_power`): `0` is ones, `1` a copy, `2` and `3` are `x * x` and `x * x * x`, `-1` and `-2` are `1 / x` and `1 / (x * x)`, `0.5` and `-0.5` are `sqrt` and `rsqrt` (LCD-1090). `lucid.pow(lucid.zeros(2, dtype=lucid.complex64), 0)` was `nan+nanj` where the reference gives `1+0j`, and `x ** 2` of an infinity or a NaN was not `x * x`.
- The derivative of a complex `x ** 1` at a zero base is 1 (it was NaN), and of `x ** 0` is 0, as the reference's (LCD-1090).
- `1 ** z` of a complex tensor is ones for every `z`, an infinite or NaN element included, and a real tensor raised to a complex number (`x ** (2 + 0j)`) is computed in a complex dtype with the same table (LCD-1090).
- `lucid.float_power(x, number)` keeps the number a scalar, so its power takes the scalar-exponent rules; float64 `float_power(x, 2)` is exactly `x * x` as the reference's (LCD-1090).

- `run_all --check` ignored the baseline's `notes`; it now prints them (and the per-suite commits) before the comparison, so a known-stale baseline is flagged before its regressions are read. `notes` entries may be `{"suites": [...], "text": "..."}`; a partial save of a suite resolves the notes that named only it (LCD-1159).

- The GroupNorm group-count rule is now checked when the config is built, not when the network is, and no model silently bends the group count any more (LCD-1157).
  - DDPM, NCSN (`ddpm_unet` backbone) and ScoreSDE: `check_unet_group_widths` now also covers the stem (`base_channels`). The network's largest-divisor walk and the `min(groups, channels)` fallbacks are gone, so `resnet_groups` reaches every `GroupNorm` as given.
  - NCSN with `backbone="refinenet"` no longer checks `resnet_groups` against the widths: RefineNet uses InstanceNorm++ and has no GroupNorm, so the check never described that network.
  - DIAMOND: every width the denoiser, upsampler (when configured) and, with `with_agent=True`, the reward encoder and actor normalise is checked against its group count `max(1, width // 32)` in the config. A width the network cannot normalise is refused at config time instead of failing inside `GroupNorm` at build.
  - MaskFormer and Mask2Former: the pixel decoder's `GroupNorm(32, ...)` count is one named constant shared by model and config (`PIXEL_DECODER_NORM_GROUPS`). `fpn_out_channels` (MaskFormer) and `d_model` (Mask2Former) are checked against it at config time.
  - Flow Matching: the stem check moved into the shared owner; behaviour unchanged.

- drop the stray name parameter of the Metal weight-grad microbench

- complex `neg` on the CPU stream is a lane negation, as on Metal and in the reference: `-(0+0j)` is `-0-0j` (it computed `0 - z`, which is `+0+0j`; the same `neg` sits inside `sub`'s and every other backward that negates a complex gradient). (LCD-1139).

- the complex gradients of `div`, `mul`, `reciprocal`, `log`, `exp`, `sqrt` and `abs` use the reference's operation order (`g / conj(b)`, `-g * conj((a / b) / b)`, `g * conj(other)`, `-g * conj(y * y)`, `g / conj(x)`, `g * conj(y)`, `g / (conj(y) * 2)`, `g * sgn(z)`) instead of the real chain rule between two conjugations. The numbers are the same at ordinary operands; at a divisor that is zero in both lanes or `-0` (and at `log(0)`, `sqrt(-0)`, `reciprocal(0)`, an infinite `abs` input) the sign of an infinity, the NaN pair and the sign of a zero lane now equal the reference's, on both devices. (LCD-1139).

- The attention head count of the generative U-Nets, and the RefineNet cascade count, are now checked when the config is built, not when the network is (LCD-1162).
  - DDPM, NCSN (`ddpm_unet` backbone) and ScoreSDE: `num_heads` must divide every width that attends, which is `base_channels * channel_mult[i]` of each stage whose side is in `attention_resolutions`, and of the deepest stage (the middle block always attends). `DDPMConfig(sample_size=8, base_channels=16, channel_mult=(1,), attention_resolutions=(), resnet_groups=4, num_heads=3)` used to be accepted and then raise `channels (16) must be divisible by num_heads (3)` inside `DDPMModel`; it is refused by the config (`check_unet_attention_heads`). NCSN with `backbone="refinenet"` has no attention and still reads no `num_heads`.
  - DIAMOND: every width a self-attention block reads (the denoiser's and the upsampler's middle blocks and attending stages, and the reward encoder's deepest stage) must be split into whole heads by `max(1, width // attention_head_dim)`. A width such as 66 passed GroupNorm and then failed with a reshape `ShapeMismatch` at the first forward (`create_model("diamond", sample_size=16, unet_channels=(66, 66), unet_layers=(1, 1), attn_depths=(0, 0), cond_dim=16)`); it is refused at config time. A width below `attention_head_dim` (one head) is still accepted.
  - NCSN with `backbone="refinenet"`: `channel_mult` must name four widths, one per cascade the network builds; any other length used to fail only when `NCSNModel` was built and is now refused by `NCSNConfig`.
  - Every config the checks refuse is one the network could not build or forward before; no config that built is refused, and the registered factories keep their `state_dict`, parameter count and forward output bit for bit.

- `resize_token_embeddings` pads the row the config's pad id names, as a model rebuilt from the resized config does (LCD-1158). A negative (from-the-end) `pad_token_id` on BERT / RoFormer lost its table's `padding_idx` on a shrink and kept the old last row on a grow, so the pad row was neither zero nor gradient-masked; a pad id moved with the `pad_token_id=` keyword, at the same size or another, was ignored the same way. The table's padding row is now the new config's pad id resolved against the new row count (rounded size included); a pad row past the old table is zero, and every row the old table had keeps its values. Moving only the pad id at the same size now returns a table with the new `padding_idx` (a new `Embedding`, same rows). A family whose table has no padding row (GPT-2, T5) still has none.

- A string "mode" field of a model config now has to name a value the model builds; a misspelt one is refused when the config is built instead of silently selecting a default branch (LCD-1165).
  - Generative: `act_fn` (every generative config, `silu`/`swish`/`relu`/`gelu`/`elu`; the VQ-VAE keeps its narrower list), `DiffusionModelConfig` / `DDPMConfig` / `DiTConfig` `beta_schedule` and `prediction_type` (`StableDiffusionConfig` already refused a `beta_schedule` other than `linear` / `scaled_linear` and now says it through the same check), `NormalizingFlowConfig` family (`NICE`, `RealNVP`, `NeuralODE`) `prior`, `DiTConfig.conditioning`, `NICEConfig.input_reorder`, `NeuralODEConfig.field`, `NeuralODE` / `FlowMatching` / `RectifiedFlow` `trace_method` and `trace_noise`, `FlowMatchingConfig.path`, `RectifiedFlowConfig` `embedding_type` / `progressive` / `progressive_input`, `MeanFlowConfig` `time_conditioning` / `time_sampler`, `TVMConfig` `time_sampler` / `time_embedding_init`, `VAEConfig` / `VQVAEConfig` `recon_loss`, `DreamerConfig` / `DreamerV2Config` / `DreamerV3Config` `action_space` (and `DreamerConfig.cnn_act`, `DreamerV2Config.actor_grad`).
  - Text: `hidden_act` of every language-model config is checked against the activations the family builds (a typo used to fail only when the model was built). `TransformerConfig.hidden_act` takes `gelu`, `gelu_new` and `relu` only: `silu` and `swish` used to be accepted and silently run ReLU (the encoder layers have no such activation). `BERTConfig` / `RoFormerConfig.position_embedding_type` accepts the one scheme each builds (`absolute` / `rotary`); the other value used to be ignored.
  - Multimodal: `CLIPConfig.act_fn` accepts `quick_gelu` only (both towers build QuickGELU, the activation the released weights were trained with); `gelu` / `relu` / `silu` used to be accepted and still built QuickGELU.
  - Vision: `IJEPAConfig.objective` and `VJEPAConfig.objective` are checked against the discrepancies they build.
  - The value sets are single sources (a module-level `Literal` alias, `NCSNBackbone`, `InputReorder`, `PredictionType`, `ActionSpace`, `ReconLoss`, `TraceMethod`, `TraceNoise`, read by both the config check and the annotation, or the dispatch table the model reads). A new class-wide test (`test_models_config_choices.py`) walks every concrete config under `lucid.models`, so a field added later is held without being listed: each refuses an unknown value at config time, each listed value builds unless the family says why not, and each accepted value reaches a different model branch.
  - Left as free text: `solver` (`FlowMatchingConfig`, `NeuralODEConfig`, `RectifiedFlowConfig`; `lucid.diffeq` refuses an unknown method at the first solve) and the informational `variant` label of CoAtNet / CvT / PVT.

- `python -m lucid.benchmarks.run_all --check` counts the current metrics that have no baseline entry and names the suites with none at all, instead of skipping them silently; `--strict` exits 3 when anything went uncompared (LCD-1160)

- `python -m lucid.benchmarks.run_all --check` exits 2 when nothing could be compared (it said "No regressions detected" for an empty run), and reports the baseline entries of the selected suites that the run did not produce; `--strict` fails on those too (LCD-1169)

- `python -m lucid.benchmarks.run_all --check` gates the GPT-2 decode `mean_ms` and `tok_s` metrics, which matched no rule and were never judged. It also says how many entries are informational only (p95 and overhead ratios), and a metric whose name is in no class fails `--check` with exit code 4 and is refused by `--save`. The `--strict` failure message counts the baseline entries the run did not produce too (LCD-1171)

- CPU complex `sqrt` and `rsqrt` match the reference bit for bit: `sqrt(-2+0j)` is `0+1.414j` (it was `1.07e-07+1.414j`, the C++ library's polar form) (LCD-1163)

- complex gradients of `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`, `log2`, `rsqrt` and `square` agree with the reference at zeros, infinities and NaN on the CPU; on Metal they agree wherever the forward does. Ordinary values are unchanged to rounding (LCD-1163)

- `sgn` (value and gradient), `angle` and `x ** e` for `e` in 0, 1, 2, 3, -1, -2, 0.5, -0.5 (gradient) of a complex tensor follow the reference at zeros, infinities and NaN (LCD-1163)

- `isclose` / `allclose` on `int32` and `int64` no longer wrap the difference: `2**31 - 1` and `-2**31` counted as close within `atol=1` (LCD-1048)

- `DDPMScheduler` samples with `prediction_type="v_prediction"`, which the config already listed and the scheduler refused, and `DDPMScheduler.get_velocity` builds the training target (LCD-1166)

- DDPM, NCSN (`ddpm_unet`), Score SDE and Flow Matching apply `act_fn` at every site of the U-Net, the timestep MLP included; they built SiLU whatever was asked for. `VQVAEConfig.act_fn` lists `"elu"`, which its model already built (LCD-1166)

- `quantile` / `nanquantile` read `q` as the reference does: a number, or a 0-d or 1-D tensor of the input's dtype and device (LCD-1135)

- Flow Matching and Rectified Flow run the solver the config names. With `steps=N` a misspelt or differently-cased `solver` (`"rk44"`, `"RK4"`), and every implicit and Adams method, sampled with Euler without a word; Rectified Flow ignored `solver` altogether. Default configs give the same samples bit for bit (LCD-1168)

- classify every benchmark metric; gate decode timings

- `histogramdd`, `histogram`, `histogram2d` and `histc` place a sample that lies on a bin edge as the reference does. Uniform edges are rounded once each, the lower half counted up from the low end and the upper half down from the high end; `histc` computes `(v - min) * bins / (max - min)` in the input's dtype. `histogramdd([[0.1, 0.2], [0.4, 0.8], [0.9, 0.5]], bins=[2, 2])` counted 0.5 in the lower bin. `histogram` also counts exactly past 2**24 samples in one bin, where it stopped at 16777216. Checking the edges costs `histogram2d` about 2x at a million samples (2.8 to 5.3 ms on an M4 Max CPU) (LCD-1133)

- `linspace` rounds every point as the reference does: the lower half counts up from `start`, the upper half down from `end`. `linspace(0, 1, 11, dtype=float64)[6]` is `0.6`, not `0.6000000000000001`. `float16`, `bfloat16` and complex results round after every operation, an integer dtype truncates both ends before the step is taken, and a compiled `linspace` gives the same bits as eager. `logspace` takes its exponents from the same rule. A million points take 0.31 ms instead of 0.14 ms on an M4 Max CPU (LCD-1172)

- `masked_fill` passes the gradient to its value tensor. It read the tensor as a number, so `value.grad` stayed `None` with no error, and `lucid.func.grad` / `jvp` answered zero. `local_response_norm` (`alpha`, `beta`, `k`), `lp_pool` (`norm_type`) and `normalize` (`eps`) differentiate theirs too (LCD-1174)

- `arange` into an integer dtype gives the reference's elements and length: `arange(-3.5, 10.0, 2.5, dtype=int64)` is `[-3, -1, 1, 3, 5, 7, 9]`, not six other values. A float element is `start + i * step` rounded once on both devices and in compiled code; the reference's vector loop differs in last bits that depend on its vector width and thread count, and Lucid does not follow it on purpose. An integer `logspace` whose power passes its dtype saturates, and a 5-D `affine_grid(align_corners=False)` places its centres in the reference's order of operations (LCD-1175)

- A complex `masked_fill` value tensor, complex bounds of `hardtanh_` and `rrelu`, a complex number scattered through an empty index, and `softplus` on a bool tensor answer or refuse as the reference does (LCD-1174)

- The type stub of the engine names every class at the path the built engine has it. `engine.compile` and `engine.coreml` classes are real types to a type checker, and `inspect.signature` and `typing.get_type_hints` work across `lucid.compile` and `lucid.coreml` (LCD-1186).

- `kl_divergence` between two close Beta, Dirichlet or Gamma laws keeps its digits at large parameters, in float32 and float64, with accurate gradients. It could be off by more than its own size, and even negative (LCD-1051).

- `F.pad` with `mode="reflect"` or `"replicate"` takes a complex tensor that requires a gradient, on the CPU and Metal (LCD-1188).

- `lucid.erfc` in float64 is accurate to a few ulp over its whole range, and `special.erfcx` below 2 with it. It was off by up to about 25,000 ulp just below 3 (LCD-1032).

- The window functions (`lucid.signal.windows`, `lucid.*_window`) compute in float64 and round once, so each sample is within 0.5 ulp of the exact value. Samples can differ from earlier releases in the last bits (LCD-1177).

- Global response normalisation of a very small input (around 1e-20 with a tiny `eps`) no longer answers half the value and a NaN gradient on Metal, eager or compiled (LCD-1179).

- `scatter_reduce` with `amax`, `amin` or `prod` takes an int64 tensor on Metal and matches the CPU (LCD-1185).

- `F.pad` on the CPU takes a complex tensor with a nonzero `value`, and keeps the sign of `value=-0.0`, as Metal does (LCD-1127).

- An op refused inside a trace after it recorded itself, such as one that saves an inference tensor for backward, no longer leaves its node in the trace (LCD-1134).

- `elu`, `selu` and `celu` keep small negative inputs, eager and compiled; `elu(-1e-8)` answered 0. The second derivative of `softplus` and `logsigmoid` is no longer 0 where the sigmoid had rounded to 1, from 17 on in float32. Compiled `softplus`, `logsigmoid` and `mish` no longer answer 0 or infinity at arguments where eager is finite and nonzero (LCD-1031).

- `kl_divergence` between distant Beta or Dirichlet laws keeps its digits when the first law's total is large, and is never negative. In float32, `KL(Beta(1355809.49, 1752978.19) || Beta(1.2698, 1.9444))` was 5.375 for 6.4976. The Gamma KL of a large first shape against a small second one is in range too (LCD-1190).

- `help()` shows the documentation of every public function and `Tensor` method. 171 functions, `sum` among them, and 120 methods had an empty `__doc__` at run time. Runtime text and type stubs are now one text. Several statements in it were wrong and are corrected: `repeat` repeats elements, `kthvalue` returns values and indices, and many examples showed output that did not match (LCD-1187).

- `trapezoid` of zero samples keeps an integer `y`'s dtype. `trapezoid` and `cumulative_trapezoid` check the dimension and the bool dtypes in the reference's order (LCD-1184).

- `lucid.tensor` of a very large Python int with a floating or bool dtype answers, or raises `OverflowError`, where it leaked `struct.error` (LCD-1184).

- On Metal, a one-element complex tensor made from a scalar (`full`, `full_like`, `where`, `masked_fill`, a `keepdim` reduction) answered its real part from `.imag`. `abs`, `angle` and their gradients followed it, and `t.imag.fill_(v)` or `t.imag = v` overwrote the real part (LCD-1199).

- A NaN scalar bound makes `clamp`, `clip`, `clamp_min`, `clamp_max`, `hardtanh` and `clip_grad_value_` answer NaN on the CPU, in a compiled program and in a Core ML export, as on Metal. They ignored the bound. `hardshrink` with a NaN threshold keeps every element instead of zeroing it (LCD-1192).

- Complex `exp2`, `expm1`, `log10`, `log1p` and `sinc` answer the reference's values and gradients at signed zeros, infinities and NaN. The gradients of complex `asinh`, `acosh` and `atanh` follow the reference's formula there, except where that formula reads the wrong side of a branch cut, cancels or overflows (LCD-1167).

- Eager Metal `softplus`, `logsigmoid` and `mish` lost up to 40% of a result near 1e-7. They are now within 4 ulp, gradients included, and correctly rounded in float16 and bfloat16. The pass forward and back through `mish` takes about 1.7x as long, 0.42 ms for 1e6 float32 elements on an M4 Max (LCD-1196).

- `gelu(approximate="tanh")` keeps its negative tail: `gelu(-5)` is -2.29e-7, not -0. `logaddexp2` keeps its digits when one operand is far below the other, where it was up to 16 ulp off (LCD-1196).

- `binary_cross_entropy_with_logits` no longer answers a zero loss and a zero gradient for a target of 0 at a large negative logit; at -30 the loss is 9.4e-14. Forward and backward take 1.3x (CPU) to 1.7x (Metal) as long (LCD-1196).

- A compiled `tanh` keeps small inputs: `tanh(1e-9)` was 0 and `tanh(1e-7)` 40% off. It also keeps the sign of -0, is NaN for NaN, and is exactly 1 where it saturates, so the compiled gradient there is 0. Compiled `tanhshrink`, and the gradients of compiled `mish` and tanh-approximate `gelu`, are right for the same reason (LCD-1191).

- A compiled `nn.LSTM` lost small states, up to 1% at inputs of 1e-2 and everything at 1e-9. It now answers exactly as eager does, because it runs eagerly (LCD-1195).

- `linalg.solve` casts both operands under autocast, `lu_solve(adjoint=True)` returns float32 there, and `linalg.eigh` and `eigvalsh` answer an empty bool or integer batch (LCD-1180).

- `mypy --strict` accepts a complex `alpha`, `beta`, `value`, fill value or number operand where the call runs on a complex tensor. `lucid.rsub` is not covered yet. (LCD-1081)

- The gradient of `log_prob` with respect to a concentration of Gamma, InverseGamma, Chi2, Beta and Dirichlet keeps its digits below 10 (up to 59 eps before, 9 after, for concentrations in [1, 10)). Values are unchanged bit for bit. Beta and Dirichlet forward plus backward on the CPU is about 12% slower. (LCD-1054)

- `kl_divergence` between Beta, Dirichlet, Gamma, Chi2 and InverseGamma laws no longer returns NaN, in value or slope, for parameters at the edges of the dtype: a subnormal parameter (which the GPU reads as 0), a mean that underflows, a value that overflows. The answer is the finite value or the signed infinity. (LCD-1194)

- `kl_divergence(Beta(...), Beta(...))` and the Dirichlet one returned a negative number (-62.7 for 1e27) when one concentration was tiny beside a huge one. (LCD-1194)

- A small Beta / Dirichlet divergence between laws of small total keeps its digits (worst float64 case on a grid of totals 0.1 to 100: 3.2e5 eps before, 619 after). (LCD-1194)

- `F.normalize` and `F.cosine_similarity` of an all-zero float16 vector answer 0 on both devices, as in float32; Metal answered `nan`. (LCD-1205)

- GPT and GPT-2 classifiers with `pad_token_id` and no attention mask pool the last non-pad token, not the last position. (LCD-1204)

- float16 no longer returns NaN or inf from `nn.VectorQuantizer` perplexity, the discretized Gaussian likelihood, DIAMOND reward sampling, the diffusion flow path at t=1, and YOLOv4 CIoU. (LCD-1205)

- Fast R-CNN and Mask R-CNN train through an image with no objects. (LCD-1202)

- `nn.functional.cosine_embedding_loss` answers a complex target, as the reference does (LCD-1065).

- `gather`, `take_along_dim` without a dim and the `scatter` family accept an index with no element whatever its dtype (LCD-1100).

- `erf` and the exact GELU on Metal were up to 13 ulp off for 0.93 < |x| < 1.5. They are now within about 1 ulp (LCD-1198).

- `mish`'s derivative on the CPU, and under `create_graph`, was up to 11 ulp off near x = 9 (LCD-1198).

- the compiled tanh GELU lost most of its digits for negative inputs (3e4 ulp at x = -3); compiled `mish` gradients were up to 16 ulp off. A compiled recurrent step with either also trains about 2.4x faster on an M1 Pro (LCD-1198).

- `lucid.peft`'s PEANuT `gelu_fast` activation cancelled for negative inputs; it now calls the GELU op (LCD-1198).

- float32 `erfc` and its gradient are accurate to about 6 units in the last place (120 before), and half dtypes round the float32 answer once. On an M4 Max the forward pass is about 1.2x slower and forward plus backward about 1.4x. (LCD-1209)

- `digamma` is within a few epsilons of `max(|psi|, 1)` on the positive line in float64 (25 before, near 0.6) and float32; float64 trigamma likewise (16 before). (LCD-1208)

- `Beta` / `Dirichlet` log densities no longer answer NaN when a concentration's share of the total underflows, and a KL gradient no longer answers NaN where trigamma overflows. (LCD-1209)

- A compiled training step gives eager's gradient for `asinh`, `acosh` and `atanh` at NaN, at the poles, at infinity and outside the domain, where it gave 0 or NaN. The slope of `acosh` at -1 is `+inf`, as in the reference (it was `-inf`), and its second derivative at -1 and 1 is `-inf` and `+inf` (it was NaN) (LCD-1197).

- A compiled training step gives eager's gradient for `i0`, `special.entr`, `special.erfcx`, `special.ndtri`, `special.bessel_y0` / `bessel_y1` and the `modified_bessel_k0` / `k1` family at NaN, infinities, poles and outside the domain, where it gave 0 or NaN. A compiled `i0` step takes about 1.8 times as long (LCD-1211).

- An infinite or NaN gradient arriving where a function is flat gives 0, as in the reference, instead of NaN: `relu6`, `hardsigmoid`, `hardswish`, `hardtanh`, `clamp`, `maximum`, `minimum`, `max()` / `min()` over every element, `trace`, `diagonal`, `diag_embed`, max pooling, `embedding_bag(mode="max")`, `grid_sample` with zero padding, `huber_loss` and `smooth_l1_loss`, in eager, `create_graph` and compiled steps, and the ignored rows of an unreduced `cross_entropy` / `nll_loss`. A zero gradient there is `+0`. `maximum`, `minimum` and `clamp` cost 1.13-1.18x backward (LCD-1212).

- `huber_loss` and `smooth_l1_loss` pass a NaN input on as a NaN gradient, where they gave a finite one (LCD-1212).

- The `cdf` of `Gamma`, `InverseGamma`, `Kumaraswamy`, `LogNormal` and `Pareto` has slope 0 below the support when validation is off, where several gave NaN (LCD-1212).

- Attention U-Net 3-D accepts an odd side on every axis; its decoder padded height and width only (LCD-1206).

- A zoo model given an image size it cannot take raises a `ValueError` that names the model, the size and what it accepts, instead of failing inside a convolution, a pooling layer or a concatenation. This covers the CNN classifiers with a smallest side, U-Net and Attention U-Net, YOLO v1 to v3-tiny, Fast R-CNN, the diffusion and flow U-Nets, NCSN, Stable Diffusion, VQ-VAE, Dreamer v1 to v3, PlaNet and DIAMOND. Sizes that worked still work (LCD-1206).

- `nn.functional.prelu` and `nn.PReLU` pass the weight as the input's slope where the input is exactly 0 or NaN; they passed half of it at 0 and `1 + weight` at NaN. An infinite weight beside a positive input no longer gives NaN (LCD-1213).

- `margin_ranking_loss` passes the gradient of a pair that sits exactly on the margin, which it dropped, and none at a NaN input (LCD-1213).

- A compiled training step gives eager's gradient for `lgamma`, `digamma` and `special.polygamma` at their poles, and for the Beta, Gamma and related densities where a share underflows, where it gave 0 or NaN. A compiled `digamma` step on Metal takes about 1.1 times as long; `lgamma`, `polygamma`, Gamma and Beta steps are faster (LCD-1211).

- The gradient of a float16 `digamma` just above -1 is `-inf`, where it was -1.002 (LCD-1211).

- `special.polygamma` of order 2 and above is accurate to about 3 float64 eps on [0.05, 12], where it was 22 to 29 eps off (LCD-1210).

- Score SDE `generate(steps=0)` ran the default number of steps. A `steps` below 1 now raises `ValueError`, as DiT, MeanFlow and TVM do. (LCD-1219)

- Per-class suppression of detections keeps classes apart when a box has negative coordinates; before, such a box could remove one of another class. (LCD-1219)

- guard cancelling sums seen through moves (LCD-1038)

- commit complex cancelling sums per lane (LCD-1038)

- see recomputed terms as the same value (LCD-1038)

- round a half sum where its term cancels (LCD-1038)

- keep softplus and elu wide, number every op's value (LCD-1038)

- keep the p-norm second derivative in range (LCD-1027)

- export an integer ~x as -1 - x (LCD-1254)

- key executables on the determinism flag

- keep a hidden attention key at weight 0 (LCD-1268)

- match an extremum's bound to a half operand (LCD-1268)

### Added

- `lucid-audit --rules` runs the audit of the rule registry (LCD-841).

- `lucid.diffeq.RightHandSide` and `lucid.diffeq.State`, the types of a solver's `f` and `y` (LCD-1262).

- `odeint(options={"host_time": True})` hands `func` the time as a `float`, so that a right-hand side can branch on it without reading the device (LCD-1262).

- `F.conv_transpose1d`, `F.conv_transpose2d` and `F.conv_transpose3d` take int64 operands on CPU and Metal, wrapping at 64 bits. int8, int16 and int32 still raise `NotImplementedError` (LCD-1059).

- `F.conv1d`, `F.conv2d` and `F.conv3d` take int8, int16, int32 and int64 operands on CPU and Metal, wrapping at the operand width. int8, int16 and int32 raise `NotImplementedError` for a dilation above 1. Compiled graphs run integer convolutions eagerly (LCD-1059).

- `F.linear` and `F.bilinear` take int8, int16, int32 and int64 operands on CPU and Metal, wrapping at the operand width. Compiled code runs them eagerly (LCD-1059).

- `lucid.models`: the JiT family (Li and He, arXiv:2511.13720), a plain pixel-space Transformer that predicts the clean image. Nine variants (`jit_base_16/32/64`, `jit_large_16/32`, `jit_huge_16/32`, `jit_giant_16/32`), each with a `_gen` model carrying the velocity-space loss and the Heun or Euler sampler with interval guidance. `pretrained=True` loads the authors' weights for the B, L and H models at 256 and 512 pixels (MIT, hosted under `lucid-dl`); no autoencoder is needed to get images (LCD-1234).

- `postprocess` for MaskFormer and Mask2Former, with semantic, instance and panoptic modes. `MaskClassificationOutput` is the shared output type, and Mask2Former's `forward` now returns the per-query logits in `Mask2FormerOutput` (LCD-1227).

- `lucid.repeat_interleave(repeats)` with one 1-D `int32` or `int64` tensor repeats each index `i` `repeats[i]` times (`[1, 2, 3]` gives `[0, 1, 1, 2, 2, 2]`), with `output_size`, as the reference framework does (LCD-1215).

- `engine.compile.live_executable_count()` answers how many compiled graph executables the process holds. (LCD-1114)

- `multi_margin_loss` and `multilabel_margin_loss` take a 0-d input, one sample of one class. `poisson_nll_loss(full=True)` takes a complex input beside a real target (LCD-1184).

- Documentation for 19 public functions that had none anywhere, among them `softmax`, `abs`, `pow` and `round`. An alias such as `lucid.multiply` shows the text of the op it names (LCD-1187).

- `lucid.linspace` takes complex ends and answers a complex tensor (LCD-1177).

- `sigmoid` and `silu` take complex64 and complex128 (Metal: complex64), with gradients. `sigmoid` stays finite for a large real part of either sign (LCD-1150).

- `lucid.peft` has the reference members it still lacked: `CPTEmbedding.set_updated_tokens`, `get_epsilon`, `get_projection` and `calculate_loss`; `CartridgeEncoder.embedding`; `AdaLoraModel.resize_state_dict_by_rank_pattern`; `subtract_mutated_init` on the LoRA and AdaLoRA tuners; `PolyModel.generate` and `XLoraModel.generate`; and `prepare_inputs_for_generation` on the causal and sequence-to-sequence wrappers (LCD-968).

- `quantile` and `nanquantile` differentiate a `q` tensor that requires grad. Only `"linear"` depends on it; the other rules leave `q.grad` as `None` (LCD-1176).

- `NeuralODEConfig.solver_steps` sets the uniform steps of every solve, training and sampling alike, and `log_prob` / `bits_per_dim` of Flow Matching and Rectified Flow take `steps=`, as `sample` does (LCD-1173)

- `lucid.diffeq.canonical_method(method, *, fixed_step=False)` returns the registered spelling of an ODE method name (case, `_` and `-` ignored) and refuses an unknown one, or an adaptive one with `fixed_step=True`; `odeint` and the other entry points read names through it (LCD-1168)

- expose Tracer.is_constant for a value kept past the call

- compile training-mode batch norm through lucid.compile

- lu_factor emitter; slogdet and det compile (LCD-942)

- record perf ceilings from many hosted runs (LCD-867)

- batched inv and rank-safe det cofactor to 32 (LCD-946)

- scaffold 20 more methods, 5 LoRA option classes (LCD-822)

- time the first run of an executable (LCD-847)

- the DeLoRA tuner, a bounded low-rank update (LCD-823)

- the GraLoRA tuner, block-wise low-rank updates (LCD-823)

- the HiRA tuner, a Hadamard high-rank update (LCD-823)

- the GLoRA tuner, corrections to weight and bias (LCD-823)

- the DEFT tuner, a residual subspace projection (LCD-823)

- the PEANuT tuner, a network that reads the weight (LCD-823)

- Uni-LoRA, every LoRA factor read out of one vector (LCD-824)

- PVeRA, VeRA with a sampled Gaussian latent (LCD-824)

- TinyLoRA, a trained vector beside the frozen SVD (LCD-824)

- Lily, shared low-rank adapters mixed by a router (LCD-824)

- the RoAd tuner, rotating pairs of output features (LCD-825)

- the PSOFT tuner, orthogonal tuning of the principal subspace (LCD-825)

- the OSF tuner, training low singular directions (LCD-825)

- the FRoD tuner, sparse rotation on a shared basis (LCD-825)

- export LoraRuntimeConfig from lucid.peft (LCD-959)

- the BEFT tuner, a trained output bias (LCD-826)

- the Super-Tuning tuner, top-magnitude entries (LCD-826)

- the WaveFT tuner, wavelet-basis update (LCD-826)

- the Cartridge tuner and its four utilities (LCD-826)

- the AdaMSS tuner and its subspace allocation (LCD-828)

- PeftModel's missing reference members, and a gate (LCD-958)

- stackable layers for nine Linear classes (LCD-964)

- config-base reference members (LCD-968)

- file an adapter on a stack as the single-method layout

- tuners declare mixed=True; merge order is a tuner hook

- MixedModel stacks the adapters of several methods

- PeftMixedModel and get_peft_model(mixed=True) (LCD-966)

- config readers dispatch, from_pretrained checks (LCD-968)

- tuner-base inject_adapter and get_model_config (LCD-968)

- Arrow routing and create_arrow_model (LCD-983)

- Actor can read the released bounded-normal head (LCD-950)

- opt-in fan-in truncated-normal dense init (LCD-993)

- scaled p_norm emitter and VJP, range-safe norm (LCD-955)

- audit every perf ceiling, refuse blind lowering (LCD-947)

- bind the executable byte estimate and cap (LCD-1008)

- compiled quasi-norm p_norm emitter and VJP (LCD-1015)

- route a Metal quasi-norm trace to the p_norm node (LCD-1015)

- refuse bool where the reference CPU refuses it (LCD-1013)

- schema-declared bool refusal in SchemaGuard (LCD-1020)

- inspect physical operations during Metal lowering (LCD-1043)

- OpSchema declares integer refusals, one guard enforces

- refuse a GPU result whose bytes disagree with its shape

- `outer`, `ger`, `addr`, `matmul`, `mm`, `bmm`, `mv`, `addmm`, `baddbmm`, `einsum`, `cov` and `corrcoef` run on complex tensors on the CPU, through Accelerate's complex GEMM (LCD-1070).

- On the CPU, these run on complex tensors and no longer raise `NotImplementedError` (LCD-1070):
  - `pow` with complex operands, and its gradient;
  - `log` of a complex tensor;
  - `masked_fill` on a complex tensor;
  - `where` on complex128;
  - the gradients of `where` and `masked_fill`;
  - `inner` and `tensordot` on complex128.

- `linalg.solve_triangular` accepts complex64 and complex128 on both devices, with the conjugate-transpose gradients (LCD-1070).

- `generate()` of the decoder-only models (GPT, GPT-2) takes `attention_mask`, keyword-only and shaped like `input_ids`, of any dtype: a value above 0.5 is a real token, as `forward` reads a mask. A left-padded batch of unequal prompts now decodes each row as that prompt would alone. The mask grows one kept column per generated token, and rows are positioned by `cumsum(mask) - 1` with masked slots at 0, as the reference does. Refused: a mask on a model whose `forward` takes none (`TypeError`), a mask of the wrong shape or device (`ValueError`), and a mask with `cache_implementation="compiled"` (`NotImplementedError`) (LCD-1110).
- `GPTModel`, `GPTLMHeadModel`, `GPT2Model` and `GPT2LMHeadModel` `forward` take `position_ids` (keyword-only), as the reference's do (LCD-1110).
- `T5ForSeq2SeqLM.generate` and `TransformerForSeq2SeqLM.generate` take `max_new_tokens`, counting the tokens after the start token. It wins over `max_length`, as in decoder-only `generate` (LCD-1110).

- `ModelOutput.get(key, default=None)`, with `dict.get` semantics: a field that is `None` is not a key (LCD-1111).
- `PretrainedModel.resize_token_embeddings(new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True)` for GPT, GPT-2, BERT, RoFormer, T5 and the Transformer, with the reference's signature: keeps the rows the table has, re-binds a tied head and fits its vocabulary-sized bias (new entries zero), resizes an untied head, updates `config.vocab_size`, and returns the new `nn.Embedding`. `new_num_tokens=None` keeps the size; `pad_to_multiple_of` rounds it up (a non-positive-int raises `ValueError`). With `mean_resizing=True` each new row, and each new entry of an untied head's own bias, is drawn from a normal fitted to the old ones (mean, covariance scaled by 1e-9, or just the mean where it is not positive definite; bias: mean and standard deviation); `False` uses the family's own initialiser. The draw follows `lucid.manual_seed` (LCD-1111).
- `PretrainedModel.get_output_embeddings()`: the `Linear` that scores the vocabulary (`lm_head`, BERT's `cls.predictions.decoder`), or `None` (LCD-1111).
- `from_pretrained(name_or_path, *, strict=True, ignore_mismatched_sizes=False, **config_overrides)` on `PretrainedModel` and every `AutoModelFor*` class: keywords change config fields (only fields: an unknown one raises `TypeError`); `ignore_mismatched_sizes=True` keeps a mismatched weight's fresh initialisation and a warning names it. A registered name given overrides builds the model at that config and takes the published weights that fit (LCD-1111).

- `CLIPModel` and `CLIPForZeroShotImageClassification` now support `get_input_embeddings()`, `set_input_embeddings()`, and `resize_token_embeddings()`, declaring `_input_embeddings = "textual.token_embedding"` and initializing newly added rows at CLIP's `std=0.02` when `mean_resizing=False`. Callers growing the vocabulary must keep `[EOS]` as the highest token id in each caption because CLIP locates `[EOS]` with `argmax` (LCD-1120).

- **Config domains, second pass (LCD-1132).** Every zoo config now refuses a float field outside its meaning and a special-token id outside the vocabulary, at construction rather than at the first forward or train step. One shared check per class in `lucid.models._utils._common`: `check_probability` (`[0, 1]`: IoU and score thresholds, positive fractions, discounts, EMA rates), `check_open_probability` (`(0, 1)`: `focal_prior_prob`), `check_positive` / `check_non_negative` (eps, ratios, scales, temperatures, weights) and `check_finite` (a location such as a log-normal mean), plus `check_token_ids` for `pad`, `bos`, `eos` and `decoder_start` ids. The float classification of all ~300 float sites is recorded, with a reason per field, in `lucid/test/unit/models/test_models_config_domain_sweep.py`, which probes `nan`, `inf`, `-inf` and the out-of-range values of each class and fails if a float field is added without a class.

- The JEPA family (I-JEPA, V-JEPA), the four YOLO generations and the R-CNN family now share one validator each (`vision/_common/_jepa.py`, `_yolo.py`, `_rcnn.py`), DreamerV1/V2/V3 share `check_imagination_agent`, and the VAE, VQ-VAE and U-Net stride/GroupNorm rules go through `check_sample_tiles` / `check_unet_group_widths`. The inline `%` checks of V-JEPA, V-JEPA2, I-JEPA, V-JEPA2-AC, CLIP, Genie, Stable Diffusion, DreamerV3, VAE, VQ-VAE, RealNVP, NICE, Drifting and RoFormer now go through `check_divisible`; only the messages change.

- `PretrainedModel.resize_token_embeddings(new_num_tokens, pad_to_multiple_of, mean_resizing, **token_ids)` takes the config's special-token id fields (`bos_token_id`, `eos_token_id`, `pad_token_id`; T5 also `decoder_start_token_id`) as keywords, validated together with the new size in one config replace on the model and the trunk inside it. A shrink below a configured id is still refused, with the model untouched, but the refusal now names every stranded id and the keyword that moves it, so a default GPT-2 (`bos = eos = 50256`) can be shrunk with `resize_token_embeddings(n, bos_token_id=..., eos_token_id=...)`. The three reference parameters are unchanged; the id keywords are an addition (the reference's config is mutable and range-checks no ids) (LCD-1151).

- Metal: `lucid.scatter_reduce(..., reduce="prod")` on a complex64 tensor no longer raises "GPU scatter does not yet support complex64". The product runs in a deterministic kernel that folds the updates in index order, so duplicate indices, `include_self` and inf/NaN products match the CPU result and the reference. The other complex scatter modes (`scatter`, `scatter_add`, `index_add`) already answered on Metal; `amax`/`amin` stay refused for complex on every device, as in the reference. (LCD-1138)

- `lucid.lerp`, `Tensor.lerp` and `lerp_` take complex tensors, on CPU and Metal, with a real or complex number as the weight or a complex weight tensor. The form is chosen by the weight's magnitude, and the gradient conjugates the coefficient (LCD-1079).

- `var`, `std`, `var_mean`, `std_mean`, `logaddexp`, `logsumexp`, `logcumsumexp`, and in `nn.functional` `conv1d` to `conv3d`, `conv_transpose1d` to `conv_transpose3d`, `bilinear`, `fold`, `unfold` and `rms_norm` take complex64 and complex128 (Metal: complex64), with gradients (LCD-667).

- `l1_loss`, `mse_loss` with a weight, `smooth_l1_loss` with `beta=0`, `poisson_nll_loss`, `gaussian_nll_loss` with a tensor `var` and the triplet margin losses take a complex pair, as the reference does. A complex `mse_loss` without a weight and `smooth_l1_loss` with `beta > 0` raise `NotImplementedError`, where they raised `TypeError` (LCD-667).

- `nextafter` works on float16 and bfloat16, on CPU and Metal, bit for bit with the reference (LCD-1104).

### Performance

- half-precision attention training now takes float32's time and transient memory for the backward (sequence length 4096, head width 64: 843 to 1686 MB) (LCD-1257).

- `kl_divergence` of Beta, Dirichlet (up to 64 components) and Gamma on Metal, in float32, runs one native kernel per call that evaluates only each element's own form; forward + backward of 1e5 elements is 0.4-0.8x the time of the closed form used before the accuracy fixes (it was 2.2-3.9x). `lucid.compile`, `create_graph` backwards and more than 64 components keep the plain-op form (LCD-1050).

- `kl_divergence` of `Beta`, `Dirichlet` and `Gamma` on the CPU (eager, float32 and float64) runs in engine kernels that compute only each element's own branch. It had become 1.7x to 4.7x slower when the KL was made accurate (LCD-1051); forward plus backward is now 0.1x to 0.5x of the time it took before that change (1e5 elements, M-series laptop). Values and gradients are those of the plain-op form, which `lucid.compile`, Metal, `create_graph` backward and parameters outside 1e-12..1e12 (Dirichlet, Beta) or 1e-18..1e18 (Gamma), including zero, infinite, NaN and negative ones, still use (LCD-1050).

- `lucid.where` over tensors of one dtype costs about 2 us a call instead of 9 on small CPU inputs (LCD-1228).

- CPU max and average pool backwards run in parallel, and the max pool forward picks the winner of a small window without branching. Values, indices and gradients are bit-identical to before. On an M4 Max, forward plus backward goes from 7.6 to 1.5 ms for a 3x3 average pool and from 3.8 to 1.9 ms for a 3x3 max pool (LCD-1183).

- `max_pool{1,2,3}d` with a dilation or `return_indices=True` runs in one engine kernel instead of a composite of windows. On an M4 Max the forward of a dilated 2-D pool goes from 36.7 to 0.37 ms on Metal and from 35.6 to 1.4 ms on the CPU; with indices the CPU goes from 55.6 to 3.1 ms (LCD-1164).

- CPU max and average pooling use one parallel kernel each for 1, 2 and 3 spatial dimensions: 23.5 to 3.0 ms and 7.4 to 0.63 ms forward for a 3x3 window. `drop_block_mask` finds its blocks with a separable running maximum, so its cost no longer grows with the block area (LCD-1164).

- CPU `F.normalize` over one `dim` and Global Response Normalization run their forward and backward in parallel and vectorised. On an M4 Max, `F.normalize` of a 64x256x28x28 input over its channels takes 0.79 ms instead of 15.4 (backward 2.7 instead of 17.9), and GRN of 32x64x56x56 takes 0.33 ms instead of 3.3 (backward 1.3 instead of 7.1). Results do not depend on the core count. They differ from before by rounding: float32 GRN gradients are closer to the exact value, and `F.normalize` with a non-integer order such as 1.3 is within 2.8 ulp, up from 1.5 (LCD-1153).

- Drop the redundant Python `contiguous` call in `Tensor.copy_` so non-contiguous views pack straight into dense destinations (64 MiB `x.copy_(y.t())` peak rise drops from 64.16 MB to 0.11 MB on Mac Studio, and broadcast `x.copy_(y)` from 128.16 MB to 64.14 MB), while hardening overlapping CPU strided copies, `memmove` self-copies, Metal `SharedStorage` isolation, `write_into_shared` packing, and `assign_from` leaf tracking, and correcting six stale GPU-private engine comments (LCD-1016).
- pool the MAE sets without rank-6 views
- group_norm works at rank 2, not (N, G, C/G, H, W)
- run rank-5+ elementwise ops behind rank<=4 views
- run rank-5+ permute, softmax and matmul at rank<=4
- materialise rank-5+ graph outputs at rank 4
- rank-5+ attention, wide-consumer guard (LCD-923, 925)
- norm and pool3d emitters follow rank-canon (LCD-927)
- rank short sort axes, not MPSGraph argSort (LCD-926)

- rank-canon data movement and rank-5 feeds (LCD-928)

- lstsq solves a full-rank matrix by QR (LCD-941)

- skip cdist's scale on in-range CPU magnitudes (LCD-952)

- sweep a leading-axis p-norm by rows (LCD-1003)

- fast CPU p-norm for p = 1/2 and flat slices (LCD-1009)

- upload into an MLX-owned buffer, pack in place (LCD-1012)

- the bool pow check costs one dtype read (LCD-1020)

- pow unwraps the base only for the in-place check (LCD-1020)

- dispatch real log1p through native vector kernels (LCD-1034)

- cut the gamma-family densities' cost (LCD-1050)

- saddle pmf reads S(n) from the series (LCD-1050)

- one Lanczos sum, exact lgamma zeros, cheaper digamma

- gamma family reads the positive-domain lgamma

- The dtype refusals of `gather`, `take`, `take_along_dim`, `complex`, `heaviside`, `polar` and the other ops that check an operand's dtype read a new engine property, `TensorImpl.dtype_code` (a plain int, about 0.07 µs per read), instead of the enum `dtype.value` (about 0.29 µs, because each read builds an enum object). This wins back the per-call cost of the LCD-1075 refusals: gather -0.27 µs, take -0.30 µs, complex -0.50 µs on the same engine. Engine ABI 60 (LCD-1099).

- `~OpScope` no longer reads a thread-local on every op when no tracer is open: the LCD-1045 exit hook is gated on a process-wide count of threads that have one installed, and the thread-local read is kept out of line. The untraced destructor is `adrp / ldr / cbnz` again, with no call into the TLV thunk (LCD-1125).

- **CPU BatchNorm forward runs its channels in parallel.** The per-channel loop is unchanged, so outputs are identical (LCD-1140).

- **CPU BatchNorm / GroupNorm backward 5-7x faster (LCD-1140).** The CPU backward was one serial scalar loop per channel with the grad-mask tests inside the element loop. It is now two vDSP reductions and one elementwise pass per plane, spread over channels (BatchNorm) or (sample, group) units (GroupNorm) with `parallel_for`. Results are bit-for-bit the same at any core count; f32 differs from the old kernel by a few ulp (the sums are float vDSP blocks added in double instead of one double accumulator). Kernel-only on an M1 Pro, f32 backward: `[32, 64, 56, 56]` 7.8 -> 1.15 ms, `[16, 64, 112, 112]` 14.4 -> 1.9 ms, `[16, 512, 7, 7]` 0.455 -> 0.08 ms. On the Mac Studio, Python-level forward+backward is 3.1-4.4x faster and at or below the reference's time (`[16, 512, 7, 7]` 0.54 -> 0.17 ms vs 0.23 ms).

- **Metal convolution weight gradient and overlapping max/avg-pool backward (LCD-1141).** MLX's own weight gradient is a convolution of the input with the output gradient whose "kernel" is the whole output map, so its implicit GEMM reduces `batch * prod(out)` values into a tiny `Cout * Cin * prod(K)` result: a few threadgroups each running one very long serial loop (the ResNet stem was 11.4 ms against the reference's 2.3, a 3x3 body layer 2.8 against 0.76, a 1x1 stride-2 projection 0.91 against 0.24). For a one-group convolution `gpu_conv_weight_grad` now writes the same sum as one matrix product over an im2col view of the padded input (`dW = gᵀ · patch`, any stride, padding and dilation, 1-3 spatial dimensions), which Metal's matmul splits along the reduction, wherever that wins: 1x1 kernels, the 7x7 stem, strided or dilated kernels above 8192 reduced values, and stride-1 kernels whose weight has at most 64k elements. Larger stride-1 weights (128 -> 128 at 28x28, 256 -> 256 at 14x14), grouped convolutions and conv-transpose keep MLX's convolution, which is faster there. The im2col matrix is built a slice of the batch at a time (at most 256 MiB each, summed in float32 for half inputs). Max and average pooling backward with overlapping, padded or ceil-mode windows no longer scatter with `scatter_add`: a Metal gather kernel (one thread per input element, deterministic) sums the gradient of every window that covers it, routing a max pool by the saved argmax so ties go where the forward put them. Kernel-level, MLX-only microbenchmarks on an M1 Pro (fp32, best of 9): stem weight gradient 18.4 -> 4.8 ms, `[8, 8, 32, 32]` dilated 3x3 17.1 -> 4.0 ms, 1x1 stride 2 1.7 -> 0.5 ms, stem max-pool backward at `[16, 64, 112, 112]` 4.6 -> 1.2 ms. Mac Studio (M4 Max): the ResNet-18 Metal training step (B16, 224, SGD) went from 68.0 to 49.6 ms, 2.15x -> 1.58x the reference's time on the same machine (the per-layer cells of `tools/bench_conv_pool_metal.py` do not force the lazy graph yet, LCD-1148).

- **CPU reductions run on every core (LCD-1142).** `sum`, `mean`, `prod`, `amax`, `amin`, `var` and `argmax` / `argmin` (and so `max(dim)` / `min(dim)`) on the CPU were single-threaded, so a 16M-element `sum` moved about 100 GB/s where the reference moved 250, and `argmax(dim=0)` of `[4096, 4096]` took 70 ms against the reference's 14. On the Mac Studio, `sum`/`mean` now run at 1.08–1.10x the reference (was 2.4x), `sum(dim=0)` at 0.67x, and `argmax(dim=0)` of `[4096, 4096]` takes 0.48 ms. Reductions of about half a million elements or more now hand fixed-size tiles and blocks to `parallel_for`. The result is the same at any core count: a strided axis is folded in row order inside each task's tile of output columns (the same bits as the serial loop), and a contiguous row longer than 2^18 elements is summed in fixed 2^18-element blocks joined first to last in a double, a function of the row length alone. Rows of 2^18 elements or fewer and every strided reduction are bit-for-bit what they were; a longer row differs from the old single `vDSP_sve` pass by a few ulp and is no less accurate, because the block sums are joined in double.

- **`argmax` / `argmin` along a strided axis sweep whole rows.** Instead of walking one element per cache line, the kernel keeps a running best value and index per output column and updates them with a vector compare and select, in parallel over the outer extent. Ties still name the first index, and a NaN still wins with the first NaN's index. A contiguous float row now finds its extreme with the vector reduction and locates it with a vectorised scan.

- **CPU `int64` `sum` / `amax` / `amin` and `var` over adjacent axes are parallel too.** `int64` sums still wrap exactly. `var` keeps its double accumulators and two-pass (mean, then squared deviations) definition, now widened on the NEON units instead of one element at a time.

- parallel int64 reductions and a fast adjacent-axis variance

- `_C.engine` CPU norm kernels (`backend/cpu/Norm.cpp`): move the frozen-BatchNorm (eval) forward and backward, the GroupNorm forward and the BatchNorm training forward off serial scalar loops onto the vDSP plane reductions, parallel `cpu::parallel_for` cells and vectorised affine passes that the BatchNorm and GroupNorm backward gained in LCD-1140. A BatchNorm channel's work is now cut into blocks of the batch (a 64-channel tile for `[N, C]`, so BatchNorm1d no longer pays one vDSP call per element), and the blocks are folded in a fixed order, so a layer with three channels (the stem) uses every core and every result is bitwise identical for any core count and independent of how many other channels share the layer. The forward's mean and variance are a corrected two-pass (a rough mean, then the exact correction about it), so a float32 mean at 100 is rounded once instead of losing a step or more to float block sums; GroupNorm keeps its double-accurate statistics. On a loaded M1 Pro the eval backward at `[32, 64, 56, 56]` fell from 7.4 to under 1 ms, the GroupNorm forward from 12.5 to under 1 ms and the `[4096, 256]` BatchNorm forward and backward from 4.8 and 3.0 to 0.3 ms (Python-level before, kernel-only after; Studio figures pending) (LCD-1145).

- Metal `max_pool1d/2d/3d` and `avg_pool1d/2d/3d` forward is one kernel per op instead of a materialised `as_strided` window tensor reduced by MLX (and, for max, a nine-slice `where` chain over it to find each winner's index). The ResNet-18 stem max pool forward (`[16, 64, 112, 112]`, 3x3 stride 2 pad 1) was 11.0 ms on the Mac Studio against the reference's 0.34 ms, and the 2x2 tiling pool 2.8 ms against 0.35; they are now 0.52 ms and 0.44 ms (at the reference), the stem avg pool 0.88 → 0.38 ms, and a ResNet-18 batch-16 training step 50.1 → 39.0 ms (1.58× → 1.25× the reference, Mac Studio M4 Max, load 3.5) (LCD-1161). Values are bit-identical (a maximum is one of the inputs), ties still go to the first maximum in row-major window order, a NaN still beats every number and the first NaN wins, padding is skipped, and `ceil_mode`, `count_include_pad` and half-precision accumulation (float32 window sums) are unchanged. Empty tensors, windows of more than 256 elements and dtypes other than float16/bfloat16/float32 (max also int8..int64) keep the previous formulation.

- `roi_align` (Fast / Faster / Mask R-CNN) no longer keeps a graph per box: it is one autograd node. Forward and backward of 200 boxes on 256 channels peak at 0.22 GB instead of 3.25 GB on the CPU (0.31 GB instead of 3.26 GB on Metal); on an idle M4 Max forward plus backward is 1.45x as fast on Metal and 1.05x on the CPU. Values are unchanged; feature gradients differ only by summation order (LCD-1203).

- Mask R-CNN training runs the mask head on the positive RoIs only. Loss and gradients are unchanged; with `targets`, the rows of `pred_masks` for background RoIs are now zero. One 64x64 training step peaks at 0.24 GB instead of about 6 GB (LCD-1203).

- Pickling or saving a Metal tensor makes one host copy instead of two. (LCD-1016)

- `lucid.erfc` runs as one native kernel per device, for the value and the first gradient, where it ran about 35 engine operations. It is within 5.5 units in the last place in float32 and 3.6 in float64, a little tighter than before, so the last bits of a result can change. Compiled traces and second derivatives use the plain form as before. (LCD-1209)

- rank pass covers detach, sorts and unbind (LCD-920)

### Tooling

- The commit gate checks nine more rules: H2, H8, H9, S7, S8, S9, strict `xfail` pins, out-of-scope names, and the docs site's wording. H6 also sees the other GPU vendor's name inside an identifier. Sites that predate a check are dated exemptions, and one that no longer matches anything fails. H2 has none left: every engine import is bound as `_C_{name}` (LCD-841).
- The phase gate's `core:rest` job spends much less time in two test files. Tests that collect garbage in loops freeze the heap that predates their module, and each rules-audit control mutation runs only the test it names. The job's limit is 80 minutes, up from 60 (LCD-1178).

- `tools/bench_vs_ref.py`: a Lucid-versus-reference benchmark for the performance gates (`python -m tools.bench_vs_ref`). It times four model workloads (ResNet-18 train step, GPT-2-small-shape train step, ViT-B/16 inference, a small GPT) and the conv2d, batch_norm, matmul, scaled-dot-product attention, layer_norm, softmax, reduction and strided-argmax micro workloads on `cpu` and `metal`, each framework in a fresh process, three rounds alternating who goes first, reporting the median of the round medians with the machine load. The table is sorted by ratio with cells over 1.5x flagged; `--json` saves a run and `--compare BASELINE` exits non-zero when a cell got more than `--threshold` worse (judged by ratio, so the reference's own drift cancels). Without the reference installed it prints Lucid's times alone and exits 0 (LCD-1143).
- Guards for the trace-node unwind: Python tests for the three `quantized_matmul` refusals and two real nested-scope refusals (`einsum`, one erasing the refused node from the middle of the vector), a source scan that pins every raw `on_op_enter` caller, and gtest cases for `PendingNode` / `OpScopeFull` (refusal, nested, mid-vector erase, mint during another exception's unwind). Adds `compile::TracerInstall` (RAII install/restore) for callers that need a tracer without a bare `set_current_tracer` (LCD-1125).
- Extract CI crash-report parsing into `tools/ci_crash_report.py` (with unit tests in `lucid/test/unit/test_ci_crash_report.py`) and wire it into `phase-gate` in `.github/workflows/ci.yml`: always print hex `imageOffset` alongside symbol names, print the main thread's top 15 frames when a non-main thread faults, and upload every `.ips` written during the job as a 7-day CI artifact on failure (LCD-1022).
- record that 1055fa3b9 moves no binary interface

- The footprint tests in `test_cache_memory.py` no longer fail about half the time on a loaded machine. The cache did evict; Metal returned the memory of the released executables 2–13 s later, after the tests' fixed 3 s sleep. They now wait until the release the assertion needs has arrived, against the lowest footprint seen, with the threshold unchanged and larger graphs (LCD-1112).
- The zoo's accept-side config guard (`test_the_zoo_matrix_shrunken_config_is_not_refused`) replays the compile-matrix shrink over every registered default in every domain, not only vision (LCD-1113).

### Changed

- **Behaviour change:** detection models in float16 or bfloat16 return `pred_boxes`, `proposals` and postprocessed `boxes` in float32 (LCD-1264).

- **Behaviour change:** `extended_attention_mask` returns `-inf` at masked positions, not `-1e4`, and a row whose mask keeps nothing attends as if it had no mask. A float mask counts as "keep" above 0.5 (LCD-1251).

- **Behaviour change:** resizing the vocabulary raises `NotImplementedError`, before anything changes, when the output head is quantized or held by an adapter that cannot follow (DoRA, a merged adapter, other tuners). It used to leave the head at its old width (LCD-1255).

- **Behaviour change:** JiT, DIAMOND, Rectified Flow and Score-SDE solve their ODEs with `lucid.diffeq`, as Flow Matching and Neural ODE do. JiT's `sampling_method` and `method` take any fixed-step method. Score-SDE's `generate(method="ode", steps=n)` takes `n` steps; it took `n - 1` and raised for `steps=1` (LCD-1262).

- **Behaviour change:** `box_area`, `box_iou` and `generalized_box_iou` return float32 for half-precision boxes, and an int32 area for int8 and int16 boxes; the anchor generators return float32 or wider anchors for half-precision feature maps (LCD-1258).

- **Behaviour change:** across that pair the default `strict=True` accepts an absent or unused head and warns, `AutoModel.from_pretrained` returns the backbone of a task folder, and a checkpoint in which no weight name matches the model raises (LCD-1247).

- **Behaviour change:** `generate` without a `pad_token_id` pads finished rows with the first end token, as the reference does, and warns for a batch without `attention_mask`. GPT-2 rows now end in 50256, not 0 (LCD-1250).

- **Behaviour change:** `generate` raises `ValueError` when the prompt already fills `max_length`, and refuses an end, pad or start token id that is not an integer inside the vocabulary (LCD-1252).

- **Behaviour change:** `lucid.coreml.export` refuses an int16 power with a tensor exponent, because `predict` could hang on some GPUs, and an int8 or int16 `dot` that is too long to sum exactly (LCD-1248).

- **Behaviour change:** `addcmul`, `addcdiv` and `addr` multiply the scalar into the first factor first, as the reference does. The last bit of many results changes, and results near the end of the range overflow where the reference overflows (LCD-1102).

- **Behaviour change:** `PretrainedModel.from_pretrained` prefers an existing directory over a registered model name, as the `AutoModelFor*` classes do. A missing directory is reported as such (LCD-1245).

- **Behaviour change:** loading a `config.json` that holds none of the config's fields raises. It used to build the default config (LCD-1243).

- **Behaviour change:** the YOLOv2 training loss follows `yolov2.cfg`: every term is summed and divided by the batch size only, object confidence weighs 5, classes use softmax cross-entropy, and the last of several objects on one predictor is its target. `YOLOV2Config.lambda_coord` and `lambda_noobj` default to 1.0. Loss values are far larger than before, so retune the learning rate (LCD-1240).

- **Behaviour change:** the YOLOv3 box loss is half the squared error with darknet's gradient on the box centre, and `lambda_coord` and `lambda_noobj` now apply, with a default of 1.0. A saved YOLOv2 or YOLOv3 config that holds the old 5.0 and 0.5 keeps them and warns when it loads (LCD-1240).

- **Behaviour change:** the YOLOv3 and YOLOv4 training losses are summed over objects and anchors and divided by the batch size only, as darknet does. Loss values and gradients are larger than before, so a learning rate tuned on an earlier release needs another look (LCD-1235).

- **Behaviour change:** `YOLOV4Config.lambda_noobj` defaults to 1.0, as in `yolov4.cfg` (LCD-1235).

- **Behaviour change:** Faster and Mask R-CNN keep 2000 proposals before and after NMS in a training step (training mode with `targets`), set by the new `rpn_pre_nms_top_n_train` and `rpn_post_nms_top_n_train`. If you lowered `rpn_pre_nms_top_n` or `rpn_post_nms_top_n` to make training cheaper, lower the new fields too (LCD-1238).

- **Behaviour change:** `EfficientDetConfig.iou_bg_thresh` defaults to 0.5 (was 0.4), as in the released code, so an anchor with an IoU between 0.4 and 0.5 trains as background (LCD-1239).

- **Behaviour change:** DIAMOND's world model imagines each frame from the action just sampled instead of the one before it, and burns in on all context frames but the last; the last column of `actions` is replaced by the policy's draw (LCD-1230).

- **Behaviour change:** the `mean_flow` base_2, medium_2, large_2 and xlarge_2 presets now set the paper's guidance mix (effective scale 2.0, 2.0, 2.5, 2.5) (LCD-1231).

- **Behaviour change:** MeanFlow no longer guides a sample whose label was dropped, or any sample when `labels` is None (LCD-1231).

- **Behaviour change:** V-JEPA 2-AC freezes its encoder; `trainable_parameters()` returns the predictor alone, and the default LoRA targets leave the encoder out (LCD-1232).

- **Behaviour change:** Flow Matching's diffusion path computes its variance with `expm1` and draws training times up to 1 - 1e-5 (LCD-1233).

- **Behaviour change:** MaskFormer and Mask2Former divide the mask and dice terms by the segments of the whole batch and take one weighted cross-entropy over every query of the batch, on every decoder stage. A batch of one image is unchanged; a batch with unequal segment counts gives a different loss (LCD-1224).

- **Behaviour change:** EfficientDet divides both loss terms by the positive anchors of the whole batch plus one, instead of averaging per-image ratios. A batch of one image is unchanged (LCD-1224).

- **Behaviour change:** YOLOv2 divides the localisation terms by the objects of the whole batch instead of image by image (LCD-1224).

- **Behaviour change:** YOLOv3 and YOLOv3-Tiny no longer divide the objectness term by the batch size a second time, so its weight no longer shrinks as the batch grows. A batch of one image is unchanged (LCD-1224).

- **Behaviour change:** `backward` of the three Dreamer versions adds to the existing gradients instead of replacing them. Call `zero_grad` between optimiser steps (LCD-1226).

- **Behaviour change:** the EfficientDet box term is divided by four times the positive count, as the reference does, so it is a quarter of its former value. A regression target of exactly zero is no longer supervised (LCD-1224).

- **Behaviour change:** the YOLOv4 loss is divided by the number of images. A batch of one is unchanged; larger batches gave a loss and gradient that many times larger, so a learning rate tuned around that needs rescaling (LCD-1224).

- **Behaviour change:** `lucid.linalg.householder_product` of a wide input, more reflectors than columns or mismatched shapes raises `RuntimeError` (`ShapeMismatch`), not `ValueError` (LCD-1214).

- **Behaviour change:** `lucid.nn.functional.prelu` refuses the weight shapes the reference framework refuses (two or more dimensions; more than one slope for a 0-d input; a count other than the number of channels, where a 1-D input has one channel) with `RuntimeError`. A `(1,)` weight beside a 0-d input returns shape `()` (LCD-1214).

- **Behaviour change:** `Poisson`, `Binomial`, `NegativeBinomial` and `Multinomial` built with `validate_args=False` score counts below the support as their formula does (finite, with a finite slope), not `-inf` with a `nan` slope. With validation on such a value is still refused (LCD-1214).

- **Behaviour change:** the order-0 norm (`lucid.linalg.norm(x, ord=0)` and `lucid.linalg.vector_norm(x, ord=0)`, and `pairwise_distance` / `dist` with `p=0`) now has a graph when `x` requires grad, as the reference framework's does: `backward()` runs and leaves `x.grad` at `None` instead of raising (LCD-1215).

- **Behaviour change:** Mask R-CNN read the first image's feature levels for every image in a batch when it re-aligned the masks on the final boxes, so the masks of the second and later images were wrong. Each image now reads its own features (LCD-1220).

- **Behaviour change:** Faster R-CNN and Mask R-CNN clip boxes to `image_sizes` before they remove empty boxes and run NMS. A detection lying in the padding of a batch is now dropped; it used to come back with no area and its score (LCD-1222).

- **Behaviour change:** R-CNN and Fast R-CNN `postprocess` drop boxes without area before NMS, as Faster R-CNN does (LCD-1222).

- `FastRCNNForObjectDetection.postprocess` takes `proposals` as optional and falls back to `output.proposals` (LCD-1222).

- **Behaviour change:** Mask R-CNN pastes masks the way the reference does (a border cell around the mask, the box grown to match and truncated), so the pixels at a mask's edge differ. A box without area gets an empty mask (LCD-1222).

- **Behaviour change:** DiT `generate` visits the timesteps of the paper's respacing, from 999 down to 0, instead of 1000 down to 1 clipped to 999. A single step is taken at 999. More steps than the training schedule are refused (LCD-1223).

- **Behaviour change:** Score SDE's `euler` and `pc` samplers take steps of `1/N`, so the integrated time is 1 at every step count, and return the mean of the last step (LCD-1223).

- **Behaviour change:** `DDIMScheduler.timesteps` and `PNDMScheduler.timesteps` refuse a step count whose first index would fall past the training schedule (1000 with the default `steps_offset=1`, where the largest count is 999). Such a count used to fail later, inside `step` (LCD-1223).

- **Behaviour change:** text generation with top-k or top-p sampling can no longer return a token the filter removed, which a random draw at either end of its range used to do (LCD-1223).

- **Behaviour change:** a text sequence classifier built with `num_labels=1`, and an image classifier built with `num_classes=1`, is now a regression head. Its loss is the mean squared error between the output and one value per sample, taken in the logits' dtype. Before, the loss was softmax cross-entropy over one class, which is always zero, so nothing trained, and a label such as `2.7` raised `IndexError`. Pass one number per sample as `labels`; a binary classifier needs two output units (`num_labels=2`) and class indices. BERT's sequence classifier already did this. Heads with two or more units compute the same loss and gradient as before. (LCD-1216)

- **Behaviour change:** DiT, MeanFlow and TVM drop class labels to the null token only in training mode. A loss computed after `model.eval()` now uses the labels you pass. To get an unconditional loss in eval mode, pass `labels=None`, or the null index `num_classes` for every sample. The random stream of a training step is unchanged; an eval-mode forward no longer draws the dropout numbers, so a seeded eval loss differs from before. (LCD-1217)

- **Behaviour change:** DreamerV2 and DreamerV3 world-model wrappers keep their slow-critic update count in the state dict, as the buffers `slow_target_updates` and `slow_critic_updates`. A checkpoint saved before this change still loads, with `strict=True` too, and counts as already updated: the first update follows the restored slow critic and no longer copies the live head over it. A checkpoint saved by this version has a key that older releases do not know; load it there with `strict=False`. (LCD-1218)

- **Behaviour change:** YOLOv1 and YOLOv2 `postprocess` takes `image_sizes=[(height, width), ...]`, one per image and required, as YOLOv3 and YOLOv4 do. The old `image_size` argument is gone: for a batch of equal images write `[(height, width)] * batch`. Boxes are clipped to the image and detections come back best score first. A list whose length is not the batch size raises `ValueError` in all YOLO versions. (LCD-1219)

- **Behaviour change:** EfficientDet's batch norms use `eps=1e-3` and `momentum=0.01`, as the paper trains them, where they used `1e-5` and `0.1`. No pretrained weights are published for EfficientDet. Weights you trained with the old constants will give slightly different outputs in eval mode; to reproduce them, set `eps=1e-5` on each `BatchNorm2d` in `model.modules()`. (LCD-1219)

- **Behaviour change:** `lucid.transpose(x)` and `x.transpose()` raise `TypeError`. Write `x.T` to reverse every axis, or name two: `x.transpose(0, 1)` (LCD-1200).

- **Behaviour change:** `scatter_reduce` and `scatter_reduce_` require `reduce`; write `reduce="sum"` for the old default. `reduce="mean"` on a bool tensor raises `NotImplementedError`; reduce `x.int()` instead (LCD-1200).

- **Behaviour change:** `tril_indices` and `triu_indices` require `col` (`tril_indices(n, n)` for a square matrix), and `histogramdd` requires `bins` (`bins=10` for the old default) (LCD-1200).

- **Behaviour change:** assigning a list, tuple, range or array by index (`x[0:2] = [1, 2]`) raises `TypeError`; write `x[0:2] = lucid.tensor([1, 2])`. An int8 tensor took `[128, 128]` and wrapped it (LCD-1200).

- **Behaviour change:** a complex or bool `dx` in `trapezoid` / `cumulative_trapezoid` and a complex input to `frexp` raise `RuntimeError`, and a complex `eps` in `pairwise_distance` raises `TypeError` (LCD-1200).

- **Behaviour change:** `polar` of float16 and `linalg.householder_product` of float16 or bfloat16 raise `NotImplementedError` outside autocast; cast with `x.float()` (LCD-1200).

- **Behaviour change:** `arange` raises `RuntimeError` (was `TypeError`) for an argument with an imaginary part, and reads one whose imaginary part is 0 as a float (LCD-1200).

- **Behaviour change:** `multi_margin_loss` and `multilabel_margin_loss` count a hinge only when it compares above 0, as the reference does, so a NaN score adds nothing where the loss was NaN. Check the input with `lucid.isnan` to catch one (LCD-1213).

- **Behaviour change:** `soft_margin_loss` raises `RuntimeError` for a complex target beside a real input (was `NotImplementedError`) (LCD-1213).

- **Behaviour change:** `MaskFormerForSemanticSegmentation` takes `targets` as a list with one `{"labels": (M,), "masks": (M, H, W)}` per image, the format Mask2Former takes, instead of `{"masks": (B, H, W)}`. Convert a class map into one mask per class present; an ignored pixel is a pixel in no mask. Loss and gradients are unchanged (LCD-1206).

- **Behaviour change:** the `VQVAEModel` and `VQVAEForImageGeneration` forward refuses sides that are not a multiple of `2 ** num_downsample_layers`, where `VQVAEModel` returned a reconstruction smaller than its input (LCD-1206).

- **Behaviour change:** `lucid.utils.rollout.rollout` now stores each reward, action and discount with the observation it arrives with, and keeps the final observation: an episode of `n` environment steps has `n + 1` entries, the first with a zero action, reward `0` and discount `1` (`rewards[t]` was the reward of the step taken from `observations[t]`). `Episode.num_steps`, `SequenceReplay` capacity and `steps` count these entries; `max_steps` still counts environment steps. Code that feeds an `Episode` to `DIAMONDForWorldModeling.reward_end_loss` must now pass `actions[:, 1:]` and `rewards[:, 1:]`. (LCD-951)

- **Behaviour change:** DreamerV3 imagination and its replayed-critic term now read `r_{t+1}` and the continuation of `s_{t+1}` for state `s_t`, and weight a state by the continuations up to and including its own arrival, as the released implementation does. A batch in the old alignment must be shifted. (LCD-951)

- **Behaviour change:** every detector (R-CNN, Fast/Faster/Mask R-CNN, YOLO v1–v4, EfficientDet, DETR, Mask2Former, MaskFormer) now raises `ValueError` for a target it used to train on silently: a class id outside its range, a box/label count mismatch, a non-finite, zero-size or inverted box, non-integer labels, a missing key. The message names the image, the value and the valid range. (LCD-1201)

- **Behaviour change:** MaskFormer refuses a class-map id of `num_classes` or above (255 stays the ignore value when `num_classes <= 255`; negative ids stay ignored). (LCD-1201)

- **Behaviour change:** GPT and GPT-2 sequence classifiers raise `ValueError` for a batch of more than one row with neither `attention_mask` nor `config.pad_token_id`. (LCD-1204)

- **Behaviour change:** a Python number that an integer dtype cannot hold is now refused wherever it is written or clamps with (`fill_`, `full`, `full_like`, `new_full`, `tensor`, assignment, `masked_fill`, `where`, `index_fill`, `scatter_`, `fill_diagonal_`, `clamp`, `nn.functional.pad`, `arange`) instead of saturating or wrapping into another number. The refusal is a plain `RuntimeError`, as the reference's: code that caught `OverflowError` or `ValueError` from `tensor`, `full`, assignment or `arange` for such a number (NaN and infinity into an integer dtype included) must catch `RuntimeError`. A float32 / float64 destination refuses a finite number past its range the same way, and so do half fills, where they used to store infinity; `where` on a half dtype still stores infinity (LCD-1065).

- **Behaviour change:** `view_as_real` and `imag` of a real tensor raise the dtype error (a `RuntimeError` and a `TypeError`) instead of `NotImplementedError`; `bincount` of a bool, float or complex tensor raises `NotImplementedError` instead of `TypeError`; an orthogonal polynomial with a complex degree raises `NotImplementedError` (LCD-1065).

- **Behaviour change:** `complex` of bfloat16 operands raises the dtype error (a `RuntimeError` and a `TypeError`) instead of answering complex64, and `polar` of bfloat16 likewise outside a CPU autocast; under CPU autocast `polar` runs in float32 and answers complex64 (LCD-1104).

- **Behaviour change:** `dim` is now required, and `None` is refused, for `cumsum`, `cumprod`, `cummax`, `cummin`, `softmax`, `log_softmax`, `logsumexp` (function and `Tensor` method) and `Tensor.cumsum_` / `Tensor.cumprod_`, as in the reference. Code that relied on the old defaults passes `dim=-1` (`cumsum`, `cumprod`, `cummax`, `cummin`, `softmax`, `log_softmax`) or `dim=tuple(range(x.ndim))` (`logsumexp`). (LCD-1193)

- The type stubs state the default each parameter actually has instead of `...`. (LCD-1193)

- **Behaviour change:** `lucid.compile` no longer lowers `nn.LSTM`. A forward pass that uses one runs eagerly as a whole, and the fallback report says why. The LSTM takes 1.0-2.0x as long as the old lowering did, and the other layers of that forward pass lose compilation too. Training steps already ran eagerly (LCD-1195).

- **Behaviour change:** the `linalg` factorisations, `solve`, `inv`, `det` and their variants refuse a bool operand with `RuntimeError`, where several raised `NotImplementedError`. `isin` refuses complex operands (LCD-1116, LCD-1071).

- **Behaviour change:** `linalg.matrix_rank` and `cond` raise a `RuntimeError` that is also a `ValueError` for a shape or order they cannot take. An out-of-range pivot in `lu_solve`, `lu_unpack` and `ldl_solve` raises a `RuntimeError` that is also the class raised before (LCD-1180).

- **Behaviour change:** `hardtanh` of an integer tensor refuses a NaN, infinite or larger-than-int64 bound, and `softshrink` refuses a NaN or infinite `lambd`, both with `ValueError` (LCD-1192).

- Compiled complex `log10` runs eagerly, and compiled complex `exp2` is lowered instead of falling back (LCD-1167).

- **Behaviour change:** a Python int outside int64 assigned into a tensor (`x[0] = 2**63`), or given to an integer `lucid.tensor` or `full`, raises `ValueError`. It raised `OverflowError` or was stored as another number (LCD-1184).

- **Behaviour change:** a complex operand given to a loss or a real-variable special function with no complex kernel raises `NotImplementedError` instead of `TypeError` (LCD-1184).

- **Behaviour change:** `atan2` of a complex operand raises `NotImplementedError`, as in the reference. It returned meaningless values (LCD-1182).

- **Behaviour change:** `kl_divergence` of a Dirichlet of event size 1 against one of size K reads it as K equal components. It answered a negative KL, as the reference does (LCD-1051).

- `exp` of a complex64 tensor compiles, with eager Metal's values, instead of falling back to eager (LCD-1182).

- `kl_divergence` of Beta, Dirichlet and Gamma laws costs about 1.7 to 2.6 times as much per call in float32, and up to 4.7 times in float64 on the CPU, for the accuracy above. Dirichlet laws of mixed float dtypes are computed in the promoted dtype throughout (LCD-1051).

- `logsigmoid` no longer turns linear below -20, so its second derivative there is the true one. The base coordinates of a 2-D `affine_grid` are the exact values rounded once on the CPU, on Metal and compiled (LCD-1031, LCD-1177).

- **Behaviour change:** `isclose` and `allclose` raise `RuntimeError` for a negative or NaN `rtol` or `atol` (LCD-1170).
- **Behaviour change:** a Python int outside `[-2**63, 2**64)` used as a scalar operand, fill value or bound raises `OverflowError`; it was read as a float (LCD-1086).
- **Behaviour change:** `multilabel_soft_margin_loss` refuses a 0-d input. `cross_entropy` raises `IndexError` for one, unless the target is a 0-d integer or bool, and `nll_loss` judges the input's rank before the target's dtype (LCD-1085).
- **Behaviour change:** a complex operand raises `NotImplementedError` in `relu`, `relu6`, `leaky_relu`, `elu`, `celu`, `selu`, `mish`, `hardswish`, `hardsigmoid`, `rrelu`, `prelu`, `gelu`, `softplus`, `softmax`, `log_softmax`, `softmin`, `round`, `floor`, `ceil`, `trunc`, `sign` and `frac`, on both devices, as in the reference. Metal used to answer most of them (LCD-1150).
- **Behaviour change:** `prepare_inputs_for_generation` on a PEFT model whose base has no such method raises `NotImplementedError` instead of `AttributeError` (LCD-968).
- **Behaviour change:** a dilated max pool of an integer 1-D input without `return_indices` is refused, as the plain one is (LCD-1164).
- **Behaviour change:** `linalg.ldl_solve`, `lu_solve` (adjoint path) and `lstsq` refuse a right-hand side of another dtype. Some shapes used to be answered (LCD-1096, LCD-1097).
- **Behaviour change:** `linalg.inv` and `inv_ex` refuse an empty non-square matrix, `multi_dot` refuses operands of more than two dimensions, and `lu_solve` refuses unbatched pivots beside a batched factor on the adjoint path (LCD-1117).
- **Behaviour change:** `full`, `full_like`, `Tensor.new_full`, `arange` and the `base` of `logspace` raise `TypeError` for a tensor that requires grad. They read it as a number and dropped its gradient without a word (LCD-1176).

- **Behaviour change:** out-of-place `masked_fill` and `index_fill` on an integer or bool tensor raise `RuntimeError` for a value that requires grad while autograd records. The in-place forms still answer (LCD-1176).

- **Behaviour change:** `nn.LogSigmoid` refuses bool and integer inputs, as `F.logsigmoid` does; it answered in float32. `F.logsigmoid` names itself in the refusal of a bool tensor (LCD-1176).

- **Behaviour change:** `lerp` of two ends with different dtypes raises `DtypeMismatch` (a `RuntimeError`), as the reference does. An integer end beside a floating one raised `NotImplementedError`; two integer ends still do (LCD-1079).

- **Behaviour change:** a tensor that requires grad raises `TypeError` where an op takes a plain number: activation slopes and thresholds, dropout probabilities, normalisation `eps` / `momentum`, loss margins, `linalg` norm orders and tolerances, `isclose` tolerances, the `histc` range, window shapes, `nn.init` arguments, `pad` values, `quantile`'s `q` and the like. The tensor used to be read as a number and its gradient dropped in silence. One that does not require grad is still read (LCD-1174)

- **Behaviour change:** `masked_fill` refuses a value tensor with dimensions, a value outside the range of the tensor's dtype (a number wrapped or became infinity before; `index_fill` judges a tensor value the same way) and a GPU value for a CPU tensor. `F.hardtanh_` with `min_val > max_val` fills `max_val` instead of raising (LCD-1174)

- **Behaviour change:** `arange` raises for a `step` that points away from `end` (it returned an empty tensor), for an argument its type cannot hold, and for an int64 `step` that truncates to 0 (LCD-1175)

- **Behaviour change:** `linspace` and `logspace` raise `RuntimeError` for an end their dtype cannot hold: a finite number past its range, or inf / NaN for an integer dtype. They returned wrapped or meaningless values, e.g. `linspace(0, 200, 3, dtype=int8)` gave `[0, 100, -56]`. Over an infinite span the last point is NaN instead of `end` (LCD-1172)

- **Behaviour change:** a complex Python scalar handed to an op that stores or compares it follows the reference, on CPU and Metal (LCD-1080).
  - Stored into a tensor (`full`, `full_like`, `new_full`, `masked_fill`, `fill_`, `nn.init.constant_`, `scatter` with a number, `pad_packed_sequence(padding_value=)`, item assignment, and the in-place forms): `0j` is stored as zero, and a value with an imaginary part raises `RuntimeError` on a real tensor (it was a `TypeError`). A complex tensor now takes one in `fill_`, `scatter` and `pad_packed_sequence` too.
  - `index_fill` on a real tensor raises `RuntimeError` for any complex value, `0j` included. `F.pad(value=)` and `pad_sequence(padding_value=)` still raise `TypeError`, now naming the argument.
  - `clamp` / `clip` on a floating tensor, `leaky_relu`, `elu`, `celu`, `softplus`, `hardshrink`, `softshrink` and `threshold` read `0j` as `0.0` and raise `RuntimeError` for `1j`. `clamp` on other dtypes, `clamp_min` and `clamp_max` keep refusing a complex bound with `NotImplementedError`.

- **Behaviour change:** a continuous flow with a fixed-step `solver` (`"euler"`, `"rk4"`, ...) and no step count raises `ValueError`. It used to cross the whole flow in one step, in sampling, likelihood and Neural ODE training. Pass `steps=` to `sample` / `generate` / `reflow_pairs` / `log_prob` / `bits_per_dim` of Flow Matching and Rectified Flow, or set `solver_steps` in `NeuralODEConfig`; a saved Neural ODE `config.json` with a fixed-step solver needs it too. `steps=1` still gives the one-step sample (LCD-1173)

- **Behaviour change:** `histogramdd` and `histogram2d` widen a zero-width range to `(v - 0.5, v + 0.5)` (it was `(v, v + 1)`, and an explicit `lo == hi` was refused), and `density=True` divides by the counted total instead of the number of samples. They accept an empty input, raise `ValueError` for a non-finite or reversed range, and no longer count a NaN sample in the first bin. `histogram2d` edges can differ from before by one unit in the last place (LCD-1133)

- **Behaviour change:** `FlowMatchingConfig`, `NeuralODEConfig` and `RectifiedFlowConfig` refuse an unknown `solver` when they are made. Sampling with `steps=N` runs the solver asked for, so a config that names one of the methods above now samples with it; an adaptive solver other than the default `"dopri5"` raises `ValueError` and lists the fixed-step methods. `"dopri5"` with `steps=N` still means Euler (LCD-1168).

- **Behaviour change:** `quantile` / `nanquantile` (and the Tensor methods) refuse a list or tuple `q` (TypeError), and a `q` tensor with more than one dimension or with another dtype or device than the input (RuntimeError). Write `q=lucid.tensor([0.25, 0.75], dtype=x.dtype)` in place of `q=[0.25, 0.75]` (LCD-1135).

- **Behaviour change:** a generative config refuses a value its network would ignore. DiT, DIAMOND, Drifting, MeanFlow, TVM and Stable Diffusion accept `act_fn` `"silu"` / `"swish"` only; DiT and Stable Diffusion accept `prediction_type="epsilon"` only; `NCSNConfig(backbone="refinenet")` needs `act_fn="elu"`, the activation it has always built. A DDPM, NCSN (`ddpm_unet`), Score SDE or Flow Matching config that names another activation now builds it: weights trained under such a config were trained with SiLU, so load them with `act_fn="silu"`. Every registered factory keeps its parameter names, shapes and dtypes (81 compared) (LCD-1166).

- **Behaviour change:** `NCSNConfig(backbone="refinnet")` used to build the DDPM U-Net (the model reads `if backbone == "refinenet" ... else`); it is refused with `NCSNConfig: backbone must be one of ('ddpm_unet', 'refinenet'), got 'refinnet'`. The same refusal now covers every other mode field below. No registered factory sets a value outside its set, and each factory keeps its `state_dict` keys, shapes, dtypes and parameter count bit for bit (502 factories compared before and after) (LCD-1165).

- **Behaviour change:** a DDPM-family config whose stem width `resnet_groups` does not divide used to build with a silently changed group count on the first norms; it is now refused at config time, for example `DDPMConfig(base_channels=8, channel_mult=(2, 2), resnet_groups=16)` raises `DDPMConfig: base_channels (8) must be divisible by resnet_groups (16)`. Every registered factory of the three families is unchanged (state_dict keys, shapes and dtypes, parameter counts and a seeded CPU forward hash are identical before and after) (LCD-1157).

- `python -m lucid.benchmarks.run_all --suite <name> --save` now merges into `baseline/baseline.json`: it replaces that suite's `<name>/*` entries and keeps every other suite's entries and provenance. `--suite all --save` still writes a fresh file. The file gains a per-suite `suites` stamp (commit, date, machine); the top-level `commit` / `date` / `machine` stay as the most recent save's stamp. A partial save refuses (exit 2, file untouched) when the suite produced no results, produced keys outside `<name>/`, or the existing file is not a baseline (LCD-1159).

- **Behaviour change:** results differ at zero, infinite and NaN elements of a complex tensor raised to 0, 1, 2, 3, -1, -2, 0.5 or -0.5 (CPU and Metal); Metal now agrees with the reference there because the powers -1, -2, ±0.5 are `ComplexDiv.h`'s reciprocal/rsqrt/sqrt (LCD-1137). At a pole the derivative of `x ** -1` follows the reciprocal's (`-inf+nanj` at 0 on the CPU, was `nan+nanj`). Finite elements are unchanged to rounding (LCD-1090).

- `check_token_ids` raises `TokenIdRangeError` (a `ValueError`) naming every id it refuses, instead of only the first (LCD-1151).

- **Behaviour change:** the Python-float values of `eps` / `max` / `min` / `tiny` / `smallest_normal` for those three dtypes change in the 3rd-9th significant digit (at most 2.6e-6 relative). Code that compared them to the old rounded literals, or printed them, sees the new exact numbers. Every value still rounds to the same number in its own dtype, so tensor arithmetic that used them is unchanged. `randint`/`random_` bounds checks for floating dtypes now use the exact largest finite value (the `from=... is out of bounds ... least value is ...` message quotes it) (LCD-1156).

- **Behaviour change:** configs that Rectified Flow or Flow Matching could not build before (GroupNorm raised at construction) are now refused with a `ValueError` naming the width and the group count, from `RectifiedFlowConfig(...)`, `FlowMatchingConfig(...)` and `create_model(..., **overrides)`. Every config that built before still builds, with an identical `state_dict` and forward output (LCD-1147).

- **Behaviour change:** Metal complex64 `sqrt` and `rsqrt` are accurate at finite operands where `|imag| << |real|`: MLX computed the small part as `sqrt((|z| - Re z) / 2)`, which cancels (relative error up to 1.4e-4 on normal samples; now 1.3e-7, as the reference). Metal complex64 `a / b` and `reciprocal` no longer overflow, underflow or lose accuracy when `|b|^2` leaves float32 (operands near 1e+-20 were NaN or off by up to 18%; now within 2e-7 of the reference), because the divisor is scaled by its larger lane before it is squared. A complex quotient by a real-valued divisor `n + 0j` is `a * (1 / n)`, as in the reference, so it can differ from `a / n` by one ulp. Finite quotient and reciprocal results are otherwise unchanged to rounding, and a 16M-element complex64 quotient, reciprocal, sqrt and rsqrt run within 2% of the MLX primitive they replace. `cumprod` of a complex64 Metal tensor with an infinite lane stays NaN where the reference gives `inf+nanj` (still a strict expected failure). (LCD-1137).

- **Behaviour change:** `GPT2Config.bos_token_id` and `eos_token_id` are now range-checked against `vocab_size` like every other text config, so `GPT2Config(vocab_size=32)` (and `create_model("gpt2_small_lm", vocab_size=32)`) raises `ValueError: GPT2Config: bos_token_id must be a token id in [0, 32), got 50256` where it built a model whose ids pointed past its table. The default stays the published `<|endoftext|>` row, 50256, and does not follow `vocab_size`: a config with a smaller vocabulary passes ids inside it, or `None` (`create_model("gpt2_small_lm", vocab_size=32, bos_token_id=None, eos_token_id=None)`). This removes the one named exemption LCD-1132 left (`unchecked_token_ids` stays on `LanguageModelConfig` as an empty mechanism, and the sweep test asserts no config uses it). The 50-odd tests, doctests and benchmark configs that shrink the vocabulary now name their ids; `resize_token_embeddings` of a default GPT-2 below 50257 rows is refused the same way and leaves the model untouched (LCD-1146).

- **Behaviour change:** complex `acosh` on the CPU now answers instead of raising `sqrt: dtype not supported`. Its composite (`log(x + sqrt(x*x - 1))`) lands on the other sheet for `Re z < 0`; LCD-1149 routes the CPU through the principal value, and the two land together. (LCD-1136).

- **Behaviour change:** results of complex `asinh` / `acosh` / `atanh` on the CPU (and `complex128`) change for `Re z < 0`, for large negative `Re z`, on the cuts and at `atanh(±1±0j)` (now `±inf ± 0j` instead of NaN); `asinh(nan ± i·inf)` takes the sign of its infinite real part from the imaginary part, as the reference does, on Metal as well (LCD-1149).

- **Behaviour change:** a config that carries a value outside its class is now a `ValueError` where it used to build (for example `nan` or `inf` in a threshold or epsilon, a negative `layer_norm_eps`, `mlp_ratio=0`, `iou_thresh=1.5`, `focal_prior_prob=1.0`, a `pad_token_id`, `bos_token_id` or `eos_token_id` that is not a row of the embedding table). `check_positive` and `check_non_negative` also refuse `inf` for every caller. Negative `pad_token_id` stays legal for BERT and RoFormer, whose embedding takes it as `padding_idx` counting from the end; `GPT2Config.bos_token_id` / `eos_token_id` were the one named exemption until LCD-1146 range-checked them too. `TransformerConfig` ids index the decoder vocabulary. CLIP's `logit_scale_init` is the temperature and must be positive. `NICEConfig.sample_size` is still derived from `input_dim` (`(1, input_dim)`) and is still a constructor parameter, as in the last release: leaving it out or passing exactly the derived value works, any other value is a `ValueError` (it used to be overwritten without a word), and `dataclasses.replace(cfg, input_dim=n)` / `create_model("nice_mnist", input_dim=n)` re-derive it. `ModelConfig.from_dict` skips derived (`init=False`) fields. `FlowMatchingConfig` refuses a `resnet_groups` that does not divide every stage width. (LCD-1132.) All 502 registered presets still construct and every layer-summary tree is identical to main's.

- **Behaviour change:** `2.5 / a` (and `(1+2j) / a`, `lucid.div(2.5, a)`, `lucid.divide(2.5, a)`, `lucid.true_divide(2.5, a)`) for a complex tensor `a` is `a.reciprocal() * number`, so at a zero divisor it is `nan+nanj`, not `inf+nanj`; `lucid.reciprocal` of a complex CPU tensor now works instead of raising. On the CPU stream a complex product or quotient with an infinite or NaN lane now gives NaN where it gave an infinity (`(inf+infj) * (inf+nanj)` is `nan+nanj`, was `inf+infj`; `(inf+infj) / (0+1j)` is `nan+nanj`, was `inf-infj`), and a complex `cumprod` starts from `1 * x`, so `cumprod([inf+0j])` is `inf+nanj`, as in the reference. Finite operands are unchanged to rounding. The element-wise loops now vectorise, since the libc++ operator's NaN test and recovery branch are gone (LCD-1091).

- **Behaviour change:** a tensor that requires grad and has been written in place by a graph-less source (`copy_` / `fill_` / `zero_` of a constant, the in-place comparison and logical ops) stays a non-leaf tensor with `requires_grad=True` and a `grad_fn`; before, it became a leaf with `requires_grad=False` and a later `backward()` through it raised. `Tensor.fill_`, `Tensor.index_fill_` and `index_fill` raise `RuntimeError` for a value tensor with more than zero dimensions (a one-element 1-d tensor used to be accepted by `fill_`). The engine's `TensorImpl.assign_from` binding raises for a graph-less source written into a tracked tensor (the Python writers never reach that case) (LCD-1130).

- **Behaviour change:** `F.max_pool1d(..., return_indices=True)` (and `F.max_pool1d_with_indices`, `nn.MaxPool1d(return_indices=True)`) with an integer input now answers where it raised `NotImplementedError` (LCD-1066).

- **Behaviour change:** `F.grid_sample` with a complex `input` or `grid`, and `F.affine_grid` with a complex `theta`, now raise instead of answering a real-valued result built from the real part (LCD-1066).

- **Behaviour change:** `lucid.histogram` / `lucid.histogramdd` with a float16 or bfloat16 input, `lucid.quantile` / `lucid.nanquantile` with a complex or half input, and `q` outside `[0, 1]` now raise where they answered; `lucid.histogramdd` returns its input's dtype and device (LCD-1066).

- **Behaviour change:** where an op reads an integer argument, a Python `bool`, a float and a string raise `TypeError`, as the reference does. Before, `unsqueeze(True)`, `transpose(x, True, 0)`, `topk(x, True)`, `Tensor.size(True)`, `cross_entropy(..., ignore_index=True)` and `nn.init.dirac_(groups=True)` read the bool as 1, and `sum_to_size(1.5, 3)` dropped the float. `linspace`/`logspace` `steps` no longer accept a one-element 1-D tensor, a 0-d NumPy array or an `__index__` object. A size beyond int64 in `zeros`, `ones`, `empty`, `full`, `rand` and the other size-list factories is a `TypeError` (was `ValueError` after LCD-1122). A `bool` tensor as an integer is a `TypeError` for a plain parameter and `InvalidArgument` for a size/index one (LCD-1128).
- `linalg.lu_factor`, `lu_factor_ex`, `lu` and `lu_solve` take `complex64` and `complex128`, forward and backward, on the CPU (Accelerate `?getrf`/`?getrs`) and on Metal (the linalg MLX-on-CPU carve-out, `complex64` only). The gradients use the conjugate transpose, as the reference does. `ldl_factor`, `ldl_factor_ex` and `ldl_solve` take complex for `hermitian=False` (`?sytrf`, `A = L D Lᵀ`); `hermitian=True` on a complex matrix raises `NotImplementedError` naming the missing `?hetrf` (tracked in LCD-1131), and a complex `ldl_factor` result has no derivative, as in the reference (LCD-1098).
- **Behaviour change:** configs that used to construct now raise `ValueError`: `-1` was accepted in 96 integer fields across 30 configs and `0` in 181 fields across 45 (BERT, GPT, GPT-2, RoFormer, Transformer, T5, DiT, MeanFlow, TVM, DDPM, NCSN, ScoreSDE, Flow Matching, Rectified Flow, RealNVP, EfficientDet, EfficientFormer, FCN, InceptionNeXt, PVT, YOLOv3/v4 strides and anchors, Faster/Mask R-CNN, Mask2Former, …); dropout-family rates outside `[0, 1)` (including `1.0` and `NaN`) in about 35 vision configs plus the text and generative ones; a Mask2Former Swin width its head count does not divide. Zero stays legal where it means "none" (a zero-depth stage, `num_encoder_layers=0`, `phi=0`), and all 502 registered default configs construct. Internal: `check_patch_grid` takes the config class name first, and `validate_fpn_rcnn_config` loses its unused `fpn_levels=` (LCD-1129).
- **Behaviour change:** where these ops read an integer argument, a Python `bool`, a float, a floating tensor and a tensor with several elements raise `TypeError`, and a one-element `bool` tensor raises `InvalidArgument`, as the reference does. Before, some were accepted: `bincount(minlength=True)` returned a result, `histogram2d`/`histogramdd(bins=)` misread a float or tensor, the pooling and convolution arguments passed a `bool` or float to the engine, and `linalg.matrix_power(x, True)` returned a result. An integer outside the 64-bit range is a `ValueError` (was a binding `TypeError`). `multinomial` range errors are `InvalidArgument` (still a `ValueError`) (LCD-1122).
- **Behaviour change:** a count, bound or size argument of the tensor and random factories (`zeros`, `full`, `eye`, `linspace`, `randperm`, `randint`, …) that is a Python bool, a bool tensor or a float tensor now raises (`TypeError`, or `InvalidArgument` for a bool tensor), as the reference does. Before, `zeros(True)` built shape `(1,)` and `zeros(lucid.tensor(3.0))` shape `(3,)` (LCD-1064).
- **Behaviour change:** the R-CNN, DETR-family, CLIP, ScoreSDE, Stable Diffusion and DIAMOND configs now raise `ValueError` at construction for a negative count, a zero width or attention heads that do not divide the model width; before, such a config was accepted and failed later in the model or built a degenerate one (LCD-1118).
- one spelling for which grads backward wants (LCD-839)
- import the LU helpers from their module; type the QR tail (LCD-940)
- attest asks the stamp why an engine is unfit (LCD-881)
- _delta imports the adapter dtype from its owner (LCD-823)
- lift AdaLoRA's importance and budget curve (LCD-828)
- remove the pending-tuner stand-in machinery (LCD-828)
- Uni-LoRA's index helpers are private (LCD-958)
- stackability is declared per class, not inherited
- type the api-data object loader without Any (LCD-969)
- share the adapter load flows between wrappers (LCD-966)
- drop the api-data builder's worker pool (LCD-970)
- get_peft_config is a call to from_peft_type (LCD-968)
- one owner for shared-table training (LCD-961)
- SHiRA, Super-Tuning, TinyLoRA use buffer_keys (LCD-967)
- seed _svd_lowrank with its own generator (LCD-967)
- one owner for refusing a trace (LCD-986)
- drop dead NameError arms from STRING reads (LCD-989)
- sort folds via axis_bands, nil-idx guard (LCD-1002)
- bool guard tests the impl type, not isinstance (LCD-1013)
- split bool refusal by owner, add composites (LCD-1020)
- drop the duplicate concat binding
- key the dtype refusals by (op, role) and cover integers
- an integer (or bool) tensor is now refused, with the reference's error class, by every op the reference refuses it for, instead of being promoted to float32 (LCD-1026). Message: `<op> does not accept int32 — cast to a floating dtype, e.g. x.float()`. This covers:
  - reductions: `mean`, `var`, `std`, `nanmean`, `std_mean`, `var_mean`, `quantile`, `nanquantile`;
  - the softmax family and activations: silu, gelu, elu, selu, celu, leaky_relu, mish, softplus, hardswish, hardsigmoid, rrelu, prelu, glu, hardshrink, softshrink, gumbel_softmax;
  - norms: layer, group, batch, instance, rms; `local_response_norm` still answers int64;
  - pools: `max_pool1d`, adaptive pools, `avg_pool*` at int8–32, `max_unpool*`;
  - `unfold` / `fold`, `interpolate` / `upsample*`, `grid_sample`, `affine_grid` (`ValueError`), and the integer table of `embedding_bag`;
  - dropout while training with p > 0;
  - `multinomial`, `poisson`, `bernoulli`, `histogram` / `histogramdd`, `frexp`, `polar`, `special.gammainc` / `gammaincc` (an integer pair), `nn.init.orthogonal_` / `sparse_`, `Tensor.cauchy_` / `exponential_`;
  - linalg: `det`, `inv`, `solve`, `cholesky`, `qr`, `svd`, `eig`, `pinv`, `vecdot`, `matrix_exp`, `ldl_solve`, and the rest.
  Related changes:
  - `one_hot` takes int64 only.
  - `masked_select` takes a bool mask only.
  - The `attn_mask` of `scaled_dot_product_attention` may not be an integer.
  - An integer loss operand was a `TypeError`. It is now `NotImplementedError` for kernel losses and `DtypeMismatch` for the rest. `except TypeError` no longer catches the `NotImplementedError` cases.
  - `utils.transforms` resamplers keep an integer label mask in its own dtype. Labels below 2**24 are exact.
  - Mixup and CutMix accept int8–32 labels.
  - The engine's duplicate `concat` binding is gone. ABI 59.
- name ShapelessFused in AxisIndex, drop the alias
- column_stack lifts a 0-d or 1-D input in one pass
- Tensor.dot, lucid.linalg.dot and lucid.vdot refuse operands that are not 1-D with ShapeMismatch ("1D tensors expected, but got 2D and 2D tensors"), as the reference does. A pair of 2-D tensors used to be answered as a matrix product; use matmul or mm for that (LCD-1061).
- outer, ger and addr refuse a vector that is not 1-D with ShapeMismatch ("Expected 1-D argument vec1, but got 2-D"), and addr refuses an accumulator of more than 2 dimensions. Before, they raised a LucidError or broadcast to a result of the wrong rank (LCD-1061).
- block_diag ranks its operands as given, as the reference does: a 0-d int16 beside an int8 vector now answers int8, not int16 (LCD-1060).
- drop the unused mlx compile include (LCD-1072)
- build the input dtype cast through fresh (LCD-1072)
- `max` / `min` tell the tensor-second-argument form apart from the `dim` overloads by type, as the reference does. These raise TypeError:
  - `other` combined with `dim` or `keepdim`;
  - a `dim=` tensor other than a 0-d integer one;
  - any tensor as `keepdim`;
  - an `other=` that is not a tensor;
  - a number as `input` (this was an AttributeError) (LCD-1073).
- A lone tensor in the second position of `max` / `min`, including a 0-d integer tensor, is now the `other` operand. A 0-d integer tensor there used to be an axis through `__index__`. It is still an axis as `dim=`, or in the second place when `keepdim` follows: `max(x, dim=tensor(0))`, `max(x, tensor(0), True)` (LCD-1073).
- `binary_cross_entropy_with_logits` returns the target's dtype, as the reference does: a float32 input with a float16 target gives float16 (was float32) (LCD-1074).
- `binary_cross_entropy` and `nn.BCELoss` refuse a floating target of another dtype than the input (`DtypeMismatch`), as the reference does. Inside autocast the policy table owns the dtypes, and a mixed pair is still accepted (LCD-1074).
- A complex `alpha`, `beta`, `value` or `weight` on a tensor that cannot hold it now raises, instead of silently dropping its imaginary part (LCD-1076).
  - `add`, `sub`, `rsub`, `subtract` and their method and in-place forms raise by type, `0j` included: `RuntimeError: For non-complex input tensors, argument alpha must not be a complex number.` for a floating result, and `...integral input tensors... must not be a floating point number.` for a bool or integer result.
  - `addmm`, `addmv`, `addbmm`, `baddbmm`, `addr`, `addcmul`, `addcdiv`, `lerp` and `index_add` read a scalar with no imaginary part as its real part. A scalar with one raises `RuntimeError: value cannot be converted to type <T> without overflow`.
- `addcmul` and `addcdiv` with a complex `value` that has no imaginary part keep a real tensor real; they used to promote the result to complex (LCD-1076).
- `rsub` scales through the same `alpha` rule as `sub`: a float, complex or bool `alpha` on an integer tensor is refused as `sub` refuses it, where it used to be promoted or accepted. Its default `alpha` is `1`, not `1.0` (LCD-1076).
- every engine forward checks that its result's storage holds its shape's bytes before handing it back; a short result is an error rather than a silent out-of-bounds read. Engine shape messages now spell a shape as `[2, 3]` (LCD-1072).
- **Behaviour change:** `linalg.solve_triangular`, `linalg.lu_solve` and `linalg.ldl_solve` need a right-hand side `B` of at least two dimensions, as the reference does. A 1-D (or 0-d) `B` was solved as a vector and now raises: `ShapeMismatch` (a `RuntimeError` and a `ValueError`) reading `linalg.solve_triangular: The input tensor B must have at least 2 dimensions.` (`lu_solve` alike; `ldl_solve` raises the reference's `IndexError`). To migrate, pass one column: `lu_solve(LU, pivots, b.unsqueeze(-1))`, then `.squeeze(-1)` the answer. `linalg.solve`, `solve_ex` and `lstsq` still read a vector `B` (LCD-1083).
- `reset_classifier(n)` raises `ValueError` for `n < 1`; it used to build a zero-width head (LCD-1106).
- **Behaviour change:** a negative block count (`depth`, `depths`, encoder/decoder layer counts, `block_config`, …) or an unknown CSPNet `stem_pool`/`block_type` raises `ValueError` when the config is constructed; before, it built a model with an empty stack or the other layout (LCD-1113).
- **Behaviour change:** ViT, I-JEPA and CLIP raise `ValueError` for an image whose side is not exactly `image_size`; before, a side up to `patch_size - 1` larger was silently cropped (LCD-1107).
- **Behaviour change:** `lerp` on Metal answers as the reference's CPU kernel does, not its `mps` one, which uses the single formula for every weight; one op now gives the same answer on both devices. A tensor-valued weight costs eight elementwise ops instead of four (1M float32 on CPU: 0.56 ms to 1.6 ms); a Python-number weight is as fast or faster (1024 float32 on CPU: 12 µs to 9 µs) (LCD-1101).
- **Behaviour change:** `num_classes` and `in_channels` must be at least 1 on every vision, detection and segmentation config. Before, `num_classes=0` built a zero-width head and a negative value raised an engine `InvalidArgument`. EfficientNet, MobileNet, UNet, AttentionUNet, VGG and others also refuse non-positive widths, including a `width_mult` or `depth_mult` of 0, which used to be silently floored. `MobileNetV3Config.variant`, `UNetConfig.dim` and `block`, `AttentionUNetConfig.spatial_dims`, `SENetConfig.block_type` and `SKNetConfig.block_type` and `FCNConfig.backbone` refuse an unknown value. Before, an unknown value silently selected the other layout (LCD-1109).

- Half-precision `addmm`, `addbmm` and `baddbmm` multiply in float32, so a half GEMM becomes a float32 GEMM. That costs more memory and lower Metal throughput, and buys the reference's single rounding. `addbmm` rounds once, where the reference's CPU kernel rounds after each batch: 1-2 half ulp apart (LCD-1087).

- `polar`, `cdist`, `grid_sample`, `linalg.cross`, `heaviside` and `complex` refuse two tensor operands of different dtypes, as the reference does. This holds for any shapes, including a 0-d operand beside a vector. They raise `DtypeMismatch` (a `RuntimeError` and a `TypeError`) reading `<op>: expected <a> and <b> to have the same dtype, but found float32 and float16`. Before, `polar(float32, float16)`, `heaviside` of two dtypes, `complex(float32, float16)` and `complex(int, float)` were answered, and `grid_sample` raised a plain `TypeError`. One owner now holds the rule: `lucid._ops._bool_refusal.PAIRS` with `refuse_unlike`. Dtype names in these messages drop the `lucid.` prefix (LCD-1075).
- `linalg.vecdot` (a 0-d operand beside a vector included), `linalg.solve` and `linalg.householder_product` take the same pair rule from the same owner: two dtypes raise `DtypeMismatch`. Before, `vecdot(x_float16, 0-d float32)` answered in float16. `householder_product` checks its shapes before the dtypes, as the reference does, and judges the pair after the autocast cast. So a float32 input beside a float16 tau is accepted under CPU autocast and answers float32. `vecdot` moves to `lucid/linalg/_vecdot.py` and is re-exported from `lucid.linalg` (LCD-1075).
- `take_along_dim(x, indices, dim)` and `take` read int64 positions only, as the reference does; a bool, int8, int16 or int32 index raises `DtypeMismatch`. `gather` reads int32 or int64. A bool, int8 or int16 index raises `DtypeMismatch`, and so does a flat `take_along_dim(x, indices)` with one. `gather` answers an index with no element whatever its dtype, as the reference does (LCD-1075).
- `ldexp(input, other)` refuses a bool `other` beside a real floating `input` with `NotImplementedError`, as the reference does. An integer, bool or complex `input` still answers (LCD-1075).
- **Behaviour change:** a scale factor that is a tensor with a dimension, a tensor that requires grad, or a value that is not a number (a str, None or a list) raises `TypeError: <op>(): argument '<name>' must be Number, not <type>`, as the reference does. Before, such values were accepted or gave `expected Tensor or Number`. To migrate a learnable 0-d scale, multiply by it explicitly (`x + alpha * y`) (LCD-1088).
- **Behaviour change:** `linalg.householder_product` (batched, fewer reflectors, or zero reflectors), `linalg.inv` (empty square integral/bool matrix), and `linalg.cross` (bool pair) now refuse bool/integral operands rather than computing a result, matching the reference; `linalg.solve`, `linalg.inv`, `linalg.pinv(..., hermitian=True)`, `linalg.matrix_rank(..., hermitian=True)`, and `linalg.lstsq(..., rcond=...)` match the reference's refusal class (`DtypeMismatch` vs `NotImplementedError`) and check order (LCD-1105).
- **Behaviour change:** `TransformerModel.get_output_embeddings()` returns `None`, as every trunk does, instead of the target-side embedding table; the table is `tgt_tok_emb`. The method is now `PretrainedModel.get_output_embeddings`, which names the output head (LCD-1111).
- **Behaviour change:** `lucid.peft` now sees BERT's and RoFormer's masked-LM decoder as the output head, so `target_modules="all-linear"` leaves an untied one unadapted, as it already did for `lm_head` (LCD-1111).
- `is_model` takes `name: object` (it answers `False` for anything that is not a registered name); a `pathlib.Path` given to `from_pretrained` now reaches the directory branch (LCD-1111).
- **Behaviour change:** Swin's patch-embedding stem zero-pads right and bottom when height or width is not a multiple of `patch_size`, matching the `transformers` reference instead of silently dropping border pixels; inputs already on the patch grid are bit-identical (LCD-1115).
- JEPA and CLIP configs use the shared range checks
- The backward of `linalg.eig` and `eigvals` forms its complex products with one `matmul` each instead of four real products. The whole backward is 6–22% faster on the CPU (n = 2: 332 → 258 µs, n = 64: 1833 → 1725 µs) and 5–12% on Metal (LCD-1079).
- The gamma-family `kl_divergence` rules live in a module of their own, `lucid/distributions/_stirling_kl.py`. (LCD-1194)
- The engine no longer binds `transpose`, nor `compile_fused_training_step`, `OptimizerSpec`, `OptimizerKind`, `use_manual_vjp`, `use_manual_vjp_require` and `use_manual_vjp_debug` under `compile`. Nothing in Lucid called them, and the Python API is unchanged. (LCD-1189)
- rename the mean_flow folder to meanflow

---

## [3.16.4] — 2026-11-07

Adds Drifting Models (arXiv 2602.04770), checked against the authors' running release: generator, MAE and ConvNeXt features, the drift loss and its gradient agree to float32 noise. Fixes a run of `lucid.compile` steps that trained on silently wrong gradients or losses: in-place writes on tensors the call made, `no_grad` regions inside a forward, dropout under a segmented step, batch-norm statistics, compiled `contiguous`, and traced Functions inside a traced backward. `lucid.set_grad_enabled` is a context manager and decorator, `lucid-audit --models` verifies the zoo on both Metal and CPU, and the engine ABI is 46.

### Added

- `lucid.peft` / `lucid.quantization`: add QLoRA support — `QuantizedMatmulBackward` in `_C.engine` propagating `dX` gradients (including `create_graph=True` and `float16`/`bfloat16`/`float32` activations) through `quantized_matmul` on Metal, `lora.QuantizedLinear` adapting `QuantizedLinearMLX`, `nn.quantized.Linear`, and `nn.quantized.dynamic.Linear` with lossless `unmerge()` buffer restoration and `"all-linear"` discovery, and `prepare_model_for_kbit_training` support for quantized models (LCD-717).
- `lucid` / `Tensor` / `linalg` / `signal.windows`: add `asarray`, `scalar_tensor`, `layout`, `strided`, `deg2rad`, `rad2deg`, `logaddexp2`, `sgn`, `fix`, `diag`, `diagflat`, `concatenate`, `split_with_sizes`, `unsafe_chunk`, `unsafe_split`, `constant_pad_nd`, `unravel_index`, `select_scatter`, `slice_scatter`, `diagonal_scatter`, `dist`, `gradient`, `linalg.cholesky_inverse`, `linalg.lu_unpack`, `Tensor.{mH,is_cpu,is_meta,layout,ndimension,nelement,sum_to_size,fill_diagonal_,polygamma,t_,transpose_,swapaxes_,swapdims_,squeeze_,unsqueeze_,exponential_,cauchy_,geometric_,log_normal_,random_}`, and `layout=`/`requires_grad=` keyword arguments on all 12 `signal.windows` functions (LCD-685).
- `lucid.peft`: `SwinConverter`, `CLIPConverter`, and `DETRConverter` adapter-file converters supporting both release-4 and release-5 reference module layouts, fusing separate `query`/`key`/`value` (`q_proj`/`k_proj`/`v_proj`) and `out_proj` (`o_proj`) projections into the zoo's `qkv` `nn.Linear` and `nn.MultiheadAttention` modules (LCD-830).

- add post-accumulate hooks, node hooks/next_functions, and C++ saved_tensors_hooks

- select lucid-audit packages, the model zoo included

- verify the model zoo on Metal, as an option and on record

- add the rule registry and its audit

- let the quality gate judge from a ref (LCD-841-R2)

- judge a push to main, record a bypass (LCD-841-R2)

- add Drifting Models (arXiv 2602.04770)

- export FCNOutput and EfficientFormerOutput

- validate_model_zoo rejects unexported public names (MZ080)

- judge the ABI bump and attest the C++ at push (LCD-841-R3)

- verify the model zoo on Metal and CPU by design

### Fixed

- `lucid.compile`: `make_step(segments=N)` froze a value one segment stores and a later one reads (a dict, list, attribute or closure stash) and trained on the first call's value with a wrong gradient; it now runs eagerly with a `segment-values` notice and equals eager (LCD-902).
- `lucid.compile`: a compiled function using `masked_select`, `linalg.lu_factor_ex`, `linalg.ldl_factor_ex` or `linalg.householder_product` returned the first call's result for every later input with no error. These signatures now run eagerly and answer each input (LCD-836).
- `linalg.pinv` raises `LinAlgError` on an infinite matrix with `min(m, n) >= 3` instead of never returning, and `linalg.lstsq` returns a NaN solution for a non-finite batch element, as the reference does, instead of raising (LCD-833).
- `ErrorBuilder` / `LapackInfo` / `Indexing`: prefix C++ errors with the public operation name (`take`, `index_select`, `transpose`, `unfold`, `scatter`, `frombuffer`, `clamp`, `fft`, `tril`/`triu`, `linalg.*`), omit `[trace=...]` unless `LUCID_ERROR_TRACE` is set, format index-out-of-bounds messages with the offending index, dimension, and extent, report human-readable LAPACK convergence/factorization failures, and raise `ValueError` instead of `RuntimeError` on invalid scalar/shape arguments across 19 ops (LCD-673, LCD-675).
- `linalg.eigh`, `linalg.svd`, and `linalg.pinv`: raise `LinAlgError` on non-finite inputs across CPU and Metal when `min(m, n) >= 3` (`svd`/`pinv`) or when any referenced triangle entry is non-finite (`eigh`), and report the failing batch index on batched `eigh` (LCD-674).
- `compile` / `coreml`: clamp bitwise shift counts (`bitwise_left_shift`, `bitwise_right_shift`) in MPSGraph to $[0, W-1]$ (masking shifts of `W` or more to `0` on unsigned and `<<`, and to `W - 1` on arithmetic signed `>>`), support signed integer `pow` (`int8`/`int16`/`int32`/`int64`) in MPSGraph with negative-exponent error parity, and cast `int64` `pow` operands to `int32` in Core ML MIL export (LCD-727).
- `metal`: `wrap_mlx_array` binds thread streams and evaluates in place when an op outside the dispatcher (`fft`, `qr`, `eigh`, `scatter_add`) is a thread's first MLX work; `synchronize_gpu` and `ready_buffers` release the GIL only while waiting on a stream token after encoding (`run_then_wait`), closing cross-thread command-buffer deadlock windows (LCD-701).
- `_C.engine`: validate `TensorImplPtr` arguments at C++ entry points (`cummax`, `cummin`, `ravel`, `sum`, `prod`, `square`, `cube`, `concatenate`, `concat`, `stack`, `meshgrid`, `einops.einsum`) so passing `None` raises `TypeError` instead of dereferencing a null pointer (LCD-683).
- `random_uniform`: clamp floating-point uniform draws to `nextafter(hi, -inf)` in the target dtype precision (`float16`, `bfloat16`, `float32`, `float64`, `complex64`) on both CPU and Metal so the half-open interval $[lo, hi)$ never rounds up to `hi` (LCD-774).
- `matmul` (`mm`, `bmm`) and `dot`: reject `bool` operands with `NotImplementedError` on CPU and Metal rather than promoting to integer accumulation (LCD-775).
- `pad`: add `int8`, `int16`, and `bool` kernels with saturating constant-fill conversion on CPU and Metal, and remove the `int8`/`int16` promotion workaround in pooling windows (LCD-791).
- `cummax` and `cummin`: support `float16` and `bfloat16` backward passes (`create_graph=False` and `create_graph=True`) on CPU and Metal (LCD-682).
- `max_pool{1,2,3}d` and `adaptive_max_pool{1,2,3}d`: return zero gradient (instead of routing gradient to index `0`) on all-`-inf` windows, pick the first `NaN` window index on CPU and Metal, and map constant-padded window positions to valid input indices when `return_indices=True` (LCD-748).
- `lucid.tensor(..., dtype=bfloat16, device="metal")`: convert float64 host sequences to `bfloat16` bits on CPU before uploading raw uint16 words to Metal so `bfloat16` subnormals are preserved on M4 Max (LCD-746).
- `count_nonzero`, `logical_not`, `logical_and`, `logical_or`, `logical_xor`, `cdist(..., p=0)`, and `linalg.vector_norm(..., ord=0)`: route truthiness tests through `_truth_mask` (`astype(Bool)` / complex real-or-imag mask) so subnormal floating-point values on Metal are preserved as nonzero rather than flushed to zero by `not_equal(..., 0)` (LCD-745).
- `nn`: `MultiheadAttention` exposes an `out_proj` `nn.Linear` view over `out_proj_weight`/`out_proj_bias` and `merge_masks(attn_mask, key_padding_mask, query)`, `TransformerEncoderLayer` and `TransformerDecoderLayer` name their FFN/residual dropout modules `dropout`/`dropout1`/`dropout2`(/`dropout3`), `TransformerEncoder` exposes `use_nested_tensor`, and `LPPool2d` exposes `kernel_size` and `stride` attributes (LCD-753).
- `compile` / `quantization`: `fused_step` carries outside in-place buffer writes (including QAT `FakeQuantize` observers) back via `run_executable_inplace` instead of falling back to eager; `QuantizedLinearMLX` preserves input floating dtype (`float16`/`bfloat16`), moves CPU-resident packed buffers onto Metal on demand, and warns when called with a `requires_grad=True` input; `compiled_step` supports models with unused parameters and raises clear errors on non-scalar or detached losses (LCD-724).
- `arange` / `as_strided` / `conv{1,2,3}d` / `unfold` / `fold`: `_exact_int64_arange` checks the range element count before unpacking into `struct.pack`, `as_strided_positions` refuses output sizes above `INT32_MAX`, and `ConvNd` / `Unfold` / `Fold` compute output spatial dimensions in `int64_t` before checking bounds so oversized padding or shapes raise `RuntimeError`/`ValueError` cleanly (LCD-700).
- `lucid.float_power` promotes complex operands to `complex128` instead of dropping the imaginary part into `float64`, and `lucid.expm1` / `lucid.sinc` avoid ordering comparisons (`clamp`) on complex inputs so higher-order derivatives (`create_graph=True`) work on complex tensors (LCD-698).
- `compile_optimizer`: `CompiledOptimizer.state` (and the wrapped optimizer's `.state`) is now a live read-only view over the compiled state buffers keyed by `Parameter`, matching `state_dict()["state"]` and eager `Optimizer.state` (LCD-813).
- `lucid.diffeq.odeint` and `odeint_dense`: support complex initial states `y0` (`complex64` / `complex128`) across fixed-step and adaptive Runge–Kutta solvers (`rk4`, `dopri5`), and `lucid.finfo` now accepts complex dtypes and returns the underlying real component limits (LCD-817).
- `lucid.nn`: `F.one_hot` rejects non-integer index tensors, `F.batch_norm(..., training=False)` requires `running_mean` and `running_var` to be defined, `F.conv{1,2,3}d` / `F.conv_transpose{1,2,3}d` reject weights with zero channel dimensions, and `ReflectionPad{1,2,3}d`, `ReplicationPad{1,2,3}d`, and `CircularPad{1,2,3}d` enforce batched or unbatched spatial input ranks (LCD-699).

- record trace I/O for masked_select, LU, LDL, householder

- name unsafe_split's first parameter input (LCD-844)

- measure short zoo stages, type the stage for mypy --strict

- erase the zoo's live frame, say what a narrowed floor held

- lead a killed stage's failure with who killed it

- stop baselines and zoo records saying more than was checked

- keep nohup's hangup ignore, find a family's tests by class

- take the weights axis's probe out of the registry

- follow a write into the views that share its buffer

- compile: a view taken before an in-place write to its base no longer keeps the value from before the write. A compiled call that reads such a view, as an op input, as a value copied into another tensor or as its return value, now runs eagerly and matches eager. Core ML export of a function returning such a view raises ValueError instead of exporting the pre-write value. Views of batch norm running statistics and overlapping buffers written in one call also follow eager.

- build tables for the default device (LCD-849)

- `create_model` under `lucid.set_default_device("metal")` gives a model whole on Metal. I-JEPA, V-JEPA and Stable Diffusion no longer raise on float64 at build, and Transformer, NCSN, DiT and learned-variance DDPM no longer leave a table on the CPU.

- make the rule audit prove what it claims

- run eigh on the Jacobi graph svd already uses (LCD-838)

- replay MPSGraph's clone walk before compiling (LCD-838)

- `lucid.compile` no longer hangs on `eigvalsh` and `eigh` of 4x4 and larger, or on full-matrices `svd`. `eigh` shares the one-sided Jacobi graph with `svd` and `pinv`, and returns up to the 16x16 limit.

- Compiled graphs with deep equal-arm diamonds (`x = x * a + x * b` in a loop) no longer stall in MPSGraph's clone walk.

- Compiled `svd`, `svdvals`, `pinv`, `cond` and `matrix_rank` no longer return wrong values for inputs with entries around 1e-7 or smaller.

- A compiled `eigh` or `svd` call on NaN or inf input returns all NaN for that batch member, V included, and leaves the other members untouched.

- keep shadow calls out of interpolate's matrix cache (LCD-858)

- compute a Metal result's shape before dispatch (LCD-850)

- answer phantom gradients without reading storage (LCD-850)

- keep embedding_bag's dtype refusal in its graph backward

- refuse what Metal cannot hold as a phantom too (LCD-850)

- answer a phantom index as an integer (LCD-850)

- `shadow_alloc` on Metal no longer raises `bad_variant_access` from `where`, `inner` and `tensordot`, or from the ops built on them such as `clamp`, `lgamma`, `cross_entropy` and `Embedding(padding_idx=...)`.

- Under `shadow_alloc`, `kthvalue` on the CPU, the gradients of `cummax`, `cummin` and `det`, second gradients of `embedding_bag` and bilinear resampling, device moves, the Metal quantized ops, and `create_graph=True` through `sort`, `msort`, `kthvalue`, `quantile` and `nanquantile` answer with phantoms.

- `create_graph=True` through `embedding_bag` works on Metal.

- post-commit's CHANGELOG amend no longer folds other staged files into a path-limited commit.

- keep svd's U orthonormal, eigh finite at the limit

- Compiled `linalg.svd` returns an orthonormal `U` (and `Vh` on wide input) for rank-deficient and zero matrices, where it left zero or non-orthogonal columns.

- Compiled `linalg.pinv` with a small `rtol` keeps a column under 1e-12 of the largest entry; `diag(1, -1e-13)` came back 13 orders short.

- Compiled `linalg.eigh` and `eigvalsh` no longer return inf or NaN on entries past 1.7e38, and they read back an eigenvalue beside one up to 38 orders larger when the eigenvectors don't mix them.

- cast after the move when .to() goes to the CPU (LCD-866)

- trace a non-materializing VJP once per demand (LCD-863)

- leave out a demand variant backward cannot trace

- match the demand for a lone region missing a cotangent

- refuse a non-materializing call no subset traces for

- refuse a call whose full variant misses an input gradient

- Compiled training steps through `svd`, `svdvals`, `matrix_norm(nuc)`, `eigh` and `eigvalsh` on a repeated or zero spectrum (identity or orthogonal weights) no longer give NaN gradients. A custom Function that does not materialize grads now gets, in a compiled step, the cotangents eager gives it for the outputs a gradient reached (`None` for the rest).

- split a max/min gradient among ties and keep NaN

- decide a write by the buffer it lands in

- compare a shared buffer's writer by view family

- close the holes the write-landing review found

- write a fused step's output into a shared buffer

- leave a held table written from constants alone

- give a held tensor back what the eager rerun did not write

- let the trace stand as the call when its rerun would read empty

- hold no result tensor past the answer handoff

- let a fused step's trace stand as the call too

- put back only a held tensor the call reads as it writes

- count a write noted twice once, and step a standing call's counters

- rerun a step whose cumulative batch norm traced without buffers

- stand for any held write where the trace can stand

- leave a compiled step's held writes to its call

- hold the zoo build budget to a measured count (LCD-851)

- give self pairs their exact distance

- prove the C++ push checks' run lines, refuse a run of skips

- prove what the attest key reads, drop autoload-off

- keep regions off a recorded backward's inner calls

- contiguous aliases in a trace as it does eager (LCD-890)

- dropout with nothing to drop is its input in a trace (LCD-890)

- carry a functional batch norm's statistics from lucid.compile

- let a segment's trace stand for a tensor it keeps

- refuse a write a compiled run cannot carry

- support unary plus, refuse it on a boolean tensor

- keep or refuse a rectangular sample_size, never square it

- Drifting promises no weights, saves only its generator

- a later ABI: none no longer excuses an earlier move

- check_weight_fit claims OK only for what it read

- an in-place op's stand-in reads the value it stands for

- an overwrite in a recording keeps its zero derivative

- a tensor put back also leaves the trace's graph

- a held tensor put back leaves the trace's graph

- what a write moves besides its values, under a trace

- a value made under no_grad is a constant to the backward

- make set_grad_enabled a scope and a decorator

- replay a segment's draws in its backward recompute

- a checkpoint reading the grad mode runs eagerly

### Performance

- `_C.engine` (`Linear`, `ConvNd`, `ConvTransposeNd`, `LayerNorm`, `RMSNorm`, `BatchNormNd`, `GroupNorm`, `BatchNormEval`, `GlobalResponseNorm`, `Bilinear`): thread `needs_input_grad` (`grad_mask`) and `kGradReads` through fused CPU/Metal backward kernels and `apply_for_graph`, skipping unneeded `dx`/`dW`/`db` GEMMs, convolutions, reductions, and buffer allocations (LCD-697).
- `CpuBackend::roll`, `lucid.fft`, and `lucid.signal.windows.kaiser`: replace the per-element modulo and single-element `memcpy` loop in `CpuBackend::roll` with a row-wise two-slice `std::memcpy` rotation (cutting `(256, 4096)` CPU `roll`/`fftshift` from 5.1 ms to 0.049 ms), dispatch CPU power-of-two single-precision FFTs (`fftn`/`ifftn`/`rfftn`/`irfftn`) directly through Apple Accelerate `vDSP` with thread-local plan/scratch caching and GCD parallelization across slices (cutting 64-point CPU `fft` from ~100 µs to 5.6 µs and `(256, 4096)` CPU `fft`/`ifft` from 2.8 ms to 0.41 ms), and use Horner evaluation and scalar denominator evaluation in `lucid.i0` / `windows.kaiser` (cutting `kaiser(64)` from 420 µs to 99 µs) (LCD-769).
- `lucid.special.log_ndtr`: replace `log1p` on the upper-tail `erfcx` correction (`|q| <= 2.34e-3`) with a short Horner Mercator series, cutting Metal first-compile time from 4.4 s to 1.6 s while preserving full `float32` / `float64` accuracy (LCD-795).

### Tooling

- `lucid-audit`: `--subsystem` now narrows the test-suite and doctest stages and per-file coverage checks to the selected subsystems (LCD-733).

### Changed

- `tools/convert_weights/`: the one-off weight conversion scripts are removed; only `__init__.py` remains, and earlier converters stay in git at `e1858082c`. The YOLO parity check reads its darknet releases from `tools/_darknet_release.py`, and `tools/check_tvm_upstream_parity.py` carries its own key map. TVM weights are not being converted.
- merge float/double vDSP plans into one template
- give fused-backward grad masks one owner (LCD-834)
- stop depending on one-off weight converters
- let the zoo stage define its own command-line options
- `lucid-audit` is scoped by package (`--<package>`, `--no-<package>`, children included) and the model zoo is a package (`--models`, included by default, `--no-models` leaves it out). The zoo runs family by family on Metal by default (`--zoo-device cpu` to change), under a memory budget taken from the machine. Baselines are written only by a run that covers everything, and only `--tests-only` can fail the line coverage floor. `--subsystem` and `--list-subsystems` are removed (use `--list-packages`), `--no-metal` is now `--cpu-only`, and `lucid-audit --models` replaces `tools/verify_zoo.py`.
- `F.sinusoidal_embedding`, `F.sinusoidal_embedding_2d`, `make_beta_schedule`, `make_sigma_schedule`, `diffusion_posterior_constants`, `flow_prior_sample`, `sample_point_coords` and `DDPMScheduler` default `device` to `None`, the current default device, instead of `"cpu"`. Behaviour under a CPU default is unchanged.
- `shadow_alloc` refuses float64 and complex128 on Metal with the `NotImplementedError` a real allocation raises.
- A push to main or a `v*` tag is now judged again by `.githooks/pre-push` (`python -m tools.rules push`), and a commit that skipped pre-commit carries a `Lucid-Bypass` trailer and a log line.
- The pre-commit hook runs the rule registry's commit level on the staged blobs, so a `git add -p` of part of a file under `lucid/` is refused. `LUCID_SKIP_H4_GUARD` and `LUCID_SKIP_QUALITY_GATE` are gone: `--no-verify` is the only way past those checks, and it leaves the trailer.
- The DreamerV3 learning benchmark (`TestDreamerV3ReadsTheGoal`) scores every policy on a fixed 36-goal panel, treats the goal-blind ceiling as a policy, and asserts what the goal is worth to the policy (the cost of a decoy), over 3000 steps. The old test's blind ceiling was not a ceiling, and its verdict was one random draw.
- A compiled step through a `_traced_backward` Function with `_materialize_grads=False` (or `ctx.set_materialize_grads(False)`) traces its backward once per set of outputs a gradient may reach; one that cannot be traced for the demands it may meet runs eagerly, and the fallback warning says why. More than 4 differentiable outputs run eagerly.
- bring the family under the gate
- make the encoder and queue private
- prefix family-internal helpers with an underscore
- give Drifting's feature encoder its own module
- Drifting says guidance_scale like the zoo (LCD-891)
- drop the no_grad guards nothing reaches
- drop an assert the typed no_grad makes redundant
- _pow2 picks its path from the engine's grad mode

---

## [3.16.3] — 2026-11-04

Adds `lucid.peft` (24 parameter-efficient fine-tuning methods across the model zoo, with reference-compatible signatures, adapter-file conversion, EVA and LoRA-GA initialisers, `convert_to_lora` / `save_as_lora`, and TIES / DARE merging), C++ inference-tensor tracking (`inference_mode`, `is_inference_mode_enabled`, `Tensor.is_inference`), `lucid.optim.swa_utils`, `amp.custom_fwd` / `custom_bwd` and the reference `GradScaler`, `BasePruningMethod` pruning, live `Optimizer.state` views, and compilation / parity fixes across `compile`, `autograd`, `nn`, `optim`, `distributions`, `special`, and `utils.data`. Engine ABI 40 (bumped from 39).

### Changed

- `Tensor.__dlpack__`, `lucid.from_dlpack` and `lucid.to_dlpack` raise `BufferError` for a tensor that requires grad, as the reference does. Detach it first (LCD-653)
- `F.dropout1d` refuses inputs that are not 2-D or 3-D, as the reference does. An unbatched input to `F.dropout1d` / `F.dropout3d` drops whole channels on axis 0; it used to mask the wrong axis. `F.dropout3d` treats any non-5-D input as unbatched (LCD-653)

- register tuners by PeftType behind abstract bases

- lift merge and weighted-adapter plumbing to the bases

- VeRA layer root stays abstract; examples use tuner paths

- one public initialize_parameters on the lazy base

- drop the unread kv_prefix_only ClassVar

- one owner for heads and task scope; atomic construction

- split tuners/_base.py into concern modules

### Fixed

- pin integer division by zero: CPU refuses, Metal returns the dividend remainder (LCD-654)
- exp2 is exact at integer exponents on every Apple GPU (LCD-651)

- dlpack grad refusal, dropout ranks, erfc/i0e edges (LCD-653)

- erfcx takes the reference's analytic derivative (LCD-656)

- save_sharded packs keys that share a storage into one shard

- fused_step and compiled_step run eagerly on cpu

- AdamW param_groups carry decoupled_weight_decay=True

- ldexp keeps the imaginary part and promotes dtypes

- cov and corrcoef of complex input are Hermitian

- float64 ndtri and log_ndtr hold double precision

- conjugate around real-dtype formulas on complex dtypes

- dot and outer backward follow the complex gradient convention

- metal work built in one thread runs in any thread

- clamp inverted scalar bounds, validate tensordot dims first

- validate size, count and probability arguments up front

- clip_grad_norm_ order 0 returns the reference's value

- refuse sizes that overflow before allocating

- arange refuses an infinite bound or an oversized count

- fold refuses an output whose flat extent passes int32

- arange refuses a NaN step

- compiled optimizers honour maximize and decoupled wd

- make_step checks segments where it enters

- deepcopy of a Parameter clones its storage

- gamma samplers stay off 0, 1 and NaN

- batch shape broadcasts every parameter

- say target_modules is required when it is unset

- leave a failed injection whole and follow review findings

- warp_affine answers an empty image; a doctest raises as written

- integer pow by a negative tensor exponent follows reference

- out-of-range shift amounts follow reference on both streams

- trace and square of integers answer the reference's dtype

- keep LoRA branch state where the compile key sees it

- refuse to merge away a tie; store only the adapted names

- any and all reduce the elements' truth, not the elements

- a complex value's truth keeps a subnormal part; add the dtype matrix

- render the annotation table at the formatter's width

- load_state_dict replaces state and checks the checkpoint

- compiled optimizer load_state_dict replaces and checks

- key every entry point on the module state; write BN back

- a segmented step that falls back eager counts BN once

- name lucid.Tensor in a test annotation; the tree-version doc states the widened key

- complex abs and hypot share one inf/nan/subnormal rule

- autocast disables itself on an unsupported dtype (LCD-738)

- checkpoint replays the forward's autocast (LCD-739)

- nested transforms keep the inner graph (LCD-734)

- every transform walks pytrees, not only tensors (LCD-735)

- a module-only method takes no raw-parameter default

- build the EMA copies from the live module tree

- vmap validates its arguments and honours randomness='same'

- VeRA state is fixed at construction and registered once

- nest roformer_cls head as classifier.dense/out_proj

- roformer adapters load by identity, head is nested

- prompt tuners forward missing names; audit builds them

- base forward args reach adapters; short default exclusions

- boundary validation, weighted tail, split remainder

- loading an adapter no longer re-runs a mutating init

- method-named messages; IA3/VeRA files keep reference keys

- Transformer.__init__ ends with xavier _reset_parameters

- device axis reads a self-moving container's dtype from its data

- read every fft argument in one spec (LCD-767)

- bert and roformer number input after a kv prefix

- the prefix site leaves caller position ids alone

- learn_sigma builds its schedule from host floats

- saved zoo directories load as their own class; name_or_path

- name_or_path only when it rebuilds the model

- compiled steps train their loss's own parameters (LCD-721)

- the time inputs of a solve keep their gradient (LCD-679)

- event backward seeds its vjp on the right device (LCD-729)

- factories take the reference's call forms (LCD-773)

- integer BLAS composites keep the operand dtype

- _cast_scalar takes an int or float factor (LCD-728)

- edge values of special and elementwise functions (LCD-772)

- register the new tuners, Functions and normal form

- LKJCholesky checks its dim is an integer

- trace only forward hooks declared pure (LCD-776)

- RNN, GRU and LSTM read weights by attribute (LCD-780)

- clip_grad norms accumulate in float32, take a Tensor (LCD-778)

- unchain Gamma sampler rounds; Metal compile 56s->1s

- rebuild nn.utils.prune on BasePruningMethod (LCD-779)

- picklable legacy weight_norm / spectral_norm hooks (LCD-781)

- spec for vector_to_parameters after the Tensor boundary

- has_spec sees qualified specs; specs for the new prune entry points

- zeta evaluates its three Hurwitz terms in one stacked series (LCD-794)

- hold a schedule's rate at zero instead of raising (LCD-787)

- ReduceLROnPlateau stores floats, per-group min_lr (LCD-788)

- scheduler base arguments and step(epoch) parity (LCD-789)

- ReduceLROnPlateau names its defining module (LCD-799)

- subclasses round-trip through pickle as themselves

- batch fetch honours __getitems__ and overrides (LCD-801)

- DistributedSampler pads by cycling, not by prefix (LCD-802)

- api generator depth, literal blocks, private-base members

- drop synthesised dataclass __init__ from API members

- resolve qconfig per module for prepare and dynamic

- share weights by identity in every format, drop zero bias

- stamp resolved qconfig on every module in prepare

- close the utils.data parity leftovers (LCD-803)

- convert and quantize_dynamic strip .qconfig

- a landed branch no longer holds claims on its files

- load post-hooks run right after their own subtree

- no anchor nested in a clickable card (peft e2e)

- nest SequentialLR; publish warm-restart T_cur and T_i

- autocast parity tolerance follows the autocast dtype

- SDPA on empty keys/head dim; pixel_shuffle any leading dims

- Adagrad state at construction; numpy scalars load

- one deepcopy owner keeps grad, refuses non-leaf (LCD-705)

- load_state_dict is typed as _IncompatibleKeys (LCD-706)

- Adagrad seed lives in the engine, not in opt.state

- Optimizer.state is a live view keyed by parameter (LCD-812)

- state leftovers - legacy pickle, bad index, partial update

- exact vectorised Poisson and Binomial samplers

- count draws keep the parameter's float dtype

- mask F and StudentT moments outside their domain

- Transform.sign and TransformedDistribution cdf/icdf

- LowerCholesky exp diagonal, registry as reference

- transform log-det refusals, Affine keeps numbers

- max/min(dim) and cummax/cummin gradient follows the index

- refuse non-tensor arguments with TypeError at the boundary

- one guard per function, installed where it is defined

- keep Beta/Dirichlet rsample ordered at tiny alpha

- check devices and safetensors headers on load

- follow decoupled_weight_decay edits in Adam, NAdam, RAdam

- compiled AdamW reads decoupled_weight_decay from the group

- damped Newton for implicit solvers, dtype warn, aliases

- refuse LBFGS options the compiled step ignores

- fusion refuses train mode and covers transposed convs

- trunc_normal_ samples a far-tail interval, not its bound

- bind a full reduction at its 0-d trace shape

- squeeze loss, norm, dot, trace and all/any to trace shape

- AdaLoRA takes the reference's own default table

- ViT adapters in the reference's release-5 layout convert

- no-match errors are NoMatchingPeftModuleError

- guard rank-0 reinterpretCastTensor in MPSGraph compile emitters (LCD-793)

### Performance

- skip the per-parameter phantom walk on engine steps (LCD-466)

### Added

- export compiled_decode_step from lucid.compile
- add lucid.peft — LoRA on nn.Linear, reference format
- custom_fwd, custom_bwd and the reference GradScaler (LCD-740)
- hold several adapters per model
- task wrappers, default targets, config subfolder
- AutoPeftModel*, auto_mapping and zoo task rows
- LoRA for embeddings, convs, attention and raw parameters
- DoRA, PiSSA/OLoRA init and lora_bias for LoRA layers
- LoRA default targets for the whole zoo, with a matrix
- IA3, LoHa and LoKr tuners on the registry
- reset_parameters() on every module that owns parameters
- merge LoRA into weight-normalised layers via a weight site
- LoRA on attention with separate q/k/v projections
- LoRA on transposed convolutions, decoders in the defaults
- default targets leave EMA and auxiliary networks out
- TIES/DARE merges, mixed batches, status, re-adaptation
- AdaLoRA and VeRA tuners on the registry
- export AdaLoRA and VeRA; PeftModel runs through the tuner
- jvp has_aux, zero gradients, scalar grad, functional_call
- text trunks take inputs_embeds, T5 hands out its stacks
- prompt tuning, prefix tuning and p-tuning
- convert reference-layout adapters on load
- convert_adapters CLI; T5 weight tool shares the map
- _Init.to_plain: PiSSA/OLoRA adapter to a plain rank-2r LoRA
- save_pretrained converts PiSSA/OLoRA with path_initial_model
- PackedSequence defaults, conversions, unpad/unpack
- prefix tuning on bert and roformer via a K/V prefix
- resolve tokenizers by name for TEXT prompt init
- OFT, BOFT, HRA, FourierFT and LN tuning (LCD-770)
- lists, callable reductions, pack, unpack, parse_shape
- token-level tasks and multitask prompt tuning
- trace forward hooks that only rewrite tensors (LCD-776)
- mark_dirty, setup_context, once_differentiable, hooks
- nn namespace parity with the reference (LCD-751)
- add lucid.optim.swa_utils (LCD-790)
- state-dict hook API; remove_spectral_norm parity (LCD-792)
- seven more LoRA-family tuners, PeftType guard (LCD-797)
- PEFT package section in the api sidebar and index
- export ModulesToSaveWrapper
- docstring check follows exported classes through bases
- adaption prompt (LLaMA-Adapter) tuner
- context-aware prompt tuning (CPT)
- Poly / MHR tuner, task-routed low-rank skills
- X-LoRA, LoRA experts weighed per token
- inference_mode(mode) and is_inference_mode_enabled
- Wishart.entropy
- ContinuousBernoulli lims keyword
- the constraints missing from the reference
- Relaxed families are TransformedDistribution
- configs take the reference's fields, order and kinds
- models and entry points take the reference's signatures
- uniform package cards on the API reference index
- reference module names resolve on the zoo's classes
- release-5 names in the aliases; per-type target tests
- reference utilities for adapter-library users
- EVA and LoRA-GA initialisers, convert_to_lora / save_as_lora, and LoftQ refusal (LCD-827)
- Tensor.is_inference() and C++ inference-tensor tracking in inference_mode (LCD-811)

---

## [3.16.2] — 2026-10-29

A patch release. Most of it fixes defects found by the post-release audit of the 3.16.1 work. It includes one regression fix: Mask2Former's loss failed in float16 and float64 in 3.16.1. The compiled decode path is faster. ABI is unchanged (39).

### Changed

- **Breaking (shipped in 3.16.1, where it was listed only under Fixed):** outside autocast, the matmul family (`@`, `mm`, `bmm`, `matmul`, `F.linear`, `einsum`) refuses operands of mixed float dtypes, as the reference does. It used to promote them silently. For example, an `f16 @ f32` or `int @ float` call now raises `DtypeMismatch`. Cast one operand, or run the call under `lucid.autocast` (69ac3b695)

### Fixed

- `hypot` returns `+inf` when either operand is infinite, even if the other is NaN, as C99 and the reference do (LCD-652)
- A tensor that was `detach_()`-ed and then `requires_grad_(True)`-ed is an ordinary leaf again: in-place writes through its views are refused instead of silently changing it (LCD-650)
- Running one compiled executable from two threads no longer races on its cached feed descriptors (LCD-655)
- Mask2Former's matching loss works in float16 and float64 again. It broke when 3.16.1 started refusing mixed-dtype matmul
- `linalg.lstsq` with no columns reports `‖b‖²` as the residual for the `gelsd` / `gelss` drivers. `gels` reports zeros, as in the reference
- Second derivatives at the origin are right for `expm1`, `erfc`, `sinc` and `special.i0e`, and the Metal max-pool double backward scatters to the right pixels. The new OpInfo differential suite (`lucid/test/parity/opinfo`) found these

### Performance

- Optimize Python dispatch hot paths across `nn.Module.__getattr__`, `_dispatch._wrap` / `_unwrap`, `_promotion.try_unwrap`, `_tensor._methods._unary_tensor_method`, `_tensor._indexing._fast_basic_key` / `_select_slice`, `nn.functional.{linear,attention,_loss_checks,_index_checks}`, and `compile._core.signature.TensorSig.of` (reducing per-step Python function calls by 36% on `TransformerEncoderLayer` and 33% on `GPT2LMHeadModel`), and expand `lucid.benchmarks` with `bench_models` (`ResNet-18`, `ViT-Tiny`, `TransformerEncoderLayer`, `GPT-2`, `T5`, and `StaticCache` / `compiled_decode_step` `tok/s`) and `conv2d` / `sdpa` / small-tensor dispatch microbenchmarks

- `compile.compiled_decode_step` spends 3.4× less time per step outside the graph (0.200 → 0.058 ms), and Metal GPT-2 static-cache decoding runs at 2.46 ms/token (it was 2.97)

---

## [3.16.1] — 2026-10-28

Compiled single-token autoregressive decoding across all four generative text families (`GPTLMHeadModel`, `GPT2LMHeadModel`, `TransformerForSeq2SeqLM`, `T5ForSeq2SeqLM`) via `StaticCache` and `compiled_decode_step` (`cache_implementation="compiled"`), and traced custom-VJP compilation (`Function._traced_backward`, `VjpRegion`) covering linear-algebra decompositions (`cholesky`, `qr`, `svd`, `eigh`, `solve_triangular`, `pinv`, `slogdet`, `matrix_power`), all 10 reparameterised distributions' `rsample()`, `RoFormer`, QAT `_FakeQuantizeAffine`, and user-defined `autograd.Function` subclasses in `make_step`, `fused_step`, and `compiled_step`. Also includes the T5 model family, `register_parametrization` / `orthogonal` parametrizations, `ValuesIndices` return tuples on `sort` / `max(dim=)` / `min(dim=)` / `cummax` / `cummin`, and numerical precision and view-versioning fixes across CPU and Metal. Engine ABI 39.

### Added

- `StaticCache` + `compiled_decode_step` (`cache_implementation="compiled"` and `"static"`) across `GPTLMHeadModel`, `GPT2LMHeadModel`, `TransformerForSeq2SeqLM`, and `T5ForSeq2SeqLM` for single-executable autoregressive decoding with zero-copy cache buffer rebinding
- Traced custom-VJP compilation (`Function._traced_backward = True`, `VjpRegion`) in `make_step`, `fused_step`, `compiled_step`, and `diagnose`, along with MPSGraph emitters and VJPs for `cholesky`, `qr`, `svd`, `eigh`, `solve_triangular`, `pinv`, `slogdet`, `matrix_power`, `_StandardGamma` (`rsample()` across `Gamma`, `Beta`, `Dirichlet`, `Chi2`, `StudentT`, `FisherSnedecor`, `InverseGamma`, `MultivariateNormal`, `LowRankMultivariateNormal`, `Wishart`), `RoFormer`, and QAT `_FakeQuantizeAffine`
- add T5 (Raffel et al., 2020)

### Changed

- **Breaking:** All 17 `lucid.nn.functional.*` losses and 18 `lucid.nn.*Loss` modules (`MSELoss`, `L1Loss`, `CrossEntropyLoss`, `NLLLoss`, `BCELoss`, `BCEWithLogitsLoss`, `SmoothL1Loss`, `KLDivLoss`, `TripletMarginLoss`, `CosineEmbeddingLoss`, `MarginRankingLoss`, `HingeEmbeddingLoss`, `PoissonNLLLoss`, `MultiMarginLoss`, `MultilabelMarginLoss`, `MultiLabelMarginLoss`, `SoftMarginLoss`, `MultiLabelSoftMarginLoss`) now accept `size_average` and `reduce` in their reference positional slots without deprecation warnings, overriding `reduction` when set (`reduce=False -> "none"`, `size_average=False -> "sum"`, otherwise `"mean"`). `F.elu_(input, alpha=1.0, scale=1.0, input_scale=1.0)` also matches the reference's scale-parameterized in-place signature (`F.elu_(x, a, False)` scales by `0` rather than treating the 3rd argument as `inplace`), and `F.gumbel_softmax`, `F.pad`, and `F.threshold` / `F.threshold_` bind their reference positional parameter order (LCD-430)
- **Breaking:** `lucid.sort` / `Tensor.sort`, `lucid.cummax` / `Tensor.cummax`, `lucid.cummin` / `Tensor.cummin`, and single-axis `lucid.max(input, dim=...)` / `Tensor.max(dim=...)` and `lucid.min(input, dim=...)` / `Tensor.min(dim=...)` now return a `(values, indices)` named tuple (`_ValuesIndices`) with `.values` and `.indices` attributes instead of a bare `Tensor` (LCD-379)
- **Breaking:** `lucid.compile.compiled_step` no longer accepts the `use_grad_mode` keyword argument; it always records its trace in the caller's grad mode (LCD-580)
- `nn.ParameterList.__getitem__` / `__iter__` and `nn.ParameterDict.__getitem__` / `pop` return `None` for a slot that was set to `None`, as in the reference; they used to raise `AssertionError`. `ParameterList.append` / `extend` and the constructor wrap a plain tensor as a `Parameter`, as `__setitem__` already did (LCD-571)
- **Breaking:** `lucid.nn.utils.parametrizations.weight_norm` / `spectral_norm` are now built on `register_parametrization`, as in the reference. The originals move to `parametrizations.<name>.original0` / `original1` (weight_norm) or `parametrizations.<name>.original` (spectral_norm). `_u` / `_v` now live on the parametrization submodule, not on the host module. A checkpoint saved under the old `<name>_g` / `<name>_v` / `<name>_orig` names no longer loads; the hook-based `lucid.nn.utils.weight_norm` / `spectral_norm` are unchanged (LCD-646)
- Added `lucid.nn.utils.parametrizations.orthogonal(module, name='weight', orthogonal_map=None, *, use_trivialization=True)`, which keeps a weight orthogonal or unitary through `matrix_exp`, `cayley` or `householder`. `householder` with `use_trivialization=False` raises `NotImplementedError` until `lucid.linalg` has a `geqrf` (LCD-646)
- **Breaking:** `lucid.nn.utils.parametrize.ParametrizationContainer` is removed. `module.parametrizations` is now a registered `ModuleDict` of `ParametrizationList` (a `ModuleList` of the steps that holds `original`, or `original0..n` for a tuple `right_inverse`), as in the reference. Use `len(chain)` / `chain[i]` instead of `container.parametrizations` / `container.parametrization` (LCD-624)
- `register_parametrization` registers the trainable original under `parametrizations.<name>.original`, so `parameters()`, `state_dict()`, `.to()`, `zero_grad()` and optimizers see it. Before this, training through a parametrization silently left the weight unchanged, and checkpoints dropped it. `module.<name>` is computed on every read, so it is never stale after `opt.step()`. Assigning to it writes the originals through `right_inverse`. A shape or dtype change and a missing name raise `ValueError`. Buffers can be parametrized. The module's class becomes `Parametrized<Cls>`. Added `ParametrizationList`, `cached()` and `type_before_parametrizations()` (LCD-624)

### Fixed

- Wrap `_state_tensor` and `_unpack_state` in `untraced()` so `get_rng_state` / `set_rng_state` do not record CPU ops into an active compile trace or trigger host-read fallback, widen half/bfloat16 buffers in `numeric_assert.h`, guard out-of-range sublayer indices in `tools/convert_weights/t5.py`, and update `_zoo_matrix.py` inputs/expectations for `fast_rcnn` and `neural_ode`
- repeat the stochastic probe; classify the release's new names
- make the backward-linearity timing guard robust to CI jitter
- register a parametrization's originals in the module tree
- accept a device object in lucid.device()'s constructor
- stub each binary in-place twin by what it actually accepts
- check loss operands' devices at the boundary (LCD-638)
- drop dead pre-LCD-624 parametrize helpers in signature.py
- correct the RNG claim and keep activations grouped (LCD-628)
- fingerprint _summaries.json entries per slug (LCD-628)
- build parametrizations.* on register_parametrization (LCD-646)
- build ParametrizationList from a one-step chain
- inline a nested compiled callable instead of baking it in
- no stamp means mtime decides engine freshness (LCD-536)
- bootstrap links semgrep's console scripts into worktree venvs (LCD-536)
- compile probes exercise the compiled path, not eager-vs-eager
- watch modules reached via a container/helper (LCD-642)
- keep containers consistent for a compiled child and plain tensors
- a plain attribute set before Module.__init__ is accepted (LCD-556)
- narrow ParameterList reads now typed Parameter | None
- resize boolean masks and broadcast peers on in-place edge probes (LCD-536)
- keep tracked exact-derivative Function calls compiled and classify every Function (LCD-570)
- expect tracked checkpoint passthrough to compile on Metal (LCD-570)
- trace CompiledModule forward in caller grad mode (LCD-580, LCD-607, LCD-626)
- record training traces in caller's grad mode (LCD-580, LCD-607)
- move tree version and update grad slot on .data = (LCD-598)
- untrace Function stand-in aliases and preserve caller leaf state in trace
- alias CPU Tensor and refuse uncopyable host buffers in from_dlpack
- accept value=0 in F.pad non-constant modes
- bump _take version and refuse 0-d int8/16 index_put
- clear negative-zero input sign in singular slogdet
- support Generator(device=), cast memory_format=, and CPU non-int randint
- qr complete/r, lstsq rcond/driver/rank, fftfreq(0)
- import Tensor at runtime in from_dlpack
- run VJPs in forward compute dtype and commit half casts
- support float16 and bfloat16 across diffeq kernels
- name offending operand pair on multi-tensor mismatches (LCD-585)
- unify index argument error classes, op names, and empty-index scatter (LCD-604, LCD-609)
- advance version counter by 1 across no_view, live_view, and dead_view (LCD-643)
- divide by n in mean/avg_pool and compute f32 rsqrt as 1/sqrt
- mask pow backward at zero and round half std once after sqrt
- exact integer exp2 and IEEE sign-bit handling in signbit/copysign/atan2 (LCD-579, LCD-545)

- grid_sample half opmath & complex scan (LCD-632, LCD-637)

- scatter_reduce saved operands & NaN grads (LCD-603)

- make Metal overwrite scatter deterministic (LCD-574)

- save binary/nary inputs only when read by needed grad (LCD-584)

- fail closed when prior baseline at ref is malformed (LCD-522)

- route custom Metal elementwise kernels via 64-bit launch (LCD-591)

- match eager special-exponent table in pow emitters (LCD-576)

- alias source view family on Metal grad assignment (LCD-623)

- unify grad_impl step, accumulation, and shared-grad writes

- refuse mixed float dtypes in matmul family outside autocast
- avoid f32->bf16 double rounding in bfloat16 fma via round-to-odd (LCD-433)

- free saved custom Function outputs by refcount (LCD-602)

- enforce strict registry boundary properties and fix edge bugs

- make diff-cover ratchet fail-closed and include lucid/models

- detach TensorImpl in place and drop RNG override

- version saved outputs and guard Function output views

- match query dtype in multi_head_attention_forward (LCD-575)

- add <=1-ulp float32 pow and exact f16 specials (LCD-557)

- parenthesize except tuples and update lstsq docstring (LCD-648, LCD-649)

- resolve CodeQL stored-xss and ccn alerts (#14, #15, #20)

### Performance

- spent-part range pruning and GELU vtanh (LCD-568, LCD-595)
- route CPU LSTM, mish, RoPE, normal_ via vForce (LCD-608)
- make view-family lineage and sweep O(1) per view (LCD-577)
- run Metal searchsorted/bucketize on GPU and add compile emitter (LCD-581)
- parallelize CPU sort/argsort lines and raise short-row radix threshold (LCD-360)
- gate f64 vForce trig via NEON min_magnitude (LCD-596)
- unify half reduction subnormals and f32 var_op (LCD-121)

---

## [3.16.0] — 2026-10-25

A release about matching the reference where Lucid quietly differed. Since 3.15.5 about 550 issues were closed. Signatures across the top level, `nn.functional`, `linalg`, `fft` and `special` now bind as the reference's do. Silent wrong answers were removed: in `lucid.compile` (gradients under grad mode, cache keys that ignored which tensor an argument was, state replaced after compile), in autocast, in zoo models at half precision and in gradient writes. Read the **Breaking** entries under Changed before upgrading. The engine ABI moved from 16 to 36, so a C++ extension built against 3.15.x must be rebuilt.

### Added

- `lucid.linalg.tensorinv` and batched `lstsq` / `householder_product` (LCD-57)

- `Tensor.divide` and `Tensor.true_divide` matching `lucid.divide` and `lucid.true_divide` (LCD-507)

- parallel-agent workspace with worktree claims and fast-forward land

- warn_deprecated for one spelling of a call on its way out

- gather takes the reference order, gather(input, dim, index)

- index_add, index_copy, index_fill, index_put as methods

- open a .mlmodelc in place, and compile without loading

- a loaded model holds its cache lock until it is destroyed

- promote integer input and read a short s as the last axes (CHA-108)

- cross_entropy takes class-probability targets (CHA-94)

- cross_entropy, nll, multi_margin and ctc take unbatched input (CHA-94)

- run tensor hooks where the gradient is complete (CHA-151)

- add the check_dtype_dispatch rule (CHA-225)

- strsm / dtrsm wrappers with the empty-extent guard (CHA-227)

- add half_open_interval, one_hot, corr_cholesky, independent

- ratchet quality gate — collectors, baseline, check/update/diff/report

- land refuses slop; baseline is claim-exempt with a merge driver

- unlaunder codemod for mypy-proven dead casts and ignores

- op-math for a half tensor and a 0-d float32 operand

- _host_check scope for validation-only reads (LCD-337)

- Metal views alias their base via a family root (MV-ENG-1)

- LinAlgError, lu_factor_ex and ldl_factor_ex

- Generator gets manual_seed/initial_seed/get_state/set_state

- diffusion schedulers carry a device

- dilated max pooling and avg pool divisor_override

- lower bfloat16 to MPSGraph instead of running eagerly

- flexible sequence and plane ranges, and constant outputs

- report and manage the engine's own MLX instance

- check the engine's link to its pinned MLX from the binaries

- check a wheel's bundled MLX, tag and size before publish

- gammainc and gammaincc, the regularized incomplete gamma

- cdf, icdf, entropy wherever the reference has them

- create_graph through dropout, eval batch_norm and more

- emit the fused linear kernels on the graph

- translate the fused linear kernels

- enforce C++ layer DAG via check_cpp_layers (LCD-240)

- add public broadcast_shapes and broadcast_tensors (LCD-339)

- implement enumerate_support (LCD-453)

- optim/autograd/amp signature parity & SparseAdam maximize

- register reference kl_divergence pairs

- lucid.stft / istft and the *_window factories (LCD-109)

- close four ratchet holes (LCD-469)

- expose OpEvent.backward; correct stale backward notes

- div takes rounding_mode, trunc or floor (LCD-485)

- legacy type names say the Metal device (LCD-504)

- the brand kit's logo, icons and social card on the site

- autocast policy from one per-device table (LCD-500)

- phantom tensors under a thread-local phantom mode

- in-place twins of //= %= |= &= ^= <<= >>= (LCD-519)

- add logcumsumexp, aminmax, renorm, trapezoid, select, clamp_min/max, empty_strided

- add table-driven in-place Tensor.*_ twins

- add missing reference keywords across ops, Tensor, and from_dlpack

- support mode='lanczos' with antialias=True in F.interpolate

- add linalg.tensorsolve, named result tuples across linalg, batched vander, and lu_solve(left=, adjoint=) (LCD-150)

- support requires_grad on 0-d op-math scalars (LCD-300)

- add fused multiply-add op and 5-D grid_sample FMA (LCD-433)

- add CPU vDSP double-precision float64/complex128 FFT

- close LCD-149 distributions parity gaps

- expose view-family id for Metal storage sharing

- strided Metal view families, grad slot, and _metal_views removal

- make real, imag, view_as_real, and view_as_complex views

- add backend split codemod, symdiff, and golden digest

- add Terminal Velocity Matching (Zhou et al., ICLR 2026)

- pin the TVM upstream parity probe as a script

- publish lucid.eval with a stub entry and a strict signature

- Tensor.real and Tensor.imag, views with setters

- Tensor.normal_ / uniform_ and lucid.randint_like

- the out-of-place twin of every in-place method

- snapshot and restore every live stream without tensor ops

- bookkeeping Functions record plain ops in a trace

- reference cast methods, free-fn twins, a whole __all__

### Performance

- strided views copy by runs; contiguous() is 11-35x faster

- CPU element-wise kernels that ran scalar now vectorize: x ** 2 70x, max 25x, argmax 11x, masked_fill 16x, comparisons 5x, where 2x, bitwise 27x, float-to-int casts 4x, and the ReLU/where/hardsigmoid backward 19x; .to(dtype) no longer copies before it casts, and count_nonzero sums its bool mask

- CPU transcendentals split across cores: erf 5x (it was 14x the reference), exp, log, tanh, sin, cos, arctan and the other vForce ops now ahead of the reference; sigmoid runs as one tiled pass, 2.5x — the same bits as before

- erf in float32 arithmetic, still within 1 ulp

- exact GELU backward computes its density inline

- permute backward copies by runs, not per element

- eigh skips the mirror; closed-form LDL D (CHA-141, 142)

- histogram runs on the device; contract tests for index composites (API-05)

- binary promotion on integer dtype codes, with fast paths

- run the polygamma and zeta series once per element

- YOLO losses match on device; detectors return int64 labels

- check one tensor before re-homing optimizer state (LCD-77)

- rank check only on event-shaped families (LCD-414)

- read device tensors back once, not one element at a time

- fuse Metal bounds-checked gather in AxisIndex.h (LCD-277)

- skip contiguous(broadcast_to) in Metal BinaryKernel (#372)

- vectorize f16 and bf16 conversions in Half.h (LCD-298)

- cache the per-call module-tree walk behind a version

- key a replayed make_step without walking the parameters

- O(k log N) binary search for searchsorted and bucketize (LCD-218)

- fuse exact Metal divmod in custom kernel (LCD-448)

- fast-path zero-safe prod, cumprod, scatter_prod grads (LCD-322)

- skip unused grads, zero-copy pass-through & clip_grad (LCD-153)

- horner bernoulli series & reuse powers in zeta (LCD-389)

- pass UPLO to engine eigh and drop Python triangle mirror

- use LSD radix sort for CPU sort, argsort, and unique

- parallelise and vectorise CPU softmax and layer_norm

- add custom Metal f32-accumulating half reduction kernels

- share spent-subgraph parts so the cut is linear

- stop running the no-op fusion pass on every backward

- read only the slots a callable's tree record depends on

### Fixed

- training batch normalization rejects a single value per channel before changing running stats

- bfloat16 on the CPU: linear, pow_scalar, rpow_scalar, add_scalar, mul_scalar and the reduction backward wrote float16 bits under a bfloat16 label — linear was off by 1.8e5 and the gradient of x ** 3 128 times too small.  bfloat16 // returned int64 with NaN as 0, and Metal's bfloat16 argmax skipped NaN
- Core ML export answered 2.0 ** x as x ** 2 (Core ML's optimizer squares a pow whose constant operand is 2, base or exponent); refused one_hot of float indices at parse time; and froze a CPU tensordot into a constant, which the tracer never recorded. matrix_power multiplies on the left, since Core ML's CPU compiler never finishes loading x @ (x @ x). Sixteen more ops export: isnan, isinf, all, any, var/std, dot, inner, outer, tensordot, mse_loss, huber_loss, trace, sort, argsort, topk, unbind
- Empty and short shapes: cumsum, cumprod, cummax and cummin died of SIGSEGV over an empty axis on the CPU; max, min, argmax and argmin over an empty axis answered ±inf or an index into nothing where the reference refuses; Metal refused max-pooling, logsumexp and argmax of an empty batch; scatter_add read past an index or src shorter than base on the CPU and Metal refused it, as it refused a short gather or scatter; Metal gathered from an empty axis; eye(3, 0) was 3 x 3. argmax() and argmin() with no dim now index the flattened tensor, as documented
- clahe raised ZeroDivisionError on an image smaller than its tile grid (a 1 x 1 image, say) and failed on an empty one; the grid is capped at the image and an empty image comes back as it is
- lucid.compile(..., dynamic=True) answered later batches with the traced one baked in — std over the batch axis scaled by the traced n/(n-1); permute, diagonal and batch_norm_eval returned the traced shape; split and roll along the batch were wrong — and aborted the process in MPSGraph for .mT.contiguous(), conv1d, the transposed convolutions, nearest resize, and a gather or scatter whose index is shorter than its input (on the static path too). Such graphs now compile per shape, or run eagerly

- the claim gate reads each worktree with its own index, not the hook's

- CPU in-place writes refuse expanded views and reach .grad

- a gradient that is another gradient is not written in place

- the pretrained-parity tool and sort's docstring use gather's new order

- gather takes a 0-d tensor dim and input=, and parses less

- writes into a saved tensor without grad are caught

- a write into a custom Function's saved tensor is caught

- compile a package once per content and reopen it

- with the cache off, the handle compiles and owns its copy

- the cache touches only its own files and leaks no lock

- save and restore state for eight engine optimizers

- DETR and MaskFormer train on Metal

- GradScaler unscales each optimizer's gradients once per step

- an autocast scope ends where its with-block ends

- nan_to_num defaults to the input dtype's extremes

- isnan / isinf / isfinite / nan_to_num answer for every dtype

- create_graph backward reads tensors as forward saw them

- requires_grad changes flip the flag in place

- rebuild an engine whose parameters' buffers were replaced

- a view over the whole tensor is a tensor of its own

- per-parameter step survives a rebuild and a state_dict round trip

- custom Function backward keeps its exception type

- GradScaler.unscale_ keeps every gradient's dtype

- refuse a gradient of another dtype, device or shape

- a write through a free-function view reaches the tensor

- sum, mean and prod keep their input dtype under autocast

- half reductions accumulate in float32

- complex isinf / isfinite / nan_to_num look at each part

- Adagrad, RMSprop centered and ASGD follow the reference

- compiled RMSprop, Adagrad and ASGD match the eager step

- dense recurrences stop slicing whole states into views

- check custom Function gradients against their inputs (CHA-97)

- differentiate n / s back to the input's size (CHA-96)

- grad by a barrier's output reads what reached its slot (CHA-112)

- module backward hooks sum every gradient a slot gets (CHA-45)

- grad fills every requested tensor at a shared node (CHA-123)

- retain_grad keeps a gradient buffer of its own (CHA-111)

- correct four closed forms that were silently wrong

- score support boundaries without inf or NaN

- keep scalar constants on the parameters' device

- binary_cross_entropy is finite at a probability of 0 or 1 (CHA-83)

- BCE-with-logits gradient at a zero logit (CHA-84)

- kl_div is finite where the target is zero (CHA-85)

- clamp class targets before every loss gather (CHA-86)

- a Metal loss target is never read back on the host (CHA-86)

- an all-ignored batch has a zero gradient, not NaN (CHA-87)

- float16 class losses sum in float32 (CHA-35)

- multilabel_margin_loss stops at the first -1 (CHA-90)

- gaussian_nll_loss takes var by the reference's rules (CHA-91)

- losses refuse an unknown reduction string (CHA-94)

- loss weight and pos_weight are buffers (CHA-88)

- the loss edge fixes survive autocast (CHA-83, CHA-87, CHA-91)

- empty BLAS extents stop exiting the process (CHA-125)

- stop segfaults on empty convs and results (CHA-125)

- a NaN matrix has a NaN SVD instead of an abort (CHA-41)

- singular or NaN Metal linalg raises, not aborts (CHA-140)

- honour UPLO in eigh, report *_ex per matrix (CHA-141)

- replay Bunch-Kaufman interchanges in ldl_solve (CHA-142)

- wide QR backward, matrix_power 0/1, cond edges (CHA-146)

- conjugate in vecdot, complex norms, honour dtype (CHA-147)

- keep postprocess and v1/v2 loss on the model device

- JEPA, DiT, DDPM and RSSM run on a Metal model

- check a node after its tensor hooks, keep retain on copy_ (CHA-151)

- scatter_set takes every dtype by width (CHA-27)

- x[key] = v and lucid.scatter overwrite (CHA-158)

- compiled optimizer steps follow eager (CHA-174-177)

- refuse gradients of tensors off the loss path (CHA-174)

- one owner of optimizer state after compiling (CHA-176)

- make xlogy and xlog1py own the 0·log convention (CHA-230)

- samplers and random_split use Lucid's RNG (CHA-180)

- seed workers, own the pool lifecycle (CHA-180..182)

- host-side draws, orphan exit, typed boundary (CHA-180)

- SGD's first momentum step starts the buffer at the gradient

- param_groups edits take effect at the next step (CHA-210)

- optimizers pickle again; kept buffers checkpoint (CHA-210)

- compiled steps follow eager SGD momentum and edit checks

- half embedding backward sums in float32 (CHA-225)

- sort and topk keep a gradient for half and complex (CHA-225)

- check returned gradients against their slot (CHA-226)

- complex matrix norms reduce through |x|, real (CHA-231)

- one LAPACK policy for solve_triangular / lu_factor (CHA-227)

- ldl_factor / lu_solve check info per matrix (CHA-227)

- integers refuse inf, positive_definite checks symmetry

- Poisson accepts rate 0, as the reference does

- NegativeBinomial accepts probs 0 and total_count 0

- Geometric accepts probs 1, as the reference does

- RelaxedBernoulli accepts probs 0 and 1

- Exponential, Gamma, Kumaraswamy include support edges

- Bernoulli KL is inf where q rules out p's outcome

- Categorical logits are normalised, as in the reference

- ContinuousBernoulli validates the parameter it is given

- Uniform refuses low >= high; its support is [low, high]

- dependent and event supports match the reference

- kl_div batchmean of a 0-d input is its sum, not an IndexError

- cosine_embedding_loss takes an unbatched pair, refuses bad ranks

- losses reduce in float32 under autocast (CE mean NaN past 65504)

- offsets, padding_idx and num_classes join the index owner (LCD-234)

- no index op reaches outside its buffer (LCD-228)

- one operand rule for the four axis scatters (LCD-228, LCD-274)

- land prints the gate's progress only when it fails

- logsumexp shifts an infinite max by 0, as the reference does

- a failing always-call forward hook no longer skips the rest

- scatter_reduce keeps input where no index lands

- Metal eigh reads the lower triangle on any MLX (LCD-287)

- declared dtypes and policy-B indices in the MPS lowering

- in-graph tensor hooks and a checked Python grad bridge

- solve family owns the RHS contract and differentiates

- batch-of-vectors RHS reading belongs to solve only

- LSTM h_n/c_n carry gradient; LSTM runs every float dtype

- reorder packed hx for GRU/RNN; LSTM review follow-ups

- scatter operands keep self's dtype; product grads at zero (LCD-288, LCD-289)

- CPU prod reduces bfloat16; index-width test follows LCD-288

- CPU kernels cover every dtype they claim (LCD-248, LCD-155, LCD-284)

- getitem/setitem normalise the key and the value once (API-02)

- a constant write cuts the gradient; review follow-ups (API-02)

- build values exactly in final dtype, leaf last (LCD-313)

- AMP kernels return input grads in the input dtype (LCD-318)

- backward(inputs=) accumulates only into the named tensors (LCD-308)

- exact jvp, differentiable hessian (LCD-303)

- index composites keep int64, broadcast, refuse a src of another dtype (API-05)

- packed helpers validate lengths, follow device (LCD-272/305)

- guard exactly what a backward reads (LCD-320, LCD-306)

- scale_grad_by_freq on the lookup node, not a weight hook

- index and statistics adapters follow the reference (LCD-336)

- registry wrappers bind advertised operand keywords (LCD-341)

- API-05b review — index guard test, unique, binder cost

- integer operands stay int32 in clip, relu, neg (LCD-338)

- a host read in a trace never bakes a constant (LCD-337)

- int32-safe constants, watched weights (LCD-337/338)

- refuse pretrained=True where no weights exist (LCD-352)

- recurrent modules refuse seq_len=0 with ValueError (LCD-311)

- validation-only host reads run under _host_check

- text heads pool tokens without host reads (LCD-363)

- recurrent modules and cells accept unbatched input (LCD-370)

- empty slices keep their autograd edge (LCD-361)

- check wholesale writes first, own GIL-free reads (MV-ENG-1)

- count BN batches after the write; integer footprints (MV-ENG-1)

- nanmedian takes each slice's own median (LCD-376)

- einsum takes the diagonal of a repeated subscript (LCD-186)

- diffusion schedules gather timesteps on device (LCD-372)

- flexible exports never bake the traced batch (LCD-362)

- tell ranged axes apart; read kept axes off the operand

- run lazy readers before a shared-buffer write (LCD-369)

- budget the shared-write reader walk; widen guard (LCD-369)

- a query with every key masked attends to nothing (LCD-129)

- whole-line digamma/polygamma, zeta tail, log1p at inf

- norm/variance own their numerics (LCD-38, LCD-39, LCD-114)

- one reading of variance args; distances and axes join owner

- a hooked module call lives only as long as its graph (LCD-167)

- dropout answers p=1 and refuses p outside [0, 1] (LCD-128)

- GRU and RNN apply inter-layer dropout (LCD-128)

- transformer layers use the activation given (LCD-128)

- every loss decides its operand dtypes at its door (LCD-366)

- codes round x * (1/s), as the reference (LCD-393)

- statistics buffers never hold the graph (LCD-188)

- LBFGS runs the reference's iteration loop (LCD-222)

- one LinAlgError for every failed factorisation (engine)

- lu/ldl kernels return LAPACK's info; one square refusal

- QAT ConvBn trains its BatchNorm statistics (LCD-394)

- land's --diff runs every collector --full runs

- xception skip blocks read their input unmodified (LCD-235)

- honour inplace=True in activations and dropout (LCD-235)

- embedding_bag honours max_norm and scale_grad_by_freq (LCD-235)

- grid_sample reflection, 5-D, bicubic; 3-D affine_grid (LCD-49)

- kernels read every operand in its own dtype (LCD-385)

- loss, grn and attention doors refuse mixed operand dtypes

- attention casts a float mask to the query dtype at the door

- record the dual transform so second derivatives are not zero

- validate arguments in the Distribution base

- forward scorer extras; doctest off the support

- probe distribution cdf off the support, report failures

- log_softmax answers NaN on rows with an infinite max

- logsumexp normalises a signed dim tuple before reducing

- engine doors refuse ranks and geometry their kernels skip

- interpolate maps samples by the reference's scale rule (LCD-48)

- per-device interpolate kernel check; one antialias (LCD-48)

- resize keeps int images; cache dense matrix (LCD-48)

- a dim on a 0-d tensor names its one notional axis

- topk takes k = 0; kthvalue of an empty axis is IndexError

- a multi-axis scatter with nothing to place is its base

- the layout, index and scatter ops take a 0-d dim too

- tril/triu/flatten/tile/all/any take the reference keywords

- every norm door refuses an integer or bool input

- Tensor(t, dtype=, device=) converts instead of dropping

- vjp and jvp default v to None, as the reference does

- ldl hermitian is keyword-only; cholesky_ex keeps partial L

- a 0-d tensor's dim 0/-1 reduces it whole; dof <= 0 warns

- v=None seeds one single-element tensor in a 1-tuple too

- cholesky_ex returns only the leading factor LAPACK defines

- the global manual_seed reads its seed through int()

- tile takes a single count, as x.tile(2) does in the reference

- family outputs inherit their task's shared output

- transformer encoder-only heads drop the decoder norm

- zoo attention runs one masked core on every path

- V-JEPA 2 predictor takes its time depth from the config

- set_timesteps moves the whole diffusion schedule

- BERT refuses a head_mask finer than one value per head

- gate runs the documented mypy and counts tools/ (LCD-317)

- engine sub-namespace stubs match the engine (LCD-402)

- unlaunder strips sections marked for any issue (LCD-315)

- probes keep a 0-d operand 0-d (LCD-391)

- edge axis resizes ctc_loss's operands together (LCD-275)

- give autograd.jvp a tangent the shape of its input

- one argument normaliser for the spatial functionals

- attention, transposed conv, pools and RNNs take reference args

- pool padding limit is kernel_size // 2 at any dilation

- adaptive pools take a zero size and refuse a negative one

- SparseAdam and LBFGS state follows a conversion (LCD-77)

- dynamic GRU, LSTMCell, GRUCell, RNNCell (LCD-190)

- float64 Bessel family at double precision (LCD-110)

- refuse a parameter short of its event rank (LCD-414)

- order-1 Bessel slope at 0 is 1/2, not 0 or NaN (LCD-110)

- from_float keeps the float module intact (LCD-190)

- fused_step skips a parameter that gets no gradient

- compiled index reads stay in range on NaN and OOB values

- bool tensors survive scatter, gather and casts

- sort and argsort of a bool tensor export

- ldl_factor differentiates its packed factor

- vjp packs like its inputs; add hvp and vhp

- jacobian and hessian take the reference's shapes

- SparseAdam updates only touched rows, checkpoints moments

- lp_pool keeps the sign of x**p; unbatched unfold/fold (LCD-415)

- float32 Bessel Y/K share the float64 domain rule (LCD-418)

- resolve a class's released surface through its MRO

- hold tensor.pyi to the runtime Tensor's methods

- interpolate reads where the reference does on both devices

- a complex value is true when either part is nonzero

- topk ties lowest index first; flip refuses dup dims

- grid_sample survives NaN, infinite and far coordinates

- CPU rotate reads its source position through index_of

- interpolate's Python positions follow the dtype rule too

- grid_sample weights come from the floored positions

- a 0-d ndarray keeps its rank under device= or dtype=

- Python dim paths follow the engine's wrap_dim rule

- glu, bool dims and index shifts follow the dim rule

- every dim argument goes through wrap_dim/distinct_dims

- activation backwards test the reference's branch condition

- a create_graph gradient requires grad only if it depends on x

- activation NaN gradients follow the reference's vector path

- pooling, conv and grid_sample keep the zero derivative

- unflatten refuses a 0-d tensor with RuntimeError

- compiled SparseAdam is lazy per row and adopts eager state

- ordering and resize emitters follow the eager rules

- quiet the f16 sort key; format the resize VJP registrar

- grid_sample composites follow the reference at far coordinates

- nearest pins kept or doubled axes only below the output line

- local_response_norm averages the window, reference padding

- read memory and cache from the engine's own MLX

- fetch_mlx failures name a remedy; load errors too

- move wide integers through gathers and scatters whole

- colliding int64 overwrites keep one whole update

- grad over a spent graph refuses, not "no path"

- record copies and byte reads made outside the ops

- record fused and custom Metal kernel outputs

- key a constant attribute by its bits, not by ==

- keep IEEE's +0 when a zero constant meets add or sub

- key a scalar argument by its type and float bits

- follow a zero splat through shape ops, keep autodiff clean

- evaluate 16-bit special functions in float32

- ContinuousBernoulli.icdf stays in [0, 1]; BSL-1.0

- stubs and docstrings bind what the runtime binds

- Tensor.to and conv sizes refuse what the reference refuses

- conv sizes read one-element sequences as the reference does

- Tensor.to binds only the reference's shapes

- guard checks Tensor; lucid stub lists only real names

- diag_embed puts the matrix at dim1 / dim2

- DiT, MeanFlow and SD forwards return ModelOutputs

- maximum/minimum split ties and pass NaN as the reference

- preserve tie/NaN grads in clamp/fmax/fmin (LCD-436, LCD-441)

- run the fused linear kernels on Metal and in half precision

- fold constants built in the call into one feed

- keep Metal factories as graph constants when folding

- fold only trace-local constants (LCD-449)

- exact //, % and fmod for every integer and float dtype

- keep max-pool indices compiled; list divmod VJP gap

- Metal integer fmod whichever way MLX rounds its quotient

- Metal integer zero divisor answers without a device sync

- view a strided tensor wherever its stride chunks allow

- exact integer pow and autocast dtype gate (LCD-43, 78)

- key cache on submodule state and honor hooks (LCD-178)

- resolve nn.init view, Haar, 0-numel, trunc_normal (LCD-187)

- batch matrix_rank with finfo eps and atol/rtol (LCD-51)

- isolate vmap per sample in auto mode and tag transforms

- 53-bit float64 draws and 64-bit randint/randperm (LCD-219)

- drop Metal host read in embedding index check (LCD-283)

- allow 0-d CPU scalar tensors with Metal operands (LCD-243)

- refuse complex distances and support complex lp_normalize

- detach shared-buffer copy aliases before writes (LCD-380)

- validate max_unpool{1,2,3}d indices via _index_checks (LCD-279)

- route submodule calls through Module.__call__ (LCD-312)

- route all MPSGraph padTensor calls via pad_or_identity

- introspect engine.pyi class stubs and check 1:1 parity (LCD-220)

- align embedding-loss labels and loss Module __init__ (LCD-250)

- handle zero input_lengths in ctc_loss without OOB (LCD-257)

- widen Metal half scatter-add and embedding_bag to f32

- support pickle and deepcopy on stepped optimizers (LCD-245)

- guard int64 mul from square_i64 and fallback fused_step

- place Adamax eps inside exp_inf max (LCD-221)

- translate std::invalid_argument to InvalidArgument

- track transform domain and shapes (LCD-397)

- hold GIL during inplace target storage swap (LCD-377)

- resolve linalg degenerate parity gaps (LCD-255)

- align shadow_alloc dispatch, promotion, and shape (LCD-346)

- normalize int shifts and dims=None in roll (LCD-348)

- match reference shapes and vjp semantics (LCD-334)

- remap session-cache executable ids to caller trace (LCD-454)

- enforce _wrap_dim and edge checks in diff, cross, quantile

- resolve dtype edge parity and 0-D backward (LCD-343)

- expose C++ graph edges to Python cyclic GC (LCD-392)

- save embedding_bag weight only for mode=max (LCD-349)

- run half op-math mixed pairs in f32 (LCD-344)

- support f16/bf16 params in CPU optimizer kernels (LCD-71)

- preserve _apply grad, autocast clip_grad, InstanceNorm stats

- resolve in-place promotion, copy_, einops, windows, PathLike

- handle ndtri/bessel boundaries and f16 i0 overflow

- make AMP autocast state per-device (LCD-70, LCD-120)

- enforce detect_anomaly NaN check and create_graph grad set (LCD-52, LCD-81)

- add compile and CoreML emitters for fmod/remainder

- resolve LCD-165, LCD-172, and LCD-184

- support unbatched inputs, lp_pool ceil_mode, Transformer API

- resolve empty stride/overlap, frexp, grid_sample, unique

- preserve Parameter/storage in save/load and Tensor(x) grad

- resolve LCD-193, LCD-198, LCD-199, LCD-200, LCD-212, LCD-215

- resolve complex vdot, func.jvp, gammainc, ExpFamily.entropy

- resolve scatter, factory dtypes, and _accumulate_grad

- fused_step scaler, topk, subnormals, grid_sample

- serialization containers, engine scopes, and ws doctor

- resolve LCD-116, LCD-319, LCD-321, LCD-330/69, and LCD-340

- resolve GC hook holders for registered node subclasses

- report and clear only what a GC wrapper owns alone

- own the einops grammar in Python (LCD-189)

- GPU multi-axis scatters only via the guard (LCD-462)

- pow is ForceFP32 again; integers stay exact (LCD-462)

- synchronize raises the eval failures it hit (LCD-462)

- a LucidError from synchronize carries the count too

- give yolo_v3_tiny its own per-scale prior table

- check per-stage and per-image lengths at the boundary

- save Metal views by their own values (LCD-460)

- keep the signed zero of a singular CPU det (LCD-301)

- keep the sign of erfinv(-0) on the CPU (LCD-389)

- name the GPU device "metal" in engine errors (LCD-307)

- rebuild a half BatchNorm's running var in float32 (LCD-122)

- let fill_ write a view whose elements overlap (LCD-28)

- let fill_ write an overlapping Metal view too (LCD-28)

- refuse a write only through a view of a grad leaf (LCD-76)

- keep shadow_alloc local to the thread that opens it

- type the sys.modules scan as object, not ModuleType

- route every requires_grad setter through _impl_with_grad

- exact topk selection on -inf, int32 and argmax extremes

- lp_pool norm_type=inf is max pooling of |x| again

- regenerate the stale NAMES table

- a NumPy scalar operand is the Python number it holds

- type check_source_rules under mypy --strict

- fractional_max_pool of an empty batch is an empty result

- regenerate the NAMES table after LCD-460

- judge the strict-zip flips outside the zoo (LCD-470)

- refuse unpaired slices, lengths, corners and ranks (LCD-470)

- step a strided parameter through its own elements

- take jvp one element at a time without graph mode

- attach jvp results where the reference does

- bind Tensor at run time; run the Adagrad example

- split refuses sizes that do not sum to the axis (LCD-490)

- write BatchNorm's running stats into their own elements

- import sampling's private grid helpers under private names

- probe each op with its own question

- give split a size every probed axis takes

- let .data be assigned, keeping the tensor (LCD-478)

- carry requires_grad and dtype as the reference does (LCD-486)

- let no always_call hook error mask the forward error (LCD-464)

- one pass from all roots, with per-node release state

- barrier slots per pass; module hook and Function gaps

- show node-saved tensors to the cyclic collector

- sever roots one by one; keep a leaf root's AccumulateGrad

- a node's kept values count by slot and by its own members

- keep every saved slot through keep_*; check it class-wide

- pad SDPA head dims MLX does not fuse (LCD-498)

- in-place ops keep the target's dtype under autocast

- write module buffer updates in place, not by rebinding

- report no grad_fn for a leaf (LCD-499)

- cast every module tensor through Tensor.type (LCD-499)

- check shapes on an assign load, via each loader (LCD-499)

- advance the BatchNorm counter in place (LCD-503)

- write a compiled step's outputs into the target's elements

- retrace a compiled step after the model's tensors change

- split family keeps the reference's preconditions (LCD-495)

- work out Metal view strides without a CPU replay (LCD-462)

- correctly round f64 division and f32 sqrt and reciprocal

- widen CPU half BatchNorm eval to float32 (LCD-487)

- norm layers share one base; reset, momentum=None (LCD-502)

- lazy layers materialise where they were moved (LCD-502)

- a 0-d slot loads a shape-(1,) checkpoint entry (LCD-504)

- the OG tagline names Apple Silicon, not the old stack

- absolute URLs name the real host, base path and page

- the landing install command names the lucid-dl distribution

- a tensor's shape is concrete; one numel rule (LCD-518)

- float-valued unary ops take an int at the default float

- write_state reads a value from its first element (LCD-517)

- only a cumulative BatchNorm is set aside (LCD-521)

- ctc_loss and CPU eval batch_norm survive the autocast table

- one owner applies a WIDEST row across all operands (LCD-500)

- cosine_similarity promotes mixed inputs and applies its row (LCD-500)

- CPU batch_norm_eval keeps a half input again (LCD-500)

- lstm_cell row; bilinear checks the bias device (LCD-500)

- local_response_norm, kl_div, LSTMCell apply their rows once (LCD-500)

- attention applies its LOWER row to Q, K, V and the mask (LCD-500)

- a real tensor never takes a phantom; phantoms inert outside

- a phantom gradient keeps its device

- clamp_ promotes and refuses as add_ does (LCD-519)

- smoke builds CompiledModule from a live model (LCD-532)

- a removed symbol's cells are REMOVED, not LOST (LCD-532)

- each device and spelling gets its own operands (LCD-532)

- an in-place clamp's tensor bounds shrink with it (LCD-532)

- Metal views read and report their storage (LCD-512/513)

- Metal view writes reach what the CPU's do (LCD-512/513)

- drop the Metal reshape copy-on-write; pin LCD-535

- narrow compile/_optim/compiler.py H4 exemption to state_dict

- remove Accelerate dependency and #undef nil from core/Half.h

- unify pinv non-finite SVD policy in CpuBackend::pinv_one

- keep Core ML int32 divmod on native 32-bit BNNSGraph CPU path

- fold InstanceNorm running stats under a tracer (LCD-529)

- keep Metal view links consistent across .data and detach_

- redraw RNG feeds before resolving Metal view families

- use IEEE-754 loop for vdiv_f32 instead of vDSP_vdiv

- divide by count in mean forward and backward

- route trig and hyperbolic kernels through libm

- widen half mean backward division and guard empty i64

- support half, narrow-int, and complex in histc and nonzero

- promote mixed dtypes in composites and align dtype edge cases

- cast eligible LSTM operands under autocast per cell policy

- wire PowScalar and RPowScalar through promote_for_schema

- export all lucid.__all__ symbols in lucid/__init__.pyi

- fix IndependentTransform Jacobian reduction and batched Wishart KL

- align LazyInstanceNorm defaults, instance_norm buffer check, and type_as device

- treat 0-d integer tensor indices as basic int view indices

- refuse self-overlapping parameters atomically before stepping

- normalize numpy scalars through as_number and set __array_priority__

- check Cholesky positive-definiteness across mixed batches

- preserve late group in ChainedScheduler and broadcast 1-channel Normalize

- propagate requires_grad and refuse backward on unique and unique_consecutive (LCD-483)

- run ModuleInputHookNode when pre-hook drops all output grads

- check device in _is_opmath_operand and answer _lifts(BOOL, BOOL) as False

- resolve Tensor PEP 649 annotations to builtins instead of injected cast methods

- add Tensor._version, det signed zeros, and Metal leaf base

- align branch gradients, create_graph retention, and dim/LRN validation

- scan C/C++ headers in jscpd, combine rebaseline merges, and refuse raises

- sever freed frontier and release node-owned saved members

- preserve float32 subnormals in Metal frexp and ldexp

- preserve non-dense CPU view strides across in-place writes

- C++ Embedding scale_grad_by_freq and tensor-hook compile gate (LCD-171)

- amax/amin keepdim, 0-sized matrix_norm, and int64 prod precision (LCD-56)

- refuse negative sizes and infer unflatten -1 (LCD-528)

- guard CPU scalar dispatch on phantom and sub-shape scatter

- compute Metal half batch_norm_eval and GRN in float32

- de-alias self-matmul to avoid BNNS compiler hang (LCD-20)

- wire engine SchemaGuard and AmpScope for linalg, fft, and nn

- wire Python composite autocast entries and F unary int inputs

- track allocation frame across CPU block views (LCD-517)

- report root allocation in untyped_storage and empty slices

- close the TVM parity gaps against the released code

- pair TVM's EMA parameters by name, not by position

- resolve the CodeQL findings in the docs site

- evaluate TVM's EMA averages as update_ema writes them

- give TVM's factories their parameter count as a literal

- keep coatnet's rel_bias intact across resolutions

- leave a marked input to Function.apply alone

- keep a registered name's slot when it is assigned again

- shadow the compressed weight rather than assign it

- route container index assignment through setattr

- give late param groups the reference's LR schedule

- check composite scheduler children before changing state

- take composite children as a Sequence and refuse atomically

- run a step through a custom Function's backward eagerly

- diff-cover that never measured is not low coverage

- a coverage run that failed is not "nothing to measure"

- touched test files that run no test have nothing to measure

- release a dropped graph by a worklist, not recursion

- drop a node's hooks before its edges; slim release tests

- make pow exact where the reference is, on Metal and CPU

- give every device the reference's pow formulas

- keep ldexp/frexp gradients exact at f32 subnormals on Metal

- hold scatter_reduce's result weakly so a forward frees it

- one default stream for every draw that names no generator

- put trig kernels back on vForce, post-fix the exact edges

- move the tree version on every tensor-registry write

- retrace when a traced tensor or module is replaced

- see a replacement made before the first compiled call

- record the tree again after a replacement notice

- give TimestepEmbedding's MLP the layer's own dtype

- name the attention operand whose dtype or device differs

- detection and segmentation forwards keep the input dtype

- CrossViT, EfficientFormer and Swin keep a half input half

- generative forwards draw and embed in the model's dtype

- world models start their unroll in the parameters' dtype

- Stable Diffusion, DIAMOND and Genie keep the model dtype

- Stable Diffusion's sampler and DIAMOND's rollout keep the dtype

- Function frees saved outputs, records no forward graph

- pin LCD-602, type the saved record, note the alias gap

- refuse a bad index_* or put index at the op that was called

- check_format cannot check without a clang-format that runs

- warn when a scheduler steps before its optimizer

- keep the decode adapter alive through the step's key

- composites take their autocast dtype once, at their entry

- run a call that needs gradients eagerly

- time compiled forwards under no_grad

- see a factory's grad leaf; skip the check on eager calls

- save_compiled says why there is nothing to save

- odd sides pool with floor, one index per grid

- build the pad mask per sample so a batch can pad

- refuse another resolution by name

- build the shared index untraced, bound it by bytes

- sample in the model's dtype across the generative zoo

- ungated DiT block and PlaNet planner keep the model dtype

- DiT training noises from a float32 alpha-bar table

- Score-SDE likelihood sums wide; SDE dtype follows the state

- a compiled step returns its inputs' gradients

- compiled_step and auto-segments add gradients as eager

- type the autoseg probe's arguments as what they are

- `Optimizer.zero_grad(set_to_none=False)` and `Module.zero_grad(set_to_none=False)` zero each existing gradient in place, so a tensor read from `p.grad` earlier reads zeros too. A gradient from `backward(create_graph=True)`, or an assigned tensor that requires grad, is replaced by new zeros instead, and the tensor it came from is left untouched (LCD-546).

- `clip_grad_norm_`, `clip_grad_value_` and `GradScaler.unscale_` write into the existing gradient instead of replacing it. A gradient from `backward(create_graph=True)` is still replaced, so the next optimizer step reads it (LCD-546).

- `Module.to()` / `.float()` / `.type()` that change nothing keep every parameter, gradient and buffer as the same tensor, and no longer make a compiled module trace again on its next call (LCD-601).

- TVM converter reads the compiled release pickles

- TVM and MeanFlow refuse out_channels != in_channels

- TVM converter refuses pre-2.6 weights-only loaders

- each loss takes its autocast row at its entry

- pairwise_distance and logsigmoid keep a half input's dtype

- a half grid_sample composite samples in float32, rounds once

- keep the loss entry private and let a bad call raise its own

- refuse an int8/int16 index at the key, under its op

- Tensor-typed free-fn signatures, -1 in broadcast_to, real(x)

- index_put_ takes the index_put autocast row

- one owner for in-place draws; integer draws fit the dtype

- swin builds its shifted-window mask outside any trace

- DDPMScheduler moves its tables outside any trace

- fixed-size families refuse another input size by name

- TVM averages restart on load and copy without reinit

- build TVM's averages outside any active trace

- RealNVP running stats reach a compiled step

- TVM counts its loads instead of holding the wrapper

- zeta and polynomials take the reference's operand forms

- vander puts x^0 first, as the reference does

- 2-D transforms take an int dim, fftfreq takes requires_grad

- refuse a non-number or non-finite polynomial degree

- free-function method twins read the free function's tables

- to() reads the tensor class at the call, not from its injector

- trace forms read operands through graph-carrying copies

- key and watch what a compiled call reads by identity

- a decode step that needs gradients runs eagerly

- the per-call callable check never dereferences a dead model

- watch the state of every module a trace reaches

- a segment's trace watches its buffers for host reads

- learn a slot only if it held the tensor before the trace

- gcd/lcm broadcast, and take only integer tensors

- gcd/lcm follow the binary-op device rule, promote, and wrap

- pair every weight average with its live network by name

- vjepa2 sincos table and DDIM tables follow the input

- every generative config refuses an output width that misfits

- converters refuse a source key no rule covers

- save_safetensors's stub takes a Mapping, as the runtime does

- build the sincos table in float64 on the CPU, as main did

### Changed

- Every generative config refuses an `out_channels` its network cannot produce: VAE, VQ-VAE, NCSN, Score SDE, DIAMOND, Stable Diffusion, the PlaNet/Dreamer world models, NICE, and DDPM. DDPM accepts `in_channels`, or `2 * in_channels` with `learn_sigma=True`, so a `learn_sigma=True` override needs `out_channels=6`, as DiT already required; the ImageNet-64 preset states `out_channels=6`. `NICEConfig` defaults to 1 channel and refuses others; before, it replaced any value silently (LCD-631).

- I-JEPA, V-JEPA, V-JEPA 2, DreamerV2, DreamerV3 and TVM pair their target/EMA networks with the live network by parameter name through one helper. A re-assigned submodule no longer mixes the wrong tensors (LCD-635). V-JEPA 2 without RoPE runs on Metal, and a standalone `DDIMScheduler` moves its tables once (LCD-639). `save_safetensors` takes any `Mapping[str, Tensor]`. The weight converters refuse a source key no rule covers, instead of dropping it (LCD-630).

- **Breaking:** `lucid.equal(a, b)` returns a single Python bool, as the reference's does: True only when the shapes match and every element is equal at the promoted dtype (NaN equals nothing). For the elementwise comparison use `lucid.eq` or `==` (LCD-633).

- `lucid.gcd` / `lcm` broadcast and follow the binary-op device rule. They take only integer tensors (an integer beside a bool promotes), refuse floats and Python numbers, and wrap on overflow exactly as the reference does. `lucid.isreal` is now False where the imaginary part is nonzero. 39 more functions are public in `lucid.__all__` (gcd, lcm, put, copysign, ldexp, frexp, amax, amin, std_mean, var_mean, histogram, cov, cdist, logdet, multinomial, poisson, …). Tensor gains `bfloat16()`/`short()`/`char()`/`cfloat()`/`cdouble()` (`byte()`/`chalf()` refuse) and methods for adjoint, angle, conj, fmax, fmin, moveaxis, nanmean, nansum, rot90, swapdims, vdot and others. `lucid.Callable` is removed (LCD-641, LCD-633, LCD-634).

- `lucid.compile` keys and watches what a compiled call reads by identity. A call whose input is a tensor the model holds (a parameter or buffer, `m.weight.contiguous()`, an attribute, a closure's or a global's tensor) gets an executable of its own. Before, a later call with another tensor of the same shape silently ran with the model's tensor in its place (LCD-629). Modules reached as module-level globals are watched (LCD-599). A plain tensor attribute the forward reads is seen when it is replaced (LCD-606). `compiled_decode_step` runs eagerly in grad mode when it reads a tensor that requires grad (LCD-618). `make_step(segments=K)` no longer doubles the gradient of an input that is its own parameter, and a forward that keeps its input no longer retraces on every call.

- **Breaking:** `lucid.linalg.vander` puts the powers in increasing order by default (`x^0` first), as the reference does. `vander([1, 2, 3])` is now `[[1, 1, 1], [1, 2, 4], [1, 3, 9]]`; pass `increasing=False` for the old order. An integer input returns exact `int64` powers, where it returned `float32`. A `float16`/`bfloat16` input keeps its dtype. A 0-d input is read as a vector of one. A bool input raises `TypeError`. A complex input keeps its imaginary part on Metal, and raises `NotImplementedError` on CPU until the CPU cumprod gains complex support (LCD-431, LCD-637).

- **Breaking:** the orthogonal polynomials in `lucid.special` (Chebyshev T/U/V/W and their shifted forms, Hermite H/He, Legendre P, Laguerre L) return the zero polynomial for a negative degree, as the reference does. They take `n` as a tensor of per-element degrees, broadcast against `x`, and accept a Python number for `x`. A float degree is truncated toward zero. They refuse a non-number degree (`TypeError`) and a NaN or infinite one (`ValueError`). `lucid.special.zeta` and `xlog1py` take a Python number for either operand. `lucid.fft.fft2`/`ifft2`/`rfft2`/`irfft2`/`hfft2`/`ihfft2` take a single int `dim` and `s`. `fftfreq`/`rfftfreq` take `requires_grad` (LCD-431).

- DiT, MeanFlow, TVM, LeNet-5 and the VAE raise `ValueError`, naming the built and received sizes, for an input size they were not built for, instead of an engine `ShapeMismatch`. This includes off-by-one sizes that used to answer silently with an output of the built size (e.g. 9×9 into an 8×8 DiT, 33 px into a 32 px VAE). HVAE `encode` refuses another size too (LCD-625).

- `TVMForImageGeneration`: the EMA networks restart from weights loaded into the network, pair with it by name, are built without re-running the spectral init (6.4 s → 0.2 s on a 33M config) and outside any active trace, and `update_ema` evaluates once per call (about 5× faster on Metal). A compiled RealNVP training step updates its flow batch-norm running statistics (LCD-552, LCD-600).

- `Tensor` gains the out-of-place twin of every in-place method: 37 names such as `expm1`, `lgamma`, `xlogy`, `addbmm` and `frexp`, plus `Tensor.real` / `Tensor.imag` (views with setters; `x.real is x` for a real tensor), `Tensor.normal_` / `Tensor.uniform_(from_=0, /, to=1)`, and `lucid.randint_like`. `lucid.eval` is public and raises `TypeError` for an argument that is not a Tensor (LCD-547, LCD-613).

- `inspect.signature` of the registry free functions (`lucid.contiguous`, `lucid.detach` and 68 more) shows `Tensor`, not the engine type. `x.expand(-1, n)` raises for a `-1` in a new leading dim, as the reference does. An int8/int16 index raises `IndexError` naming `x[i]` / `index_put`, where it used to raise a `LucidError` naming `index_select` (LCD-547, LCD-611).

- `randint`, `randint_like` and `randperm` refuse a range the result dtype cannot hold (it used to wrap or overflow silently) and warn where a floating dtype's integers stop being exact. `randperm` refuses `dtype=bool`. `randint_like(x, low=n)` with no `high` raises `TypeError`. `nn.init.uniform_` / `normal_` draw through `Tensor.uniform_` / `normal_`, giving the same values for real dtypes, and complex `normal_` now puts the mean on both parts. `uniform_(a, a)` advances the RNG stream like any other bounds (LCD-547).

- Under autocast, every `nn.functional` loss with a policy-table row applies it once at its entry, casting `weight` / `pos_weight` with it. `reduction="none"` now returns float32 for a half input, as the reference does. Losses with no row no longer widen. `F.pairwise_distance` and `F.logsigmoid` keep a float16 input's dtype. A half `F.grid_sample` on the bicubic, 5-D and reflection paths computes in float32 and rounds once. `lucid.nn.functional.activations` moved softmax/distance/shrinkage functions into private modules: their `__module__` changed, their import paths did not (LCD-614, LCD-616).

- Swin builds its shifted-window attention mask, and `DDPMScheduler` moves its schedule tables, outside any active trace, so a Core ML export or compiled step records the same graph on its first call as on later ones (LCD-627).

- `TVMConfig` and `MeanFlowConfig` raise `ValueError` when `out_channels != in_channels`, instead of failing later with a shape mismatch in forward or generate (LCD-620).

- `tools/convert_weights`: the TVM converter now reads the published checkpoints, which are compiled `OptimizedModule` pickles; before, it recovered 0 tensors. It refuses any pickle global outside an exact allowlist, loads nested storages weights-only, and refuses to run on a reference framework older than 2.6 (CVE-2025-32434). The conversion engine refuses source keys a recipe raises `UnknownSourceKey` for, instead of dropping them (LCD-619).

- `LBFGS.zero_grad` honours `set_to_none` like every other optimizer: `set_to_none=False` now zeroes the gradients in place instead of dropping them (LCD-546).

- `lucid.compile.fused_step` raises `RuntimeError` when given an input that requires grad, on every path including its eager fallback. Its loss has no `grad_fn`, so no gradient could reach the input. Detach the input, or train a compiled head on an eager trunk with `make_step`, which now returns input gradients. `compiled_step` now adds into `.grad` as `loss.backward()` does: frozen parameters get no gradient, unreached ones get `None`, and the input gets its gradient (LCD-617).

- ViT raises `ValueError`, naming the built and received sizes, for an input whose patch grid differs from the one it was built for. This includes inputs with the same patch count on another layout (e.g. 16x64 for a 32x32 build), which used to answer silently with the position table on the wrong layout (LCD-554).

- EfficientDet raises `ValueError`, naming the input and the sizes to pad or resize to, for a side its BiFPN cannot fuse (the stride-8 map must be a multiple of 16). This includes sides of 8 px or less, which used to answer silently through size-1 broadcasts (LCD-554).

- CoAtNet's transformer stages no longer register an unused `pool` submodule. The relative-position index is one shared table per (grid, device), built outside any trace and capped at 256 MiB in total, instead of a copy per block. `state_dict` is unchanged (LCD-554).

- Score-SDE `log_likelihood` is reported at float32 or wider: it sums over every dimension, so a half-precision answer would overflow. `SDE.prior_sampling(shape, device, *, dtype=None)` takes the draw's dtype, and `marginal_prob`'s standard deviation takes the state's dtype, as its mean does (LCD-597).

- Generative models draw their start noise in the model's dtype: a float64 model now samples float64 noise instead of widened float32 draws, so its samples differ from before (LCD-597).

- `lucid.compile`: a call in grad mode that reads a tensor with `requires_grad=True` (a model with trainable parameters, eval mode included, or a forward that makes a grad leaf) now runs eagerly, so `backward()` works. Before, it returned a result that was silently cut from the graph. To keep the compiled path, run inference under `lucid.no_grad()` / `lucid.inference_mode()`, and train with `make_step` / `fused_step`. `save_compiled` saves only an executable that has run, and says to call under `lucid.no_grad()` otherwise (LCD-582).

- **Breaking (2026-10-11 wave).** Every change below makes Lucid match the reference; read this list before upgrading:
  - **Compiled functions no longer freeze values read or moved outside the ops (LCD-345).** A compiled function that moves a traced tensor across devices (`.to("cpu")`, `lucid.metal.to_shared`), reads its values (`.tolist()`, `.numpy()`, `pickle`, `copy.deepcopy`, `lucid.save`, `__dlpack__`), or calls `lucid.metal.run_kernel` or the fused linear kernels (`nn.FusedLinear` at inference) now runs eagerly with a `CompileFallbackWarning`. Before, it compiled and returned the first call's values on every later call. Core ML export of such a forward now raises `UnsupportedOp` instead of baking the example's values in. ABI 25.
  - **macOS 26.2 and a bundled MLX (LCD-292).** The engine links its own pinned MLX 0.32.3, renamed to `liblucid_mlx.dylib`/`liblucid_jaccl.dylib` and shipped in the wheel (~75 MB). It no longer loads the user's `mlx`. Any installed `mlx` version now coexists, and `pip install lucid-dl[mlx]` (mlx ≥ 0.32.0) is only needed for interop. `import lucid` raises ImportError on macOS earlier than 26.2, the minimum of MLX's binaries; the wheel tag still reads `macosx_26_0`, because pip has no minor-version tags. `lucid.metal` reads memory and cache from Lucid's own MLX instance and no longer imports `mlx`. Source builds fetch the pinned wheel into `~/Library/Caches/lucid/mlx-metal/` (`tools/fetch_mlx.py`; set `LUCID_MLX_DIST_DIR` to build offline). ABI 24.
  - `F.local_response_norm` and `nn.LocalResponseNorm` divide the window sum by `size` (a mean of x², as the reference does) and reach `size // 2` channels below and `(size - 1) // 2` above. Every LRN output changes (about 1e-3 at the default alpha), ZFNet included. `nn.LocalResponseNorm` no longer raises for an even `size` and promotes integer input (LCD-440).
  - `lucid.argsort`, `Tensor.argsort` and the indices of `lucid.topk` are int64 on CPU and Metal; they were int32 (LCD-249).
  - `linalg.vector_norm` / `matrix_norm` / `norm`, `cdist` and `F.normalize` refuse integer and bool input with `DtypeMismatch`. Before, the result dtype depended on `ord`, or the call raised NotImplementedError (LCD-384).
  - `linalg.ldl_factor` / `ldl_factor_ex` take `hermitian` keyword-only, defaulting to False (passing it by position raises TypeError; LCD-395, LCD-410). `Generator.seed()` is now the reference's reseeding method (reseeding from OS entropy and returning the new key); read the key with `initial_seed()` (LCD-374, LCD-410). A variance divisor ≤ 0 now warns "degrees of freedom is <= 0".
  - `F.interpolate` raises ValueError for `align_corners` with nearest / nearest-exact / area, and for `recompute_scale_factor=True` with `size=`. `transforms.functional.resize(antialias=True)` delegates to `F.interpolate`, so an upscale-only bicubic resize now uses the a=-0.5 antialias filter (LCD-48).
  - Conv, conv-transpose, pool and unfold/fold refuse zero or negative stride/kernel/dilation, negative padding, and `output_padding ≥ max(stride, dilation)`. Pool padding over `kernel_size // 2` is refused at every dilation. Conv padding strings are case-sensitive: `padding="SAME"` raises (LCD-396, LCD-405).
  - `nn.GRU` / `nn.RNN` parameters are `{weight,bias}_{ih,hh}_l{k}[_reverse]`, as for LSTM, instead of `cell_l{k}.*`. The `cell_l*` submodules, and hooks on them, are gone; old checkpoints still load (LCD-135).
  - Zoo:
    - The GoogLeNet backbone returns `BaseModelOutput(last_hidden_state=…)`; it used to put the feature map in `logits`.
    - GPT / GPT-2 / Transformer sequence and token classifiers return `SequenceClassificationOutput` / `TokenClassificationOutput`.
    - `transformer_base_cls` / `transformer_base_token_cls` drop the unused decoder LayerNorm (2 state-dict keys).
    - YOLO v1 matches with its decoder's boxes, so its loss values change.
    - Detectors return int64 labels (LCD-203, LCD-204, LCD-211).
  - `quantization.quantize_dynamic` also quantizes GRU, LSTMCell, GRUCell and RNNCell by default, as the reference does; a type named in `qconfig_spec` with no dynamic form stays float with a UserWarning (the reference is silent) (LCD-190).
  - Distributions with event-shaped parameters (Dirichlet, Categorical, OneHotCategorical, RelaxedOneHotCategorical, Multinomial, MultivariateNormal, Wishart) refuse a parameter with too few axes with ValueError at construction, even with `validate_args=False` (LCD-414). `signal.windows.kaiser` float32 values can move by about 1 ulp; the peak is now 1.0 instead of 1.0000002 (LCD-110).
  - `lucid.autograd.vjp(f, x, v)` with a single tensor `x` returns its gradient as a tensor, not a 1-tuple; an input the outputs don't reach gets zeros instead of `None`; `strict=True` is enforced in vjp/jvp/jacobian/hessian. `jacobian` blocks have shape `out.shape + x.shape` (were `(numel(out), numel(x))`) with one block per output instead of concatenated rows, and `hessian` blocks are `x_i.shape + x_j.shape`. Migrate `y, (g,) = vjp(f, x, v)` to `y, g = vjp(f, x, v)`. Two misuses fail silently instead of raising, so check for them: `vjp(...)[1][0]` with an input of shape (n, …) now returns its first row, and `(g,) =` with an input of shape (1, k) drops the leading dimension (LCD-409).
  - `optim.SparseAdam` is lazy, as in the reference: each step updates only the rows (dim-0 slices) whose gradient holds a nonzero, so an embedding row absent from a batch no longer keeps moving on its old momentum. There is one step count per parameter, and the moments are now checkpointed (LCD-416).
  - `F.lp_pool1d/2d/3d` and `nn.LPPool*d` pool `x**p` with the sign kept, as the reference does. An odd or fractional `norm_type` on signed input gives a different answer than before; pool `lucid.abs(x)` for the old `|x|`-norm behaviour. `norm_type=inf` now means max pooling of `|x|` (LCD-415).
  - I-JEPA / V-JEPA mask sampling draws one seed from Lucid's generator and samples on the host, so a given `lucid.manual_seed` yields different (still deterministic) masks than earlier releases; `DiTModel.forward` and `MeanFlowModel.forward` return `DiffusionModelOutput(sample=…)`; `StableDiffusionForImageGeneration.forward(images, context, timestep=None)` is now a training step returning `StableDiffusionOutput(loss=…)` instead of aliasing `generate()`, and `generate()` returns `GenerationOutput(samples=…)` (LCD-411).
  - `squeeze` refuses an out-of-range dim (IndexError) and a duplicated dim (ValueError); a bool `dim=True` is refused with TypeError by the reductions, `squeeze`, `F.normalize`, `linalg.vector_norm` and `roll`. `F.glu` refuses an odd halved dim. `lucid.roll(x, shifts)` without `dims` rolls the flattened tensor. `F.normalize` accepts a tuple, list or None for `dim` and now lives in `lucid.nn.functional.normalization` (LCD-406).
  - Engine `Validator::ndim` failures and the group_norm / dropoutnd / fold geometry errors raise ShapeMismatch / InvalidArgument (still LucidError subclasses); they used to raise a bare LucidError (LCD-396).
  - **~150 public signatures in `lucid.*`, `Tensor`, `nn.functional` and `nn` now match the reference's parser with no deprecation period (LCD-410, LCD-421).** Three positional calls silently change meaning: `var/std(x, dim, b)` reads `b` as `unbiased` instead of `keepdim`; `F.max_pool{1,2,3}d` swaps its 6th and 7th positional arguments to `(..., ceil_mode=False, return_indices=False)`; and `x.to(d, False, True)` now copies (`to(device, dtype, non_blocking=False, copy=False)`). Parameter names and positional/keyword rules match the reference across elementwise, reduction, indexing, shape, BLAS and predicate ops (`input` for `x`/`a`/`t`; `input, other` for binary ops; `pow(input, exponent)`; `mm/bmm(input, mat2)`; `tensordot(a, b, dims=2)`; `split(tensor, split_size_or_sections, dim=0)` vs `Tensor.split(split_size, dim=0)`; `where(condition, input, other)`; `take(input, index)`; `searchsorted(sorted_sequence, input, *, right)`; `bucketize(input, boundaries, *, right)`; `broadcast_to(input, size)`; `tril/triu(input, diagonal=0)`; `flatten(input, start_dim=0, end_dim=-1)`; `tile(input, dims)`; `gather(input, dim, index)` only; positional-only `from_numpy`/`is_tensor`/`is_storage`/`set_default_dtype`/`set_num_threads`/`set_num_interop_threads`; `as_tensor(data, *, dtype, device)`; free `permute/reshape/expand/view/tile/flip/broadcast_to` take one int sequence while the `Tensor` methods also spread varargs; `ConvTranspose*` / `LazyConvTranspose*` take `padding_mode="zeros"` before `device`). `diag_embed` places the matrix at `dim1`/`dim2` instead of ignoring them.

- **Breaking (2026-10-15/16 range, LCD-410 follow-ups).** Every change below makes Lucid match the reference unless noted:
  - `lucid.full(size, fill_value)` without `dtype` takes the fill's dtype: int → int64, bool → bool, complex → the default complex dtype. It always gave the default float dtype; pass `dtype=lucid.float32` for the old result (LCD-319).
  - `requires_grad=True` on an integer or bool tensor raises RuntimeError ("only Tensors of floating point and complex dtype can require gradients") from every factory, `Tensor(...)`, `requires_grad_()`, the `.requires_grad` setter and `nn.Parameter` (whose default is `requires_grad=True`); it was accepted. Keep integer state in a buffer or `nn.Parameter(t, requires_grad=False)` (LCD-330, LCD-69).
  - `Tensor.view_as(other)` is `view(other.shape)`: it never copies and raises RuntimeError ("use .reshape(...)") when the strides don't fit; it used to copy silently. Use `reshape_as`. On Metal, a reshape/flatten that had to copy no longer writes in-place edits back into its base (LCD-116).
  - `distributions.kl_divergence` raises NotImplementedError for a pair with no registered closed form, StudentT‖StudentT included; it used to return a one-sample `rsample` Monte Carlo estimate. Dispatch picks the most specific registered pair and warns RuntimeWarning when the match is ambiguous; 40 reference pairs were added and Cauchy‖Cauchy is closed form. Register your own pair with `@register_kl` (LCD-54).
  - Positional order now matches the reference, so pass these by keyword (LCD-443):
    - `optim.Adagrad(…, weight_decay, initial_accumulator_value, eps)` swaps its 5th and 6th arguments.
    - `PolynomialLR(…, power, last_epoch, verbose, eta_min)`: `eta_min` was 4th.
    - `ReduceLROnPlateau(…, patience, threshold, threshold_mode, cooldown, min_lr, eps, verbose)`: `verbose` was 5th.
    - In `nn.TransformerEncoderLayer` / `TransformerDecoderLayer(…, dropout, activation, layer_norm_eps, batch_first, norm_first, bias, …)` and `nn.Transformer(…, dropout, activation, custom_encoder, custom_decoder, layer_norm_eps, batch_first, norm_first, bias, …)`, `attention_dropout` (formerly right after `dropout`) is keyword-only at the end.
  - `ReduceLROnPlateau` measures improvement relative to the best value by default (`threshold_mode='rel'`, `best * (1 ∓ threshold)`); it used to subtract `threshold`. Pass `threshold_mode='abs'` for the old rule. LR changes no larger than `eps` are skipped. `ChainedScheduler` raises ValueError for an empty list or for schedulers on different optimizers (LCD-443).
  - In-place arithmetic (`+=`, `-=`, `*=`, `/=`, `**=`, `add_`/`sub_`/`mul_`/`div_`/`pow_`/`maximum_`/`minimum_`) keeps the target's dtype. A wider result of the same kind is cast back (`f16 += f32` stays float16), and a result the target can't hold raises RuntimeError "result type X can't be cast to the desired output type Y" (`int += 1.5`, `bool *= 2`, `f32 += c64`). The operators used to rebind the tensor to the promoted dtype.
  - `F.embedding` / `F.embedding_bag` / `nn.Embedding*` no longer read Metal indices back to the host. An out-of-range index gives a NaN row (0 for an integer table) instead of IndexError; CPU still raises (LCD-283).
  - RNG: one seed gives different values than 3.15.5 for the following. Float32, half and Metal `rand`/`randn` are unchanged (LCD-219).
    - `randint` and `randperm` on CPU and Metal (64-bit draws; int64 permutation keys), and therefore DataLoader shuffling, `random_split`, `WeightedRandomSampler` and worker seeds.
    - CPU float64 `rand`/`randn`/`uniform_`/`normal_`, which now carry 53 random bits (moves of about 5e-8 / 1e-6).
    - Rarely, CPU bernoulli/dropout masks.
  - `lucid.histogram`'s `bins` defaults to 100 (was 10), and `range`, `weight` and `density` are keyword-only (LCD-410).
  - `//`, `%`, `fmod` and `remainder` are exact for every dtype; integer `//` used to round through double. An integer division by zero raises on the CPU; Metal returns `a // 0 == -1` and `a % 0 == a` without a host sync. Bool and complex operands raise NotImplementedError (LCD-159).
  - Integer `pow` stays exact. On the CPU a negative integer exponent raises (it truncated: `2 ** -1 == 0`), and so does a scalar exponent that overflows the dtype (`int8 ** 200`). Autocast no longer casts float64, complex, integer or bool inputs (LCD-43, LCD-78, LCD-343).
  - Autocast state is per device: `autocast("metal")` touches only Metal ops, and a nested `autocast(..., enabled=False)` turns it off for that device. Before, one scope covered both devices and `enabled=False` was a no-op (LCD-70, LCD-120).
  - `cosine_embedding_loss` / `hinge_embedding_loss` branch only on labels ±1, so 0/1 labels give different losses. Loss modules refuse a bad `reduction`/`beta`/`delta`/`margin` with ValueError at construction (LCD-250).
  - `autograd.functional.*` take a Tensor or a tuple of Tensors; lists raise TypeError (LCD-334). `detect_anomaly()` raises when a backward returns NaN; it used to do nothing (LCD-52).
  - `lucid.load` restores `nn.Parameter`, `requires_grad` and view storage sharing, so `.detach()` a loaded tensor before editing it in place. `lucid.Tensor(t)` aliases `t` and keeps its graph instead of copying (LCD-104, LCD-67).
  - `can_cast` allows narrowing within a category (`float64 → float32`). Ordering comparisons on complex tensors raise NotImplementedError. `diff`, `sort`, `linalg.cross` and `nanquantile` raise IndexError for an out-of-range dim (LCD-343, LCD-424).
  - `F.softmax`, `F.log_softmax` and `F.softmin` rename their first parameter from `x` to `input`, take `(input, dim=None, _stacklevel=3, dtype=None)`, and emit a `UserWarning` when `dim=None` (choosing axis 0 for 0/1/3-D inputs and axis 1 otherwise, as the reference does; LCD-510).
  - `lucid.kthvalue` and `Tensor.kthvalue` now return a `(values, indices)` named tuple (matching `median`, `nanmedian`, `mode`, `topk` and the reference) instead of values alone (LCD-379).
  - `optim.lr_scheduler.CyclicLR` and `OneCycleLR` match the reference positional order and drop the removed `verbose` parameter (`CyclicLR` adds `step_size_down`, `scale_fn`, `scale_mode`, `cycle_momentum`, `base_momentum`, `max_momentum`; `OneCycleLR` makes `total_steps` optional alongside `epochs`/`steps_per_epoch` and adds `cycle_momentum`, `base_momentum`, `max_momentum`, `three_phase`; LCD-412).
  - `nn.functional.*`, `nn.*` module constructors, and `nn.*`/`nn.quantized.*`/`nn.quantized.dynamic.*` `forward` methods match the reference parameter names, positional/keyword-only kinds, and defaults (`input` instead of `x` across activations, dropouts, norms, losses, convolutions, pooling, padding, recurrent layers, `Linear`, `Identity`, `LazyLinear`, `Sequential`, `Flatten`, `Unflatten`, `Unfold`, `Fold`, `Embedding`, `EmbeddingBag`, `Upsample`, `PixelShuffle`, `PixelUnshuffle`, `ChannelShuffle`, `normalize`, `pdist`; `input1`/`input2`/`target` on `Bilinear`, `CosineEmbeddingLoss`, `MarginRankingLoss`; `PoissonNLLLoss.forward(log_input, target)`; `quantized.Quantize.forward(X)` and `DeQuantize.forward(Xq)`; `quantized.Embedding.forward(indices)` and `EmbeddingBag.forward(indices, offsets=None, per_sample_weights=None, compressed_indices_mapping=None)`; `ParameterList(values=...)`; `EmbeddingBag(..., _weight=None, include_last_offset=False, ...)`; `RMSNorm(..., elementwise_affine=True, ...)`; `LazyInstanceNorm{1,2,3}d(affine=True, track_running_stats=True, ...)`; `MultiheadAttention(..., *, num_kv_heads=None)`; LCD-430).
  - `linalg.*` and `special.*` functions match the reference parameter names, positional/keyword-only kinds, and defaults (`A` for `inv`, `det`, `svd`, `svdvals`, `qr`, `lu_factor`; `input` for `cholesky`, `cholesky_ex`, `norm`, `vector_norm`, `matrix_norm`, `matrix_power`, `pinv`, `eig`, `eigvals`, `eigh`, `eigvalsh`, `ldl_factor`, `ldl_factor_ex`, `matrix_rank`, `cond`, `solve_triangular`, `lstsq`, `householder_product`, `matrix_exp`, and 22 `special.*` functions; `solve(A, B, *, left=True)` and `solve_ex(A, B, *, left=True, check_errors=False)` support `left=False`; `svd(A, full_matrices=True, *, driver=None)` defaults to `full_matrices=True` and returns full `(*, m, m)` and `(*, n, n)` orthogonal bases when `m != n`; `pinv(input, rcond=None, hermitian=False, *, atol=None, rtol=None)` and `matrix_rank(input, tol=None, hermitian=False, *, atol=None, rtol=None)` support `hermitian`, `atol`, and `rtol`; `cross` and `vecdot` take `*, dim=-1`; `vander` takes `*, N=None, increasing=False`; `solve_triangular` takes `*, upper, left=True, unitriangular=False`; `lu_solve` adds `*, left=True, adjoint=False`; `ldl_solve` adds `*, hermitian=False`; `special.xlog1py(input, other)` and `special.zeta(input, other)`; LCD-431).
  - `lucid.bernoulli(input, p=None, *, generator=None)` takes a probability tensor `input` (or shape/dtype/device carrier `input` with scalar `p`) instead of `(p, *, size=...)`, `Tensor.bernoulli` and `Tensor.bernoulli_` are added, and `lucid.compile`, `lucid.save`, and `lucid.load` match the reference signatures (`compile(model=None, *, fullgraph=False, dynamic=None, backend=None, mode=None, options=None, disable=False)`; `save(obj, f, pickle_module=pickle, pickle_protocol=4)`; `load(f, map_location=None, pickle_module=None, *, weights_only=True, mmap=None, **pickle_load_args)`; LCD-434).
  - `lucid.amp.autocast('cpu')` defaults to `dtype=lucid.bfloat16` (was `lucid.float16`), and `lucid.full(size, fill_value)` with `dtype=None` infers the dtype from `fill_value` as a Python scalar even when `fill_value` is a 0-d tensor or NumPy scalar (`int → int64`, `float → default_float`; LCD-479).
  - Same input, different numbers:
    - maximum/minimum gradients at ties are split (LCD-436), and clamp/fmax/fmin gradients follow the reference at the bound and at NaN (LCD-441);
    - complex `vdot` conjugates its first argument (LCD-207);
    - Adamax puts eps inside the infinity-norm max (LCD-221);
    - `nn.init.trunc_normal_` / `orthogonal_` change (LCD-187), as do fresh zoo classifier and RoFormer weights (LCD-199, LCD-200);
    - `InstanceNorm` `running_var` changes, and its state_dict gains `num_batches_tracked` (LCD-92).

- `Tensor.view` / `lucid.view` refuse a shape the input's strides cannot read in place (use `.reshape`), as the reference does; Metal reshape/flatten/squeeze/unsqueeze/view of a dense tensor now alias their base instead of copying (MV-ENG-1)

- A refusal is catchable by its kind from either layer: ShapeMismatch and DeviceMismatch are also ValueError, DtypeMismatch also TypeError, and a new InvalidArgument (also ValueError) carries the engine's argument-value refusals — groups=0, dropout(p=1.5), bins=0 — which were bare LucidError. An axis or index out of range is IndexError throughout. Every class stays a LucidError, so a RuntimeError
- one host-read helper for the loss guards (CHA-82)
- one inv_ex / solve_ex path now Metal raises (CHA-141)
- drop the unused optimizer spec, fix stale docs
- hand optimizer state over in one place (CHA-176)
- every loss checks reduction first and reduces in _reduce
- class losses refuse a bad weight, target shape or p first
- cross_entropy accepts label_smoothing=1.0 (a uniform target)
- BCE refuses bad target/weight shapes, CPU values off [0, 1]
- pair losses refuse inputs of mixed rank; smooth_l1 beta < 0
- one table rules every loss's target shape; mse/huber broadcast
- one owner for class and table index ranges (LCD-234)
- bind loop values explicitly instead of closing over them
- narrow blind excepts to the failures each one expects
- type module(...) from the subclass's own forward
- ModelFactory accepts typed weights= keywords (LCD-260-C6)
- widen Function forward/backward base (LCD-260-C5)
- drop dead vision casts and ignores (LCD-260-C3a)
- drop dead generative casts and ignores (LCD-260-C3b)
- detr reuses the shared ResNet blocks (LCD-260-C3c)
- drop dead text/multimodal/_utils casts (LCD-260-C3c)
- drop dead nn/quantization casts and ignores (LCD-260-C3d)
- unlaunder rnn.py, drop transitional mypy section (LCD-260-C3e/C4)
- one promotion owner for every spelling of a binary op
- indexing reads integer widths from the promotion owner
- literal dtype inference promotes through the owner
- clip reads its bounds without a redundant conditional
- rename the resolver to lucid/_annotations.py
- merge the NAMES table into lucid/_annotations.py
- one typed owner merges factory overrides (LCD-353)
- declare view_op in View.h beside reshape_op (MV-ENG-1)
- loss and RNN validators take object, as boundaries do
- drop the state_dict recursion and key-list hooks
- the graph-mode resample matrix reads the shared taps
- interpolate's dtype door is a free function
- channel_shuffle permutes through the Tensor method
- one copy of the Xcode-tool runner and minos reader
- top-level functions take the reference's names
- registry ops and Tensor methods take reference names
- pooling and conv follow the reference's signatures
- drop the reference-parity deprecation shims
- the rest of lucid.* takes the reference's names
- declarative state_slots and atomic load_state_buffers (LCD-239)
- type param_groups and engines in Optimizer (LCD-354)
- one owner for _sum_rightmost (LCD-471)
- complex_combine assembles via complex_from_parts
- one owner for the requires_grad dtype rule
- move jvp's body into _jvp_pass
- register autograd nodes and passes in helpers
- F.pad is the one pad; lucid.pad, Tensor.pad go (LCD-473)
- move bind_tensor.cpp helpers above register_core
- share exact 0-d scalar builder and promotion helpers
- type out-of-place Tensor methods as -> Tensor
- unify try_unwrap helper, thread wrap_axis op names, and drop dead headers
- decompose god functions in tensor, compile, and coreml
- eliminate vulture, ARG, ERA001, and RUF100 findings
- type module attributes and generic containers
- fold CPU index readers into IndexBounds.h
- unify boundary validators and add error-taxonomy rules (LCD-263)
- cluster jscpd clones and extract owners (LCD-266)
- switch shadow_alloc to engine thread-local phantom mode

- delete obsolete elementwise autocast opt-out guards

- split CpuBackend/GpuBackend into 14 op-family TUs

- share the DiT backbones' patch-grid code

- type ParameterList's tensor wrap on what arrives

- **Breaking (2026-10-18 – 10-22 range, recorded 2026-10-24 after the post-land audit).** These landed without a Breaking line; each one makes Lucid match the reference unless noted:
  - **Storage geometry counts from the allocation (LCD-517).** `storage_offset()` and `as_strided` use the allocation's frame, not the block view's: for `y = arange(6.).reshape(2, 3)`, `y[1].storage_offset()` is 3 (was 0) and `y[1].as_strided((2,), (1,), 0)` reads `[0, 1]` (was `[3, 4]`). `untyped_storage().size()` answers the allocation (`y[:, 1]`: 24 bytes, was 8). `is_contiguous()` ignores size-1 axes. Metal view families are engine-owned strided views (LCD-535), so a Metal slice is no longer a packed copy.
  - `lucid.real`, `lucid.imag`, `view_as_real` and `view_as_complex` return aliasing views: `real(z).fill_(0)` changes `z`.
  - **Autocast dtypes (LCD-500).** Under autocast, `conv_transpose*` runs in the lower dtype; `cumsum`, `trace`, the norms, 3-D pooling and the CPU `linalg` / `fft` ops run in float32; 26 Python composites follow the autocast table. Metal autocast `x_f16 ** s` returns float32. Result dtypes under autocast change accordingly.
  - `nn.functional` positional orders follow the reference: `gumbel_softmax` takes `eps` before `dim`; `reduction` moves in `binary_cross_entropy_with_logits`, `huber_loss` and `smooth_l1_loss`; `F.pad(padding=)` is `pad=`; `F.threshold`'s `threshold_val` is `threshold`. Positional callers of the old orders now pass different arguments.
  - `addcmul` on integer tensors returns int64 with a default `value=1`; `addcdiv` refuses integer division; `tensor - bool` and `bool - tensor` raise; `Tensor.lerp` on integer tensors raises a different exception class.
  - `type_as` also moves to the other tensor's device. `F.instance_norm` with `use_input_stats=False` and no running buffers raises. `LazyInstanceNorm*` defaults follow the reference.
  - Indexing with a 0-d integer tensor returns a view (it was a copy). A reflected operation with a NumPy scalar on the left returns a Tensor (it returned an ndarray).
  - `unique` / `unique_consecutive` of an input that requires grad return a tensor that requires grad, and backward through it raises.
  - `amax` / `amin` with `keepdim` and `det` / `slogdet` at singular matrices (signed zeros) follow the reference. `Tensor.addmm` delegates to `blas.addmm`.
  - `full(size, <0-d tensor>)` takes the tensor's dtype; `autocast("cpu")` defaults to bfloat16.
  - `lucid.save` defaults to `pickle_protocol=4` and `lucid.load` to `weights_only=True` (the reference's defaults are 2 and None; tracked in LCD-434).
  - `ModuleDict.get` and `Sequential` slicing follow the reference (77966fb29). The dead-code sweep 1558b7aae removed attributes and methods its scan reported unused; see that commit for the list.
  - Engine ABI 30 → 36.
- **Breaking (2026-10-24 audit fixes).**
  - **`nn.Module` assignment (LCD-551).** Re-assigning a registered parameter, buffer or submodule keeps its position. Assigning a value of the wrong kind to a registered name now raises `TypeError` and leaves the module unchanged; before, the name was silently demoted to a plain attribute. The wrong kinds are anything but a `Parameter` or `None` for a parameter, anything but a `Module` or `None` for a submodule, and anything but a `Tensor` or `None` for a buffer. To swap a value in temporarily, shadow it with `object.__setattr__(module, name, value)` and remove it with `module.__dict__.pop(name, None)`, or `del` and re-register. Assigning `None` keeps the empty slot. `Sequential[i] = …`, `ModuleList[i] = …` and `ParameterList[i] = …` follow the same rules, raise `IndexError` out of range and `TypeError` for a non-integer index, and `ParameterList[i] = <Tensor>` wraps the tensor in a `Parameter`.
  - **`autograd.Function` (LCD-543).** An input that `forward` returns as-is and marks with `ctx.mark_non_differentiable` comes back as a new detached tensor over the same storage, positional or keyword, as in the reference; the caller's tensor keeps `requires_grad`. Marked outputs are always detached, so compiled training steps send no gradient through them.
  - **LR schedulers (LCD-492).** A param group added after a scheduler was built gets the reference's schedule, so its LR trajectory changes under ConstantLR, LinearLR, CosineAnnealingLR, PolynomialLR, ChainedScheduler and SequentialLR. LambdaLR, MultiplicativeLR, CyclicLR, OneCycleLR and CosineAnnealingWarmRestarts raise ValueError on the step after such a group was added (as do CosineAnnealingLR at its post-trough step and an LR-scheduler child of SequentialLR at its milestone); OneCycleLR accepts a group that carries `initial_lr`, `max_lr` and `min_lr`. SequentialLR switches at the milestone itself and restarts the incoming scheduler at epoch 0 from the base rates. ChainedScheduler steps its children in turn, so a child that computes from its base rates overwrites the product. A chainable scheduler built with `last_epoch=N` keeps the optimizer's current lr instead of jumping to its closed form, so resuming without `optimizer.load_state_dict` restarts from the base lr. LinearLR requires `start_factor` in (0, 1] and `end_factor` in [0, 1]; ConstantLR requires `factor` in [0, 1], and with `factor=0` the step that reaches `total_iters` raises ValueError.

- share the operand load of binary Metal kernels

- share one sine position table across the DETR lineage

- give the float32-or-wider rule one owner in lucid._dtype

- state scalars take _float32_or_wider's dtype

- one helper owns the sample-space channel rule

- split the softmax, distance and shrinkage families out

- drop seven method bodies the injectors overwrote

- registry twins from their entries; signatures evaluated

- one owner for promoting a binary composite's operands

### Removed

- delete dead C++ einops kernels and unbound engine bindings

---

## [3.15.5] — 2026-10-03

A release about writes that went nowhere, and the CPU kernels that were
slower than they had to be.  The engine is 0.16.1 with ABI 16 unchanged,
so a C++ extension built against 3.15.4 keeps working.

- **On Metal, an in-place write through a view reached nothing but the
  view.**  `x[0].add_(1)`, `x[:, 0].zero_()`, `x.t()[1].mul_(2)`,
  `r[1][0] = v`, `p.data.sub_(lr * g)`, `x.detach().add_(...)` and
  `p.grad.mul_(s)` all left the tensor they came from unchanged, with no
  error, while the CPU and the reference wrote through.  A hand-written
  optimizer step on Metal trained nothing.  Writes now go back to the
  base, a view of a view all the way up, with gradients identical to the
  CPU's.  Overlapping views and views of a leaf that requires grad are
  refused, as on the CPU.  A view taken *before* its base is written
  still does not see that write on Metal.
- **`with no_grad(): weight[i] = v` after a forward lost the weight's
  gradient** on both devices.  The assignment swapped a new tensor under
  the Parameter while the graph kept the old one.  It now writes in place,
  so backward reports that the saved weight changed, as the reference
  does.
- **CPU `gather` and `index_select` are 8 to 14 times faster**, and a
  bicubic resize is 4 times faster (375×500 → 600×800: 132 → 33 ms on an
  M1 Pro).
- **The tanh-approximate GELU is 34 times faster on the CPU** (4.1 →
  0.12 ms on 524k elements).  It had been ten times slower than the exact
  form it approximates.  The exact GELU is 34% faster: float32 `erf` is now
  a vectorised polynomial within one ulp of the correctly rounded value,
  and parallel CPU loops now balance across performance and efficiency
  cores instead of waiting on the slowest.

Behaviour that changes: on Metal, a write through a view now changes the
base, as it always did on the CPU; `weight[i] = v` under `no_grad` after
a forward makes the next backward raise instead of silently dropping the
weight's gradient; a Core ML export accepts an input that requires grad
and is written by the forward; and float32 `erf` on the CPU can differ
from the previous build by one ulp.

### Performance

- gather and index_select read whole rows; bicubic resize is 4x faster
- tanh GELU is 34x faster, exact GELU 34%, and parallel loops balance cores

### Fixed

- assigning into a tensor that requires grad writes in place
- an in-place write through a view reaches the tensor it views

### Tooling

- the reference ODE package is reached through the ref fixture, and a test holds H5–H7 across the tree

---

## [3.15.4] — 2026-10-02

A release about losses that train nothing without saying so.  Briefing
on 3.15.3 turned up public ops whose outputs tracked no gradient, and a
`backward()` that returned quietly on such a loss; fixing those exposed
the rest.  The engine is 0.16.0 and its ABI 16 (the backend interface
gained a method), so a C++ extension built against 3.15.3 has to be
rebuilt.

- **`backward()` on a tensor with no graph raises**, as the reference
  does — a loss built under `no_grad()` or through an untracked op used
  to train nothing in silence.
- **A parameter that had taken part in a forward accepted in-place
  writes**: the guard read "no `grad_fn`" for "leaf", and a used leaf
  carries its gradient accumulator there, so `p.mul_(2)` or `p[0] = 0`
  went through and could turn the parameter into a non-leaf that never
  received `.grad` again.  They raise now outside `no_grad()`.
- **A second backward through a freed graph crashed the process** (two
  losses sharing a forward, each with its own `backward()`).  It raises
  now; `retain_graph=True` still allows it.
- **Nine ops returned outputs detached from their inputs**:
  `masked_select`, `F.ctc_loss`, `linalg.lstsq` / `lu` / `lu_factor` /
  `householder_product` / `eig` / `eigvals`, a non-square `pinv` and
  `nn.utils.parameters_to_vector`.  All differentiate.  Several were
  wrong in the forward too: `masked_select` ignored broadcasting,
  `ctc_loss` misread padded targets, averaged without dividing by target
  length and reported an impossible alignment as 1e30 rather than inf,
  and `lstsq` answered wide and rank-deficient systems with something
  other than the least-squares solution.
- **Indexing a metal tensor with a CPU index** — the usual case — failed
  with `bad_variant_access` in every path; it works now.
- **A compiled module fed a sliced Metal input computed on the wrong
  rows.** `x[3:]` is contiguous but begins part-way into its buffer, and
  the compiled executable handed MPSGraph the buffer without its offset,
  so `compiled(x[3:])` returned `model(x[:5])` — a minibatch loop over a
  Metal tensor trained on its first batch every step, with no error.
- **`embedding_bag` miscounted bags under `include_last_offset=True`**
  (an extra empty row, and every bag but the last running to the end of
  the indices), and silently ignored `per_sample_weights`.
- **Compiled attention over a long key cache ran slower than eager** (a
  Wan DiT block at 18,720 keys: 120.8 ms against 87.5 on an M4 Max).
  Such calls now run eagerly, at eager speed, with a one-time notice.
- **Evaluation presets resize 8-bit pixels the way PIL does**, which is
  how published accuracies were measured; `convnext_xlarge`'s agreement
  with its source on ImageNet-V2 traced to this and nothing else.

The audit now counts a detached float output as a defect unless the op
is listed with a reason, and proves it can see one.  Beyond
classification, Lucid's GPT-2 small / medium match their source's
WikiText-2 perplexity (24.350 / 17.767), and DETR-R50 / R101 match their
source's COCO AP on 300 val images (45.57 / 47.45), detection for
detection.

Behaviour that changes: the three refusals above; `fill_` / `zero_` keep
a tensor in the graph with a zero derivative; a gradient that depends
only on comparisons stays connected with a zero derivative (relu6's
second derivative is 0, not "unreachable"); `lstsq` returns `(n, k)` for
an `(m, k)` right-hand side (it returned `(n,)` for `k = 1`);
`parameters_to_vector` is part of the graph; `embedding_bag(...,
include_last_offset=True)` returns `len(offsets) - 1` rows and honours
`per_sample_weights` (refusing them outside `mode="sum"`); and integer
pixels given to an evaluation preset are treated as 8-bit.

### Added

### Fixed

- a loss with no graph, a write into a used parameter and a second pass all raise
- masked_select, ctc_loss and seven linalg ops keep their gradients
- a CPU index addresses a metal tensor, and index ops check devices
- evaluation presets resize 8-bit pixels the way PIL does
- BERT and RoFormer question answering: a batch whose answers all fall outside the window gives a zero loss that `backward()` accepts
- a compiled module reads a sliced Metal input (`x[3:]`) from where the slice begins, not from the start of its buffer
- `embedding_bag` with `include_last_offset=True` returns one bag per offset pair, and `per_sample_weights` weight the sum (#86)
- a Metal slice exported through DLPack reports its true offset, and an import refusal no longer reads the released capsule

### Performance

- attention over a long key cache runs eagerly, where it is faster


---

## [3.15.3] — 2026-09-27

A correctness release. Most of it comes from porting Self-Forcing, an
autoregressive video-diffusion model, onto 3.15.2, which turned up twenty
defects and gaps; the rest finishes second derivatives across the op
surface. The engine is 0.15.0 and its ABI is 15 (it was 14 in 3.15.2), so
a C++ extension built against 3.15.2 has to be rebuilt.

- **Activation checkpointing trained nothing inside it.**
  `lucid.utils.checkpoint` took gradients for its explicit inputs only, so
  every parameter in the segment stayed frozen, and both checkpoint entry
  points ignored `preserve_rng_state` — a dropout was differentiated
  through a different mask than the forward drew.
- **bfloat16 SafeTensors files would not load**, and they are the default
  on the Hub. Lucid now reads and writes the format itself, every dtype
  bit for bit; the `safetensors` package is no longer needed.
- **Large CPU convolutions segfaulted** on 32-bit offsets in im2col, or
  ran out of memory; they now run in bounded column slabs.
- **`max` / `min` gave every tied position the whole gradient**, the CPU
  sort was not stable although documented so, and `skip_init` ran the
  initialisers it was meant to skip.
- **`lucid.metal.synchronize()` returned before the work it waited for**,
  every wait on the GPU held the GIL, and an evicted compiled executable
  could be freed under the module still running it.
- **Core ML**: a forward that writes into its inputs exports correctly,
  `io_precision="float16"` skips the casts, and a package's state can be
  seeded, read and restored.
- **Second derivatives** now pass through convolutions, resizes,
  `grid_sample`, `embedding_bag`, the `linalg` decompositions and the
  rest; no op refuses `create_graph` any longer. *Correction (2026-10-02):
  this first said "every op in the public API", but a few ops return
  outputs that do not track gradients at all — `masked_select`,
  `F.ctc_loss`, `linalg.lstsq` / `lu` / `lu_factor` /
  `householder_product` / `eigvals`, a non-square `pinv` and
  `nn.utils.parameters_to_vector` — and `backward()` on such a result
  returned without an error. 3.15.4 fixes both.*

Behaviour that changes: `RMSNorm` and `F.rms_norm` default `eps` to the
input dtype's machine epsilon (it was `1e-8`, which is zero in float16);
the BERT and RoFormer tokenizer wrappers add `[CLS]` / `[SEP]` as their
checkpoints expect; `from_numpy` widens unsigned arrays to the next signed
width instead of refusing them; `split` and `chunk` accept sizes that do
not divide the dimension. `max`, `min`, `sort`, `kthvalue` and `cummax`
still return values only — the docstrings now say so and where the
indices come from. From this release on, CI holds each release to the
previous one's public surface.

### Fixed

- where differentiates twice and reaches a broadcast operand
- schedulers set the first step's rate; ChainedScheduler multiplies

- every public callable's signature is readable

- import annotation sources only once no Lucid import is running

- resize to 235 where timm truncates 224 / 0.95

- a Function whose backward leaves the graph refuses create_graph

- every classifier preset floors crop / crop_pct, as its source does

- attention on Metal takes any rank, as on the CPU

- the Python backward node declares once_differentiable

- a compiled module stays in its parent's tree and recompiles on new weights

- transposed-conv input gradient when output_padding reaches the stride

- a scalar power keeps its second derivative

- eigh's eigenvector gradient sign, a differentiable triangular solve

- checkpoint trains the parameters it wraps and replays its dropout

- large CPU convolutions no longer overflow or exhaust memory

- an evicted executable stays alive for the module that holds it

- waiting for the GPU releases the GIL

- SafeTensors loads and saves bfloat16, and unsigned arrays convert

- Identity takes any arguments; RMSNorm's default eps follows the dtype

- skip_init skips the initialisers instead of running them

- synchronize runs the pending work it waits for

- exports compute writes into inputs, trace without autograd, fp16 I/O

- an eager fallback says so once; fused attention is available

- follow tokenizer.json's pipeline and keep EOS when truncating

- the checkpoint module imports Tensor for its runtime casts

- max and min split a tie's gradient instead of repeating it

- sort stably and descending, split unevenly, and hold stubs to the runtime

### Added

- transpose takes two axes, as the reference framework's does

- count every host read of an evaluated array (ABI 15)

- second derivatives through 24 more ops

- second derivatives through convolutions, resizes, windows and scans

- a package's state can be seeded, read back and restored

- second derivatives through grid_sample, embedding_bag and 2-D dot

### Performance

- check_weight_fit builds in shadow and reads headers in parallel
- broadcast in runs, and thread the loops Accelerate does not


---

## [3.15.2] — 2026-09-26

Lucid now requires **macOS 26**. 3.15.1 was the last release for macOS 15,
and pip there keeps resolving to it; this wheel targets macOS 26.0. The
engine ABI moves from 13 to 14, so a C++ extension built against 3.15.1
has to be rebuilt.

Most of the rest is correctness: defects that answered instead of
refusing, found by turning the fast test tier's 317 skips into assertions
and by sweeping compiled training and second derivatives on both devices:

- **A custom `autograd.Function` that returned `None` for an input could
  give it a garbage `.grad`.** The engine routed the `None` on as an empty
  storage, and the leaf read whatever the allocator had last left there.
  It stays `None` now.
- **`Adam(amsgrad=True)` and `AdamW(amsgrad=True)` ran plain Adam.** The
  flag never reached the engine. The running maximum is now kept, saved
  and restored.
- **In-place writes inside a compiled call happened on the first call
  only** — EMA buffers, step counters, spectral-norm vectors, `setitem`.
- **`nan_to_num` and `nextafter` dropped their gradients**, and `floor`,
  `ceil`, `round`, `trunc` and `sign` left the graph instead of
  differentiating to zero.
- **Fused attention**: `attn_mask` with `is_causal` let Metal see the
  future, a non-square causal mask was aligned differently on each
  device, and second derivatives raised.
- **`expm1` was `exp(x) - 1`** — 19% off at `1e-7`, and 100% below it.

Comparisons now promote their operands, so `mask > 0` works on a bool
tensor; `-` on two bools and unary `-` on a bool are refused, as the
reference refuses them. Every factory makes the dtypes the reference makes:
bfloat16 `full`, half and narrow-integer `arange` / `linspace`, complex
`eye` / `rand` / `randn`. EfficientDet, DreamerV3, NCSN and Mask2Former
train compiled.

New: **MobileNet-v4** and **Inception-v4**, with ImageNet-1k weights.

### Removed

- drop macOS 15 — Lucid requires macOS 26 from 3.15.2

### Added

- add MobileNet-v4 and Inception-v4
- publish MobileNet-v4 and Inception-v4 ImageNet-1k weights

### Fixed

- second derivatives through SDPA and grad seeds, one causal rule on every device
- build anchors on the feature maps' device, so EfficientDet trains compiled
- carry in-place writes to outside tensors through every compiled call
- keep the return scale on the device, so the training step compiles
- differentiate grid_sample and 3-D interpolation in compiled training
- trace channel- and sample-wise dropout like element-wise dropout
- draw the noise levels on the device, so the training step compiles
- three undefined conversions the UBSan build halted on
- refuse an output_padding outside the stride and dilation
- nan_to_num and nextafter pass their gradients through
- Adam and AdamW run AMSGrad when asked
- export nan_to_num, and name why nextafter cannot be
- the engine's exceptions subclass the builtins they name
- a custom Function's None gradient stays None
- floor, ceil, round, trunc and sign differentiate to zero
- comparisons promote; bool minus and negation are refused
- integer inputs to xlogy, logsumexp, inner, hypot, logaddexp
- expm1 keeps its precision near zero
- norm refuses an axis that is out of range or repeated
- lucid.backends no longer exports typing's final
- every factory makes the dtypes the reference makes
- trunc is its own op; fmod and frac differentiate twice again

---

## [3.15.1] — 2026-09-25

A patch release for two defects the new nightly jobs found on their first
run. Both reach users of 3.15.0. This is the last release for macOS 15.

- **Metal convolutions no longer come out wrong under MLX 0.32.1 and
  later.** MLX pads convolution channels that are not a multiple of 16
  inside its Metal kernel, and fills the padding from a zero it frees
  before the GPU reads it. A value written into that memory in between
  becomes the padding. From MLX 0.32.1 this reaches ordinary 2-D
  convolutions: a small ResNet trained on MNIST computed whole layers
  wrong, some of them NaN, in 4 of 16 Metal training steps. 3-D
  convolutions were exposed on every MLX release. Lucid now pads those
  channels itself, and MLX never does. Results are exact, and the
  affected convolutions run as fast as before. No MLX version needs to
  be avoided.
- **Compiled attention with a value width unlike the key's no longer
  aborts on macOS 26.** MPSGraph fused such attention (EfficientFormer:
  value 128, key 32) and then killed the process in its optimisation
  passes (`MLIR pass manager failed`). The emitter now builds it in the
  form MPSGraph does not fuse. Equal widths compile as before.

### Fixed

- align convolution channels on Metal, so MLX never pads them — MLX 0.32.1 and later work again
- transpose the value matmul of attention whose value width differs from the key's

---

## [3.15.0] — 2026-09-24

A minor release about `lucid.compile` telling the truth. Every compile
emitter is now replayed over float32, int64, int32 and bool against eager,
eager itself is held to a numpy oracle on both devices, and one training
step of every model-zoo family is compiled and compared with eager — loss,
every gradient and every buffer. 65 of the 78 families train compiled and
match; the other 13 fall back to eager for a stated reason (anchors built
on the CPU, NMS, zero-length proposals, `grid_sample`, adaptive ODE
solvers, a Python-float EMA) rather than answering wrong. The engine ABI
moves to 13: rebuild the extension after upgrading from a source checkout.

- **Compiled training reached every family, and was wrong in places no
  test looked.** Random draws were baked into the graph at trace time, so
  every compiled step reused the first step's noise; they are now feeds
  redrawn on every replay, in trace order, from the default generator.
  `detach()`, tensors inside lists and dicts, and host reads such as
  `.item()` had also been frozen at their trace-time values. `make_step`
  took the last op as the loss — Dreamer trained on a metric computed after
  it — and now uses the tensor the function returns.
- **`lucid.func.jvp`** keeps its primal differentiable, differentiates each
  output once rather than once per element (MeanFlow: 400 s → 0.03 s), and
  runs on Metal.
- **Eager bugs the oracle found.** CPU `all` / `any` read wide dtypes byte
  by byte; CPU `one_hot` reinterpreted float and bool indices; CPU
  `maximum` / `minimum` backward read a broadcast operand past its buffer;
  CPU BatchNorm computed float32 variance as E[x²] − mean²; integer
  `arcsin` / `arccos` / `arctan` returned integers; bool `isclose` was
  always true; integer `lerp` silently returned its input and now raises,
  as the reference framework does.
- **MPSGraph traps avoided.** A pad folded into a max-pool moved the pool's
  arg-max coordinates (YOLOv3-tiny gradients 87 % wrong); macOS 15 aborts
  inside the pooling-with-indices kernel, which the max-pool VJP no longer
  calls. BatchNorm3d training no longer aborts in a five-dimensional
  reduction, zero-length tensors run eager, and nearest resizes keep a
  resolved shape.
- **Compiled training covers over thirty more ops** that used to send the
  whole step back to eager, among them pooling in one and three dimensions,
  bilinear and nearest interpolation, `conv_transpose3d`, attention, `sort`,
  `cummax`, `roll`, `scatter`, `inv`, `det` and train-mode dropout.

### Added

- `eval()` determinism, dead-config-field and related instruments for the
  axis that published-weight parity cannot see.

### Performance

- Model summaries are fingerprinted by content, not mtime.
- Faster R-CNN's NMS no longer reads half a million scalars back to the
  host: 23 s → 0.7 s per image batch.

### Fixed

- `VideoClassification` no longer takes the neighbouring registration, and
  the video crop places an odd margin down rather than to nearest.
- Integer `//` reaches the compiled graph, so V-JEPA and V-JEPA 2 compile
  instead of silently running eager.
- V-JEPA and I-JEPA run on Metal (a device-less `zeros` raised
  `DeviceMismatch`).
- Compiled integer and bool outputs read through `.numpy()` keep their
  dtype; two callables with the same ops but different returns no longer
  share an executable; integer `topk` values are no longer frozen.
- Core ML export keeps its random draws as model inputs and translates
  `detach`.

---

## [3.14.0] — 2026-09-22

A minor release adding the V-JEPA 2 family and its action-conditioned
world model, both checked against the released implementations with the
published weights rather than against random tensors. The four V-JEPA 2
backbones reproduce their sources to between 1.7e-5 and 1.9e-4 relative;
V-JEPA 2-AC, which has no port in any reference package, was compared by
running the official repository's own code against its published
checkpoint — 8.5e-5 on the encoder and 4.5e-5 on the predictor.

- **V-JEPA 2** (Assran et al., arXiv:2506.09985) — the paper's four
  checkpoints at `vjepa2_vit_large` / `_huge` / `_giant` / `_giant_384`,
  each also under the attentive probe the paper evaluates through. Three
  self-attention blocks and a cross-attention that carries no output
  projection, matching the released classifier tensor for tensor. Weights
  are re-hosted as SafeTensors; the probe's own head is not published and
  `pretrained=True` refuses rather than returning an untrained one.
- **V-JEPA 2-AC** — the action-conditioned latent world model, one
  released ViT-g variant under `world-modeling`. One action-model step is
  one frame: the encoder's three-dimensional patch embedding wants two, so
  a frame is repeated to fill the tubelet, as the released training loop
  does. A clip of `T` frames therefore takes `T - 1` conditioning rows and
  is scored against the *next* frame's latents, both sides
  layer-normalised.
- **Three-axis rotary attention** reproduces the released layout, block
  repeat and all — the upstream source marks that repeat as a bug and
  keeps it, because the published weights were trained through it. Parity
  tests pin both directions: ours matches the released rotation and
  differs from the corrected one.
- **Published checkpoints are compared against their sources.**
  `tools.check_pretrained_parity` gained a V-JEPA 2 loader that compares
  the encoder and the masked predictor. The two ViT-g entries sit just
  over the tool's global 1e-4 bound; the gap grows monotonically with
  depth and token count and `top1` agrees throughout, so the bound was
  left where it is rather than widened.

### Tooling

- Add `python -m tools.doctor` to diagnose checkout dependencies and native import failures without importing Lucid in the diagnostic process.
- Add a JSON support manifest separating registrations from scoped audit and checkpoint evidence.
- Complete source-output comparisons for all 151 discovered default pretrained factory checkpoints; retain per-entry scope and earlier failure provenance. This does not cover every weight enum variant, generation sampling or dataset metrics.
- Pretrained parity rejects non-finite comparisons, bounds all loaders by parameter count and reports unverified entries explicitly.
- Isolated checkpoint checks preserve authentication paths without copying credentials; reference loads disable remote auto-conversion and cap inherited socket timeouts.
- Strengthen checkpoint continuation, pretrained intermediate-activation and small-batch quantized GEMM checks.
- Fail CI when required audit instruments crash; expose pending model families as explicit skips in file-sharded runs.
- Benchmark CSVs include measurement metadata; failed rows fail the command and training baselines compare like-for-like.
- Link public API registrations to source, typing, documentation, static test references and scoped audit findings; add the missing complex128 stub declaration.
- Exercise every audit axis with negative controls, isolating the fatal smoke probe in a child process.
- Share materialized end-to-end benchmark timing; validate training updates before reporting speed and preserve integer inputs during precision sweeps.
- Apply perf thresholds with either benchmark provider, materialize returned gradients, and avoid speedup claims across different sampling protocols.

### Fixed

- Generated model cards call the model before reading its output, and a
  world model's card shows the conditioning its forward actually takes
  instead of an image classifier's call.
- A converted checkpoint's card states what was verified — key set,
  shapes and a strict load — rather than claiming a numerical comparison
  that only some families have a reference for.
- Register the existing Stable Diffusion generation and four CLIP zero-shot wrappers' pretrained weights for discovery.
- Bound stalled checkpoint reads while preserving checksum verification and atomic cache writes.
- Correct `from_numpy`'s owned-copy documentation and reduce the executable-docstring failure baseline to zero.
- Published YOLOv2 checkpoints use the original passthrough layout; existing user configurations retain their previous layout.
- Shared BatchNorm calls chain their running-stat updates inside compiled steps instead of overwriting the first update.
- Explicit complex128 tensor construction preserves its dtype, imaginary components and double precision.
- Layout auditing preserves dtype and imaginary values, checks nonzero storage offsets, and compares filtered runs only against their requested coverage scope.
- An engine ABI mismatch now includes the project-environment rebuild command and diagnostic entry point.
- CPU complex128 arithmetic, casts, broadcast, constants and reduction paths retain double-precision real and imaginary lanes.
- Complex projections support higher derivatives; multiplication and division VJPs conjugate their Jacobians on CPU and Metal.
- NumPy conversion avoids an unused byte cast and its lossy-conversion warnings; complex truth casts include both lanes and module dtype conversion includes complex128.
- Compiled training advances BatchNorm batch counters for observed layers on every successful step.


### Added

- diagonal and unfold are CPU views
- public broadcast_to and expand_as are CPU views
- positive-step slices are CPU views
- add as_strided
- add Genie (world-modeling) — 4 factories
- add I-JEPA (self-supervised pretraining) — 8 factories
- add V-JEPA (video feature prediction) — 6 factories
- add V-JEPA 2 (video representation) — 8 factories, four with published weights
- add V-JEPA 2-AC (action-conditioned world modeling) — 2 factories

---

## [3.13.0] — 2026-09-17

A minor release in which the CPU view work of 3.12.0 reaches transposes
and slices along any axis: `x.T`, `x[:, 1:3]`, `split` along a later axis
and `expand` share their input's buffer, and every op reads a strided
view correctly. Alongside it the wheel's floor moves down — one wheel now
covers macOS 15 and every later release — and a batch of silently wrong
results is fixed.

- **CPU transposes and slices are views.** `permute`, `transpose`, `.T`,
  `.mT`, a slice along any axis (`x[:, 1:3]`, `x[:, i]`), `split` /
  `chunk` / `unbind` / `narrow` on a later axis, and `expand` return
  views of their input's buffer. A write through one reaches the tensor
  it came from, and autograd follows a recorded write through it
  (CopySlices splices by element positions as well as runs). `expand`'s
  view repeats elements, so a write through it is refused. Metal keeps
  copy semantics, and `diagonal`, `unfold`, `broadcast_to` and step
  slices still copy.
- **Every op reads a strided view correctly.** `TensorImpl::storage()`
  hands a non-dense CPU tensor a packed copy of its elements, cached
  against its version; the audit's layout axis found about a hundred ops
  reading the wrong bytes before that, and none after.
- **macOS 15 is the floor.** The wheel is built for macOS 15.0 and
  installs on 15 and later. CI builds and tests on a macOS 15 runner on
  every push, and a release publishes only once the built wheel has been
  installed and exercised there.
- **`arange` of integers gives int64**, as the reference does, and ranges
  past 2^53 are built exactly.
- **Mixed int and float operands meet at their common dtype** in `cat`,
  `stack`, `where`, `clamp`, `outer` and `einsum` instead of raising —
  and `clamp(int_t, 0.5, 2.5)` no longer answers in int64.
- **`lucid.tensor(t)` copies** and honours `dtype=` and `device=`,
  `F.one_hot` returns int64, and the distributions derive `probs` from
  `logits` and back.
- **float64 `erfc` keeps double precision**, and `erfc` holds its
  relative precision in the tail.
- **CPU complex arithmetic works**: `+`, `-`, `/`, broadcasting, and
  casts between real and complex.

### Changed

- The engine ABI version is 12. `TensorImpl` gained a packed-storage
  cache, so an extension built against 3.12.0's headers refuses to load
  instead of misreading it.
- **The minimum macOS is 15 Sequoia** (was 26 Tahoe). The wheel is tagged
  `macosx_15_0_arm64`; MLX ships macOS 14, 15 and 26 builds of one ABI,
  and pip picks the one for the machine.
- On macOS 26.0 and 26.1, MLX 0.32's macOS 26 build is compiled for 26.2.
  When it fails to load, the import error says so and points at a macOS
  update or `mlx<0.32`.
- `x.T.is_contiguous()` is `False` on the CPU, and the docstrings that
  called these ops copies now describe the views.

### Fixed

- complex arithmetic, broadcasting and casts on the CPU
- erfc keeps its relative precision in the tail
- integer mean, norm and matmul stop truncating
- tensor() copies, one_hot is int64, and the distributions derive
- mixed int and float operands meet at the common dtype
- erfc in float64 keeps double precision
- load_compiled no longer aborts on macOS 15

### Added

- arange of integers is int64, as the reference has it
- CPU transposes are views, and strided views read and write
- CPU slices on any axis, split and expand are views

---

## [3.12.0] — 2026-09-15

A minor release in which CPU tensors start sharing memory the way the
reference's do: reshapes, dim-0 slices, `.data` and `detach()` are views
of their input's buffer, a write through any of them shows through the
others, and autograd follows writes through slices. Around that, every
docstring example in the library runs, and the bugs the examples turned
up are fixed.

- **CPU views share their buffer.** `reshape` / `view` / `flatten` /
  `squeeze` / `unsqueeze`, dim-0 indexing and slicing (`x[i]`, `x[a:b]`,
  `narrow`, `chunk`, `split`, `unbind`), `.data` and `detach()` return
  views of a dense CPU tensor, and an in-place write to one reaches the
  rest. Metal tensors keep copy semantics.
- **Autograd follows writes through slices.** An in-place op that
  autograd records on a slice re-derives the graph of its base and of
  every overlapping slice (CopySlices), so `h[1].mul_(3)` sends the
  gradient where the values went. `fill_`, `zero_` and `copy_` do the
  same.
- **`load_state_dict` copies into the tensors a module holds**, so views,
  aliases and hooks see the loaded values.
- **Integer true division gives floats.** `tensor([7, 8]) / 2` returned
  `[3, 4]`; `/`, `lucid.div`, `divide` and `true_divide` now promote to a
  floating dtype, and `/=` on an integer tensor is refused.
- **`matmul` takes a vector** on either side, as the reference does.
- **`.to()` is differentiable** across devices, and float16 graphs under
  `lucid.compile` stay off the M4's Neural Engine, where they diverged.
- **Every docstring example runs.** About 550 failing examples were
  corrected against real output, and CI now runs them against a floor.
  Fixed on the way: `prelu` with per-channel slopes, quantized
  `Conv2d` / `Conv3d` built with an int `kernel_size`, `log_ndtr` in the
  far tail, `erfcx` between 2 and 4, `NegativeBinomial.sample`'s shape,
  `as_tensor` returning its input, and `grad_and_value`'s value.
- **Detection preprocessing matches each reference**: a per-family
  padding value, `Detection.to_image_boxes` to map boxes back through the
  letterbox, and Mask R-CNN post-processing.

### Changed

- The engine ABI version is 11. `TensorImpl` gained a view family, so an
  extension built against 3.11.3's headers refuses to load instead of
  misreading it.
- `/` on integer tensors returns a floating tensor; code that relied on
  the truncating result should use `//`.
- `/=` on an integer tensor raises `RuntimeError`.

### Fixed

- Rectified Flow draws where the model is; DIAMOND's act keeps its memory
- draws follow the generator and stay on the input's device
- task wrappers report and swap their trunk's token table
- feature_info reductions measured at 32×32
- read a view through its offset and strides
- .to() carries the gradient back across devices
- Mask R-CNN post-processing and the detection preset
- zero_() writes zeros, where inf and NaN stayed NaN
- pad with what each reference feeds, and map boxes back
- float16 graphs stay off the M4's Neural Engine
- matmul takes a vector on either side
- load_state_dict copies into the tensors a module holds
- true division of integers gives floats
- the docstring examples run, and the bugs they turned up
- a float cast to int64 saturates, as it does on the CPU

### Added

- CPU reshapes are views that see each other's writes
- dim-0 slices and detach() share the tensor's buffer
- record in-place writes through slices (CopySlices)

---

## [3.11.3] — 2026-09-14

A patch release that checks the model zoo against the checkpoints it
publishes and fixes what that turned up, together with the
preprocessing, pooling, attention and shared-memory gaps found on the
way. 3.11.2 was never published; this follows 3.11.1 directly.

- **Checkpoints are compared against the models they came from.** The
  parity tool now covers 114 published checkpoints, transformers and
  CLIP included, and the defects it found are fixed: se_resnet computed
  a different function than its weights, cspnet activated at the wrong
  slope, sknet and maskformer shipped weights their own builds rejected,
  and BERT's `padding_idx` zeroed the trained vector it should only
  freeze.
- **Image preprocessing matches the reference pixel for pixel.** Resize
  and centre crop sat a column off, and downscaling did not antialias;
  a classifier's predictions on real photos now agree with the
  reference's.
- **Pooling and attention fill their gaps.** Max pooling returns
  indices that `MaxUnpool` can use, `MultiheadAttention` accepts
  `add_zero_attn`, separate projection weights, and masks alongside
  appended keys, and `index_put` fills trailing dimensions.
- **Shared Metal memory is shared.** `lucid.metal` shared tensors run
  ordinary ops, `.to()` between CPU and Metal returns an alias of the
  buffer instead of a copy, and a write through one alias shows through
  the other.
- **A compiled function no longer runs another call's executable.**
  `lucid.compile` keyed its caches on shapes alone, so `f(x, x)` followed
  by `f(a, b)` returned `a * a + 1`, silently. Both caches now key on how
  the inputs are wired.
- **Every public model method with parameters has a runnable example.**

### Changed

- The engine ABI version is 10. `TensorImpl`, `SharedStorage` and the
  compile `CacheKey` changed layout, so an extension built against
  3.11.1's headers refuses to load instead of misreading them.


### Fixed

- the two axes that reach the exporter and used to fall through it

- a folded weight is still a weight

- sknet ships weights its own floor rejects

- maskformer builds an encoder its checkpoints lack

- diamond offers the tag it cannot load

- the positional fallback dropped every buffer

- a rotted import aborted the whole parity collection

- se_resnet computed a different function than its weights

- cspnet activated at darknet's slope, not its weights'

- the layer diagnostic recorded views, not values

- cspnet split its cross-stages the way darknet does

- the gate discarded every parity failure

- padding_idx zeroed the trained vector it was meant to freeze

- CompressionAware was the one module the probe could not build

- keep timm's tag, or the parity check compares other weights

- lay out an empty namespace the way clang-format does

- an embedding with padding_idx or max_norm could not be trained

- partial assignment under no_grad froze the tensor it wrote

- in-place index_put_ under no_grad froze the tensor it wrote

- the compiled embedding backward trained the pad row

- the parity run removes what it downloads as it goes

- resize and centre crop sat a column off the reference

- stretch filters too, and is documented where it exists

- max_unpool's gradient is the derivative of what it computes

- masks widen with appended keys; MHA and index_put fill gaps

- MaxUnpool's indices come from pooling the unpooled size

- shared tensors run ops, and .to() shares the buffer it promised

- an executable is cached on how its inputs are wired

### Added

- quantization-aware models reach the exporter
- drop a QAT model's activation simulation on request
- a converted model exports through its own reference path
- rename a converted checkpoint's keys at load
- check that published checkpoints still fit
- an entry declares the architecture it was trained for
- the parity check reaches the transformers and CLIP checkpoints
- let a larger machine check the checkpoints over the cap
- an Architecture tab with interactive diagrams of the runtime
- the Architecture diagrams drop their toolbar and canvas box
- shrink images the way the reference does, antialiased
- max pooling returns its indices, and MaxUnpool can use them

---

## [3.11.1] — 2026-09-07

A patch release out of the first outside reports against 3.11.0. Five
issues and one pull request; two were live defects, three were already
fixed and are recorded here only so the reasoning is not lost.

### Fixed

- **A DLPack capsule that begins past its buffer was read from the
  buffer.** A DLPack tensor's first element is at `data + byte_offset`,
  and the Metal import built its array from `data` alone — every element
  shifted by `byte_offset / itemsize`, no error raised. The packed-strides
  check above it does not catch this: a leading-axis slice of a contiguous
  buffer is still row-major packed and merely starts further in. Reachable
  from any producer that slices — `mx.arange(12)[4:]` hands over a capsule
  with `byte_offset` 16, and `lucid.from_dlpack` returned elements 0-7
  where 4-11 were asked for. Refused now rather than honoured, which is
  the position `buffer_to_array` already took and this path was bypassing.
  (#79)

- **`lucid.coreml`'s module docstring shipped with a paste artifact.**
  Its first line ended `...run them on the ANE.rmfj`, so `help()`, pydoc
  and the docs site all showed it. Found and fixed by @Jah-yee. (#80, #81)

### Notes

Three reports were already fixed in 3.11.0 and are closed with the
measurements rather than silently: the Core ML emitters read `slope` and
`dim` — the keys the tracer writes — through a helper that raises on a
missing attribute instead of substituting a default, which is what let
both hide (#76, #77); and `lucid/` is at zero string type hints, checked
by parsing rather than grepping (#78).

---

## [3.11.0] — 2026-09-07

### Removed

- drop `DDPMUNet` and `efficientdet_config` from their family namespaces —
  the last two exceptions to "a family exports its five contract slots and
  nothing else". They are `_DDPMUNet` and `_efficientdet_config` now, in the
  same modules as before. 3.9.0 already took `DDPMUNet` off `lucid.models`'s
  top-level surface; this finishes the same move one level down. The U-Net is
  still what NCSN and Score-SDE build their score network from, imported from
  `lucid.models.generative.ddpm._model`. `efficientdet_config` was the only
  public `*_config` builder in 65 families, and it rendered on the docs site
  among EfficientDet's eight factories as though you could load weights with it

### Changed

- `TransformerModel.__init__` takes its config and nothing else. `encoder_only`
  was a keyword-only constructor argument, which made `TransformerModel` the
  only one of 38 direct models whose signature was not `(self, config)` — the
  contract puts every variation in the config, and this one now lives there as
  `TransformerConfig.encoder_only`. Nobody outside the family passed it; the
  two classification heads that did now build from
  `replace(config, encoder_only=True)`. Existing checkpoints load unchanged,
  since the field defaults to `False`

### Fixed

- export DIAMOND's six contract symbols from `lucid.models`. `DIAMONDConfig`,
  `DIAMONDModel`, `DIAMONDForWorldModeling` and the three factories were
  imported into `lucid/models/__init__.py` and left out of `__all__`, so
  `from lucid.models import *` did not bring them and anything reading
  `__all__` could not see them. Every other family's Config, model and
  factories are there — 73 configs, 38 models, 93 task wrappers — and DIAMOND
  was the only gap
- a saved graph could not be loaded back, and said so by crashing
- the classifier heads return what their task bases promise
- the package was untyped, and mypy had been saying so
- a padded output was being read as a packed one
- read a package's outputs at the type it declares
- say why the graph was not built, instead of falling back mutely
- diagonal over the trailing axes, at any rank
- trilinear resampling reads the grid the model asked for
- grid_sample reaches the trace, and Core ML has always had it
- a compiled model must answer its input, not the traced one
- drop a node only when dropping it is safe
- emit gather_along_axis for the opset the writer declares
- let the public entry points be introspected
- int8 weights in a float32 body
- refuse to verify an image export against non-pixel input
- a third of the public callables had no readable signature
- refuse a sampling forward instead of freezing its draw
- float16 keeps its integers, and the plan says why it matters
- fit palettes in single precision, and cross the options
- sparsity beside state segfaulted Core ML's loader
- a reopened package is the package that was written
- a failed export no longer destroys the package it replaces
- refuse a comparison that cannot tell right from wrong
- count the inputs before pairing them off
- record a bitwise op's operands in the trace
- a lifted draw is the package's input, not the model's

### Added

- Lucid and MLX stop copying tensors between them
- Lucid writes Core ML packages itself, and reaches the ANE
- the first transformer exports, and verification stops lying
- language models export, and integers stop being floats
- detection and segmentation export, and two silent defaults die
- every rank of conv and pool, the norms, and dead ops dropped
- name every operation the gap against compile still holds
- a detector's boxes are part of the detector
- int8 weights, and the benchmark that was lying about them
- a package an app can open, not only numbers that agree
- labels, so Vision has something to return
- one package for several shapes, found by tracing twice
- shape ranges, and the baked constant that aborted the compiler
- state that persists, and the buffer write that never did
- several entry points over one copy of the weights
- the last operations, and why three of them cannot be written
- erfinv leaves the stub list
- 3-D pooling, through the SDK's 4-D operation
- conv_transpose3d, through the convolution's data gradient
- conv_transpose honours groups and dilation on every backend
- grid_sample, once the spatial axes are flattened
- complex tensors, and the buffer sizes they exposed
- stage the window partition under Core ML's rank cap
- translate unfold_dim and pow_scalar
- say which half failed when Core ML will not plan a model
- say when a result was computed on the host, and export bert
- palettization and sparsity, and the compute unit they need
- export the families the exclusion list said it could not
- reconcile mixed dtypes, and stage the rank-6 upsample
- two more detector families, and an honest empty-constant refusal
- export the rank-6 attention, and record meshgrid's operands
- let a caller name the systems a package has to run on
- cover roformer, and refuse `rand` for the reason `randn` is
- measure what float16 costs a particular model
- time a package, and re-measure what the accelerator buys
- a model's random draws can be its inputs
- train a model against the compression it will ship with

### Performance

- stop emitting an operation for `contiguous`
- write down the work that does not depend on the input
- stop holding the interpreter lock across a prediction

---

## [3.10.2] — 2026-09-01

### Fixed

- **DIAMOND's self-attention took its residual from the wrong tensor.**
  The released block reassigns `x = norm(x)` before using it, so the
  residual leaves the *normalised* stream; `out_proj` is zero-init, which
  makes an attention block exactly its group norm at initialisation. Adding
  to the raw input instead left the world model blind to its image input —
  the network output pinned at a constant for every sigma and the rollout
  emitted black frames. Denoise-identity PSNR at sigma=1.0: 6.62 dB → 29.92 dB.

- **`conv_in` was fed its inputs in the wrong order and at the wrong scale.**
  The conditioning images come first — the history oldest to newest for the
  denoiser, the previous full-resolution frame then the upscaled low-resolution
  one for the upsampler — each divided by `sigma_data`, and the noised frame
  last, scaled by `c_in`. The checkpoint settles it: `conv_in`'s
  per-input-channel weight norms run 0.436, 0.437, 0.520, 0.676 across the four
  history frames and 2.365 for the noised one. The upsampler was returning pure
  colour noise: 14.40 dB against 21.52 dB for plain nearest upscaling, and
  24.96 dB once corrected.

- **Sampled frames escaped the 8-bit grid.** A rollout is autoregressive, so a
  denoised frame becomes the next one's conditioning — and the network was only
  ever conditioned on frames that came out of a byte. `denoise` and `upsample`
  clamp to `[-1, 1]` and truncate to 8 bits, as the released `wrap_model_output`
  does. Output range was `[-1.392, 1.369]`; it is `[-0.984, 0.977]` now.
  Training passes `quantize=False`: a quantiser has no gradient, and the
  released loss is computed on the unwrapped estimate too.

- **`sigma_offset_noise` was never folded into sigma.** The released code takes
  `sqrt(sigma^2 + sigma_offset^2)` first and hands that to every
  preconditioner, `c_noise` included. A CS:GO step at `2e-3` was being told it
  was at `2e-3` when the frames it was trained on carry `0.1`.

- **The U-Net resized onto its skips instead of padding.** The release pads its
  input up to a multiple of the total stride and crops the result back, so every
  resolution halves and doubles exactly — 30 becomes 32 here. Resizing each
  decoder stage onto its skip gets the shape right and puts the features on a
  pixel grid the network never produced in training. `Upsample` is a plain
  factor of two again, as it is in the release.

- **The sampler started at `sigma_max` variance rather than unit variance**, and
  scaled the `noise` argument on the way in, which made it unusable for
  reproducing a rollout. Both now match the released sampler.

- **`bicubic` was documented on `nn.functional.interpolate` and not
  implemented.** Anyone who asked for it got `ValueError: Unsupported
  interpolation mode`. It is implemented now — the cubic convolution kernel at
  `A = -0.75`, separable, differentiable, and agreeing with the reference
  implementation to 1.6e-05 worst case over the shapes tested. DIAMOND's
  upsampler uses it for its low-resolution conditioning image, which is how the
  training pairs were built.

- **DIAMOND's initialisation did not match the release.** `out_proj`, each
  residual block's second convolution and `conv_out` are zero-init, and
  `Downsample` is orthogonal-init. None of this affects loading a checkpoint;
  all of it affects training from scratch.

### Added

- `imagine_frame(cond_sigma=...)` exposes the level the history is noised at.
  The released CS:GO sampler uses `0.005`; Lucid always passed zero, which tells
  the network the history is at sigma 1.

### Changed

- `safetensors` is a runtime dependency rather than an extra. Every pretrained
  weight in the zoo is a safetensors blob, so `pretrained=True` — the advertised
  path — died with `ModuleNotFoundError` on a clean install.

## [3.10.1] — 2026-09-01

### Fixed

- **DIAMOND's CS:GO weights could not express a single valid CS:GO
  action.** The game's action is not one of 51 choices — it is 51
  components combined: 11 keys, 2 mouse buttons, 23 horizontal bins and
  15 vertical ones. Both mouse groups are always one-hot (the "not
  moving" bin is still a bin), so *every* valid action sets at least two
  components, and an index expresses none of them.

  The released model runs that multi-hot row through the same embedding
  matrix as an index, by matrix product instead of lookup. Lucid loaded
  the matrix — correctly, at the right shape — and implemented only the
  lookup, so 3.10.0 shipped CS:GO weights that were unusable for the
  game they were trained on. `conditioning()` takes
  `(B, L, num_actions)` now as well as `(B, L)`, and a one-hot row
  reproduces its index exactly.

  This is the same failure as the upsampler fixed in 3.10.0 — weights
  loaded, no path to use them — and the end-to-end test added there
  missed it because the test passed integer actions, inheriting the
  implementation's assumption instead of checking it against the game.

## [3.10.0] — 2026-08-31

### Fixed

- **DIAMOND's CS:GO upsampler could not be run.** The module was built,
  loaded 51M parameters from the released checkpoint, and was called
  from nowhere: a rollout stopped at 30x56 and the second diffusion
  model was dead weight. `upsample_frame()` and `upsample()` reach it
  now, so a rollout runs 30x56 -> 150x280 as the released configuration
  intends. `noise_previous_obs` was inert for the same reason — the
  embedding existed and nothing passed it a level; it now noises the
  history during training and tells the network at what level.

- **The engine reported the wrong version of itself.** `LUCID_VERSION_STRING`
  still read `0.9.0-dev` after the release bumped `LUCID_VERSION_MINOR` from
  9 to 10, so `lucid._C.engine.__version__` and the engine's own
  `version_string()` contradicted the macros beside them. It reads `0.10.0`
  now.

- `clip` and `relu6` disagreed with themselves at the bound: the gradient
  came out differently depending on whether it was asked for by
  `backward()` or by `autograd.grad(create_graph=True)`. The two ops want
  *opposite* conventions there — the reference's `clamp` passes the
  gradient at the bound and its `hardtanh` does not — and they were
  sharing one inclusive mask. `in_range_mask` now takes the convention as
  an argument. Surfaced through `F.two_hot`, which puts a value on a
  bound whenever the encoded scalar lands on a bin; on a symmetric grid
  that includes zero, so a zero reward hit it every time.

- **Dreamer v1** ran its convolutional encoder and decoder under ELU. The
  released implementation carries two activations — `dense_act` is ELU and
  `cnn_act` is ReLU — and the paper states the first while saying nothing
  about the second. `DreamerConfig` gains a `cnn_act` field defaulting to
  `"relu"`; `act_fn` continues to drive the RSSM and the dense heads. The
  measured effect on control is inside seed noise, so this is a fidelity
  correction rather than a performance one.

- **Stable Diffusion** built every `GroupNorm` at the framework's default
  epsilon of `1e-5`. The release uses `1e-6` throughout the autoencoder and
  inside the U-Net's spatial transformers, keeping `1e-5` only for the
  U-Net's residual blocks. Agreement with the released checkpoint improves
  from `9.2e-05` to `4.5e-06` on the U-Net. Affects anyone loading
  `stable_diffusion(pretrained=True)`; no interface change.
- `stable_diffusion_gen`'s docstring said `pretrained=True` raises. It
  loads — the sampler takes the same published checkpoint the base factory
  does.
- **DreamerV3** weighted each imagined step by the continuation probability
  up to *and including* it, so the first imagined step was worth `pcont[0]`
  (about `0.52` at initialisation) rather than `1`. Every other Dreamer
  family, and DreamerV3's own constant-discount branch, open at `1`. The
  effect was a spurious scale on the actor and critic objectives.
- Stable Diffusion's two factory doctests each built the full 943M-parameter
  model — about three gigabytes — to read one or two configuration fields,
  and the unit tests built six more to count parameters. The examples now
  read the configuration (the construction is shown but skipped) and the
  tests build under `shadow_alloc`, which counts the same numbers without
  allocating storage. `test_models_stable_diffusion.py` drops from ~57s and
  several GB to 1.0s and 0.18 GB; the counts asserted are unchanged.
- **`GroupNorm` and `BatchNorm` on CPU** accumulated a group's mean and
  variance in a single `float` with a serial sum, so their accuracy fell in
  proportion to how much the layer reduced — measured `7.8e-07` over four
  thousand elements against `2.1e-04` over a million. Widening the
  accumulator makes the error flat in the group's size (`1.1e-07` at a
  million) and removes a CPU/Metal divergence that grew with resolution.
  Parameter gradients are now roughly eighty times more accurate than the
  reference framework's on a million-element reduction. Affects every model
  with either layer at a large feature map; the largest observed effect was
  on Stable Diffusion's autoencoder at 512 pixels, `2.7e-03` to `1.0e-05`.

- the documented ways to build these fail

- publish the config parameters a family inherits

- a filter that matches nothing is not a passing validation

- the span head returns what BERT's returns

- the sidebar dropped members and named the wrong model

- the DIAMOND architecture followed the paper, which under-specifies it. The released checkpoints name four things the text does not — the reward model reads a transition rather than a frame, its downsamples sit between stages, its head emits five numbers without a bias, and the actor-critic's residual block is not the denoiser's — plus `sigma_offset_noise` and the middle blocks' attention. Building from the text alone left the parameter count twenty percent short with no way to close it.

- the DIAMOND CS:GO decoder held one width per resolution. Each resolution's last block steps down to the next one's, and holding the width builds a network 43M larger that trains perfectly well and is not the published one. The same port fixed a U-Net that assumed clean halving — 30 rounds up to 15 then 8, so the decoder has to resize to each skip, which a square 64 never reveals.

### Performance

- batch the two guidance passes

### Changed

- task wrappers get a base, fifteen tasks become eight

- group each domain's shared modules under _common/

### Added

- **Every family added this cycle now has an end-to-end test.**
  `test_models_recent_e2e.py` takes the sixteen families added since
  2026-07-27 — NICE, RealNVP, Neural ODE, Flow Matching, Rectified Flow,
  Score SDE, MeanFlow, DiT, VQ-VAE, CLIP, Stable Diffusion, Dreamer v1 to
  v3, and DIAMOND for both Atari and CS:GO — and runs each one through
  its *factory*: one training step with the gradients checked against the
  parameter list, then the inference path with the output shape and
  finiteness checked.  The families' own tests all reach inside, which is
  how a module could be constructed, assigned, filled from a checkpoint
  and callable from nowhere while every gate stayed green.

- register the five wrappers nothing could build
- add MeanFlow, the flow that stops integrating
- add DiT, the diffusion model without a U-Net
- port the two published DiT-XL/2 checkpoints
- **DIAMOND**, the world model that predicts frames instead of latents (Alonso et al., NeurIPS 2024). A conditional diffusion model over pixels, in EDM's parameterisation so three denoising steps suffice where DDPM's drifts within a hundred. Three factories — `diamond`, `diamond_world_model`, `diamond_csgo` — and the paper's four conditioning-free design decisions asserted rather than assumed.
- **DIAMOND's released agents**, ported: 26 Atari 100k agents and the CS:GO world model, re-hosted under `lucid-dl/diamond`. Parameter counts match the release exactly — 13,536,584 per Atari agent, 381,642,502 for CS:GO. The tag is a game name because Atari's minimal action set differs per game, and it carries that number so the caller need not.

### Tooling

- `tools/convert_weights/diamond.py`, and the DIAMOND recipe registered with the conversion CLI.


---

## [3.9.0] — 2026-08-25

> **Upgrading from 3.8.x.** `lucid.models`'s top-level surface lost 43 names
> (see **Removed**). Nothing was aliased, so importing one of them from
> `lucid.models` now raises `ImportError` rather than warning. All 43 are still
> importable, from the module that owns them — `lucid.models._protocols` (9),
> `lucid.models.generative` (7), `lucid.models._mixins` (6),
> `lucid.models._meta` (2), and the family package for the rest, e.g.
> `from lucid.models.generative.ddpm import DDPMUNet`. No capability was
> removed and the engine ABI is unchanged (8).
>
> Ten factory names also lost a `v1` suffix (see **Changed**) —
> `mobilenet_v1` → `mobilenet`, `yolo_v1` → `yolo`, and their variants. These
> are renames, not removals: the models, weights and behaviour are unchanged.

### Added
- add CLIP and the multimodal domain — four paper-cited ViT variants (B/32, B/16, L/14, L/14@336px) with pretrained weights on the Lucid hub, verified against the reference to 3.8e-07..1.5e-06 relative error
- add CLIPTokenizer and CLIPTokenizerFast — byte-level BPE with the paper's end-of-word marker; the fast path runs the merge loop in C++ by folding the marker into a single codepoint
- add AutoModelForZeroShotImageClassification and the zero-shot-image-classification task

- add Stable Diffusion — latent diffusion with a spatial KL autoencoder, a cross-attention UNet, a DDIM sampler and classifier-free guidance; conditioning is injected rather than owned, and at the default width it is CLIP ViT-L/14's

- add scaled_linear to BetaSchedule and make_beta_schedule — linear in sqrt(beta), which is what the released diffusion models use and is a different curve from linear between the same endpoints

- publish Stable Diffusion weights on the Lucid hub — pretrained=True downloads, SHA-verifies and loads both sub-models, verified against the reference to 9.2e-05 (U-Net) and 2.7e-04 / 1.4e-04 (autoencoder)

- sample with PNDM, because that is what the release ships

### Removed

- remove 43 entries from lucid.models's top-level surface — protocols, mixins, model_family_meta, ConfigT, RSSM, the diffusion schedulers, DDPMUNet, family-specific Output dataclasses and the Literal aliases. All remain importable from their own modules (lucid.models._protocols, lucid.models.generative, the family packages); only the top-level shortcut is gone

- drop the stable_diffusion_v2 factories — the released configuration could not be read from the primary source, and the field that decides its attention shape is named for the opposite of what it means

### Changed

- drop the `v1` suffix from every model name that carried one — `mobilenet_v1` is now `mobilenet` (and `mobilenet_v1_025` → `mobilenet_025`, `_cls` variants likewise), `yolo_v1` is now `yolo`, `yolo_v1_tiny` is now `yolo_tiny`. The classes follow: `MobileNetV1` → `MobileNet`, `YOLOV1Config` → `YOLOConfig`, `MobileNetV1Weights` → `MobileNetWeights`. A first version does not need a version in its name, and these now match the display names the docs site was already using. `v2`/`v3`/`v4` keep their suffixes; the published weight repositories keep their URLs, so `pretrained=True` still resolves

- move QuickGELU, ResidualAttentionBlock and TransformerTower into the CLIP family — a domain-level module is for what several families share

### Fixed

- implement the released sampler's steps_offset and final-alpha settings — the per-step arithmetic already matched but the trajectory visited 999, 899, ... where the reference visits 901, 801, ...

---

## [3.8.0] — 2026-08-19

### Added

- add lucid.diffeq — fixed-step explicit Runge-Kutta ODE integrators
- add adaptive-step Runge-Kutta with dense output
- decouple the fixed-step integration grid from the output times
- add odeint_dense, a continuous solution over an interval
- add odeint_adjoint, constant-memory backpropagation

- add odeint_event, integrating until a condition fires

- tuple-valued state and Adams multistep methods

- implicit Runge-Kutta methods

- add dopri8, closing the last reachable method gap

- make the event time differentiable

- fuse the implicit solver's per-iteration host reads into one engine op

- double-backward formulas for linear, silu and gelu

- divergence helpers for continuous normalizing flows

- add Neural ODE, the zoo's first continuous flow

- add Flow Matching, simulation-free flow training

- add the Rectified Flow family

- accept float16 across the CPU backend

- measure the audit's coverage instead of asserting it

- install the audit sweep as `lucid-audit`

- show one progress bar per subsystem while the sweep runs

- take integers in tri, max and min on the CPU

- take integers in trace, and record the dtype contract

- relu takes integers on the CPU

- relu6, clip and masked_fill take integers on the CPU

- real-valued ops promote integers instead of truncating them

- bfloat16 is a real dtype, not an alias for float16

- integer matmul on Metal, narrow integers in the sort family

- complex tensors carry a gradient

- diff every run against a recorded coverage baseline

- eleven ops gain a graph-mode derivative

- make lucid-audit the whole diagnosis, not the first half

- implement the training paths the audit had only declared

- close the last three gaps the audit had left as judgement calls

- implement the four features the zoo only declared

- chunk the suite, and un-break the RealNVP mirror

- take PackedSequence into the recurrence, and chain parametrizations

- add VQ-VAE, with vector quantisation as a core nn layer

- add the world-model framework and PlaNet as its first user

- latent overshooting, CEM planning, deterministic rollouts

- `Dreamer` (Hafner et al., 2020) — PlaNet's world model with a learned actor and critic in place of its planner, trained on imagined trajectories via TD(λ) returns. Factories `dreamer` / `dreamer_world_model`; no pretrained weights were published.
- `WorldModelConfig` — shared Tier-2 config for the world-model families, carrying the fields PlaNet and Dreamer state identically.
- `"elu"` accepted by every generative family's `act_fn`.

- add DreamerV3 — free bits and percentile return normalisation

- add the DreamerV3 family and its six paper-cited size rungs

- add a block-diagonal recurrence to the RSSM, behind blocks

- add Dreamer's discrete-control setting for Atari and DMLab

- add nn.NoisyLinear and nn.functional.noisy_linear

- add PrioritizedSequenceReplay and SumTree to lucid.utils.rollout

- add Score-SDE, and give the ODE sampler to lucid.diffeq

- exact likelihood, conditional sampling, and the gates it skipped

### Fixed

- stop grad() from writing .grad on leaves outside inputs

- resolve "rk4" to the same method the reference ODE library does

- size an adaptive method's first step from the error estimate's order

- run the backward of a Function that returns several tensors

- coerce and promote scalar operands the way the operator form does

- fail loudly, honour seminorm, and say what the interpolant is

- stop grad() at the tensors it was asked about

- stop the in-place activations dropping their own derivative

- give prod / max / min their own graph-mode rule

- stop the CPU relu turning NaN into zero

- float_power and x.to(tensor) raised NameError on every call

- close the CPU dtype gaps the audit found

- embedding segfaulted on a float index tensor

- embedding over-read its index buffer on int8 and bool

- lu_solve read its pivot vector at the wrong width

- gather read and wrote outside its buffer

- check the shape contract in gather, and the cut points in split

- three more crashes on degenerate inputs

- the sweep completes, and two of its own findings were artefacts

- stop counting questions that cannot be asked as ones that failed

- NaN through max, min, sort and the arg-reduces

- NaN through pooling, and stop demanding it where it cannot go

- in-place ops discarded their own derivative

- in-place ops kept a handle on the input they overwrote

- casting to an integer dtype ends the graph

- hypot overflowed, and the cumulative scans dropped NaN

- two wrong CDFs, and validation that was never armed

- gelu had two meanings, and a calibrated observer could not be reloaded

- two axes were asking questions their targets do not answer

- read the schema in the ops that build their own forward

- close the remaining dtype gates on both devices

- NaN through minimum/maximum, and the gradient of ceil_

- refuse in-place writes to a leaf that requires grad

- the scaled functions, log1p, and lgamma's left half

- moments evaluated outside the range they hold on

- bool scans, integer cubes, and dropout's integer mask

- NaN through threshold, entr, and Metal's unfold padding

- Binomial could not score its own samples

- cholesky reported success on a matrix it could not factor

- the in-place binary ops never joined the graph

- five axes were asking questions their targets do not answer

- tensordot on half, grid_sample on an integer image

- batch_norm's statistics ran at the buffers' dtype

- the dtype axis is at zero — fold, MHA, and differentiating an int

- fill_, copy_ and nn.init wrote around the autograd graph

- three discriminators, one of them undone by an earlier fix

- the last three defects, and the audit reaches zero

- norm dispatches by rank and axes, as it always documented

- keep the live display to itself while the sweep runs

- empty matrices have decompositions, and LAPACK is not asked

- eig returns complex, and complex128 exists to hold it

- lu_factor takes any shape, because getrf always did

- the vacuous cells were the instrument, and one was not

- reach the nn.Module classes, and EmbeddingBag never trained

- an op given a Metal tensor must not answer on the CPU

- the adjoint of a half-spectrum transform is not its inverse

- max_unpool allocated from an unvalidated output_size

- vander built its exponent at a hardcoded dtype

- a backward node that could not say what it was

- gather and contiguous get graph-mode; where gives its back

- draw LKJ factors at the concentration asked for

- index and assign the elements the key actually names

- return the statistic and the window that were asked for

- make the transforms invert and report their Jacobian

- say so when a lazy layer's parameters were read too early

- call the collate_fn that was passed, and take an IterableDataset

- make a lazy layer train when the optimizer was built first

- scale smooth L1 by beta and make poisson's `full` do something

- make zero_grad(set_to_none=False) leave a zero buffer

- sample without replacement when asked to

- derive the predicate sets from the dtype registry

- accept any integer target in multilabel_margin_loss

- broadcast value and batch_shape together in log_prob

- keep LambdaLR's lambdas out of its state_dict

- propagate tsit5's fifth-order solution, not its embedded fourth

- demangle node_name instead of stripping a digit prefix

- clamp complex abs against the input's own lane width

- close every confirmed finding in the model-zoo audit

- stop the doctests writing checkpoints into the repo

- refuse the shapes lstsq and householder_product cannot compute

- one meaning for a bool attn_mask, whichever path runs

- check rank before it becomes a buffer size

- encoding nothing produces nothing

- stop quantization dropping the padding spec; open up polygamma

- checkpoint a segment whose inputs are constants, or a scalar

- validate rank before indexing a shape with it

- rebuild the model summaries, and gate them so they cannot drift again

- stop the encoder activating twice at the residual boundary

- keep requires_grad when assigning into a whole tensor

- stop DreamerV3's evaluation pass from moving the return normaliser

- correct four DreamerV3 defaults against the paper's Table 4

- correct Dreamer and DreamerV2 defaults sourced from the wrong place

- stop lucid.linalg.inv factorising an empty matrix

### Changed

- give the engine ops one shared operand check
- name the package's callables and cache its derived flags

- rename the VQ-VAE family identifier to vqvae

### Performance

- find the event time by Illinois rather than bisection
- make the implicit solve stop on the step, and fuse rk_combine
- vectorise the error norm and thin the per-stage Python

### Tooling

- drop the artefact fence now that nothing writes them


---

## [3.7.1] — 2026-07-27

### Added — RealNVP, the multi-scale affine-coupling flow

The second family in the flow lineage, and the one that made
exact-likelihood flows work on natural images.  `RealNVP` (Dinh,
Sohl-Dickstein & Bengio, 2016) gives the coupling layer a learned scale
as well as a shift, so the map is no longer volume-preserving and the
density can concentrate where the data needs it.  Ten factories cover the
paper's Table 1 datasets — `realnvp_cifar`, `realnvp_imagenet32`,
`realnvp_imagenet64`, `realnvp_lsun`, `realnvp_celeba`, each with a
`_gen` head.

Each scale runs three alternating checkerboard couplings, squeezes,
runs three alternating channel-wise couplings and factors out half its
dimensions; the last scale ends with four checkerboard couplings.  The
logit preprocessing lives inside the model so its log-determinant is part
of the reported bits/dim.  The flow infrastructure NICE introduced in
3.7.0 carried this family with no additions.



### Added

- add RealNVP, the multi-scale affine-coupling flow

### Fixed

- discover api-data slugs from the manifest, not emitted JSON

---

## [3.7.0] — 2026-07-27

### Added — NICE, the model zoo's first normalizing flow

The generative zoo gains its first exact-likelihood family. `NICE`
(Dinh, Krueger & Bengio, 2014) trains by maximising the true data
log-density rather than a bound: additive coupling layers have a unit
Jacobian determinant, so the whole density is one forward pass plus a
learned diagonal scaling, and sampling is the same graph run backwards.
Eight factories cover the paper's four experiments — `nice_mnist`,
`nice_tfd`, `nice_svhn`, `nice_cifar`, each with a `_gen` head.

Shared flow infrastructure lands with it: `NormalizingFlowConfig` (a
sibling tier to `DiffusionModelConfig`), logistic / Gaussian prior
density and sampling helpers, and the `NormalizingFlowOutput` dataclass
carrying latent, log-determinant and exact log-probability.

This release also collects the coverage-directed correctness sweep that
landed on `main` since 3.6.0 — every entry below.



### Fixed

- register quantization modules in sidebar + labels (unblocks Pages)

- max_pool2d backward mis-placed gradients on metal for non-divisible input

- trace quantized_matmul so compiled quantized layers fall back to eager

- correct CPU SDPA with a partially broadcast mask

- keep observers and qparams on the observed device

- support int8 tensors so static-quant graphs compile

- correct dilated conv dW and linalg.norm numerics

- sync TensorImpl metadata with its backing storage

- accept non-divisible sizes in adaptive max pooling

- correct negative-step slicing and stop empty ranges segfaulting

- run every image transform on the input's device

- reject out-of-range embedding indices instead of reading past the table

- keep crossvit's bicubic-resize coordinates on the input device

- apply the embedding bounds check to EmbeddingBag too

- return nonzero / unique on the input's device

- keep cast parameters as leaves so .double() models can train

- restore pad_packed_sequence data and put helpers on the input device

- make LBFGS converge instead of stalling after one step

- stop CPU float16 casts from crashing the process

- sample and score on the parameter's device

- correct erfinv's domain and reject float gather indices

- re-export the weight enums for bert, gpt, gpt2, roformer and ddpm

- make api-data member ordering deterministic

- let forward() annotations resolve at runtime

### Added

- route masked/decode attention through fused memory-efficient SDPA

- add state_dict / load_state_dict to every LR scheduler

- add NICE, the model zoo's first normalizing flow

### Performance

- route ViT attention through the fused memory-efficient SDPA
- route model-zoo attention through fused SDPA
- run the attention probe for fused-SDPA graphs

---

## [3.6.0] — 2026-07-06

### Added — Torch-grade quantization subsystem (PTQ · dynamic · QAT · graph-mode)

A complete `lucid.quantization` stack lands, matching the reference framework's
`nn.quantized` / `nn.qat` / `nn.intrinsic` surface and **accelerated end-to-end**:

- **Weight-only int4/int8 acceleration through `convert()`.** `QuantizedLinearMLX`
  runs MLX's genuine group-wise low-precision GEMM (`quantized_matmul`) on Metal —
  ~2.5–3.2× faster decode + ~3.55× smaller weights — and is *device-transparent*
  (the GEMM runs on Metal, the result returns to the input's device), so it
  accelerates inside an otherwise-CPU model. Wired into `convert` /
  `quantize_dynamic` when the MLX backend is active; the dequantize-to-float path
  stays the reference-accurate default.
- **`QFunctional`** (quantized `add` / `mul` / `cat` / `add_relu`) — residual
  skip-adds and Transformer residuals now quantize end-to-end (ResNet / BERT).
- **Full observer suite** — `FixedQParamsObserver`,
  `MovingAveragePerChannelMinMaxObserver`, `PlaceholderObserver`, `NoopObserver`,
  alongside the existing min/max, moving-average, per-channel, and histogram observers.
- **QAT & fusion completeness** — rank-generic `ConvBn{1,2,3}d` /
  `ConvBnReLU{1,2,3}d` (BN folded in-forward so BN keeps training under the STE),
  QAT fused `ConvReLU{1,2,3}d` / `LinearReLU` / `Embedding`, and `fuse_modules_qat`.
- **Quantized module breadth** — `ConvTranspose{1,2,3}d`, `EmbeddingBag`
  (sum/mean/max), and quantized activations (`Sigmoid` / `Hardswish` /
  `Hardsigmoid` / `Tanh` / `ELU` / `LeakyReLU`).
- **Dynamic quantization** — `dynamic.Linear` + `dynamic.LSTM` (int8 weights,
  runtime activation quant, calibration-free) for Linear-/RNN-heavy inference.
- **Calibration safety** — `convert` / `prepare` / `quantize_dynamic` now warn on an
  uncalibrated observer or a zero-match `QConfigMapping` instead of silently
  collapsing to a `scale = eps` degenerate grid.

### Fixed — quantization correctness (EmbeddingBag kernels, Parameter deepcopy)

- **`EmbeddingBag` CPU kernel** read indices as int32 (the default is int64) and
  seeded `max` pooling with `0` (masking all-negative bags) — both fixed with a
  dtype-aware index read, a `lowest()` seed, and an empty-bag → `0` guard.
- **`EmbeddingBag` GPU kernel** was rewritten scatter-free (segment one-hot →
  matmul for sum/mean, masked-max for max) after an MLX `scatter_add` rank mismatch.
- **`Parameter` now survives `deepcopy`** — `prepare` / QAT deep-copy no longer
  demotes a `Parameter` to a plain tensor (via `Parameter.__deepcopy__`); the
  quantized `_C.engine` type stub also gained its typed `quantized` submodule.

### Documentation — NumPy-format docstrings across the quantization surface

Every public class / function in `lucid.quantization`, `nn.quantized`, `nn.qat`, and
`nn.intrinsic` now carries a full NumPy-style docstring (Parameters / Returns /
Notes / Examples) that renders as per-parameter cards on the docs site — the
observer suite, `QConfig` mapping, `QuantizedLinearMLX`, the dynamic modules, and
the low-precision `_qgemm` GEMM wrappers included.

### Fixed — degenerate matmul crashes, integer remainder, integer cumsum overflow

A batch of small correctness/stability fixes surfaced by an audit:

- **Degenerate matmul no longer crashes.** Realizing an *empty-output* matmul
  (e.g. `(0,4) @ (4,3)`) via `.numpy()` / repr SIGSEGV'd on Metal — the GPU
  download ran `contiguous()` + `eval()` before the `numel == 0` short-circuit;
  the guard is now hoisted above the MLX ops. A *zero-contraction* matmul
  (`(2,0) @ (0,3)`, K = 0) crashed the CPU path with a BLAS error
  (`lda must be >= MAX(K,1)`); the backend now skips `cblas_*gemm` for M/N/K = 0
  (the zeroed output is already correct).
- **Integer `remainder` is the floored modulo.** It followed the sign of the
  dividend (acting like `fmod`) because integer division truncates toward zero —
  `remainder([-7], [3])` gave `-1` instead of `2`. It now routes through the
  integer-correct floored division so the result has the sign of the divisor and
  `(a // b) * b + remainder == a`. Float behaviour is unchanged.
- **Integer `cumsum` / `cumprod` promote to int64.** They accumulated in the
  input integer dtype and silently overflowed (`int32` wrapped), while `sum`
  already promotes — now they match, mirroring `sum`/`prod`.

### Fixed — GPU optimizer step leaked unbounded memory

`optim.step()` wrote each parameter back as an *unevaluated* MLX array, so on the
GPU (Metal) path every step composed its update on top of the prior step's still-
lazy graph — pinning all prior steps' compute → **unbounded active-memory / RSS
growth until OOM** (Adam / SGD / SGD-momentum / RMSprop, ~60-90 B/step, +31 MB
RSS per 400 steps). It only surfaced in loops that *don't* call `.item()` every
step (sparse logging); `mx.synchronize()` drains the queue but does not eval the
never-submitted lazy arrays. `Optimizer::step` now flushes the step's updated
GPU parameter arrays with a single batched `mlx::core::eval` — near-zero cost
(the next forward forces this compute anyway) and no host copy. Active memory is
now flat across 500 steps (regression test added). The CPU path mutates in place
and was unaffected.

### Changed — comparison / bitwise / floor-division now broadcast (NumPy-style)

`<`, `<=`, `>`, `>=`, `==`, `!=`, `&`, `|`, `^`, `<<`, `>>` and `//` previously
required identical operand shapes; they now broadcast like the arithmetic ops
and every reference framework — `x < 0.5`, `mask & 0xF0`, `x // 16` no longer
need a full-shape right operand. Internally this let scalar promotion produce a
0-dim constant instead of materialising the left operand's full shape, which
(a) skips a buffer allocation in eager and (b) is what lets **scalar arithmetic
(`x * 0.5`, `1.0 - x`, `(x - μ) / 2`) ride the symbolic-batch compile path** —
a full-shape scalar pinned the trace-time batch and aborted MPSGraph. With this
plus the view-op fix below, `where`, manual LayerNorm and most hand-written
arithmetic now compile under symbolic batch.

### Changed — `lucid.compile(..., dynamic=True)`: symbolic batch by default, never crashes

`dynamic=True` previously raised `NotImplementedError` (later: required an env
opt-in for the symbolic path). It now **attempts a single symbolic-batch
executable shared across all batch sizes by default**, guarded by a per-model
safety gate decided on the first trace:

- **gate clears the graph** → one symbolic executable, reused for every batch
  size (no recompile when the batch changes). Transformers, CNNs, MLPs and
  hand-written arithmetic (`x*0.5`, `where`, manual LayerNorm) all qualify
  (parity ≤ 7e-7 across batch sizes).
- **gate rejects it** — the graph bakes the batch into a constant MPSGraph can't
  infer (explicit broadcast / `expand` / `repeat`, a `concat`/`stack` on the
  batch axis, or a batch-shaped factory like `zeros_like(x)` / an RNN's zero
  hidden init) — or the symbolic lowering otherwise fails (off-dim-0 view) →
  robust **per-shape static caching**. Correct, never crashes — just recompiles
  per distinct shape.

So `dynamic=True` never crashes or silently mis-shapes a real model: it shares
one executable where provably safe and falls back to per-shape static otherwise.
`LUCID_COMPILE_DYNAMIC=0` forces pure static (no symbolic attempt). The compiled
training step (`make_step`) stays per-shape static.

The same applies to `make_step(..., dynamic=True)`, which is always per-shape
static (the backward graph of common reductions aborts under a symbolic batch).

### Fixed — symbolic-batch view ops (the keystone that unlocks transformers + CNNs)

Under the symbolic-batch path, the compile emitters for the **view ops** (`reshape`
/ `flatten` / `squeeze` / `contiguous` and the reduce-squeeze) copied a target
shape verbatim from the trace, pinning the batch to its concrete trace-time value
— which mismatched the symbolic-batch input and aborted MPSGraph's MLIR pass
(uncatchable). A shared `reshape_dynamic_aware` helper now marks the target's
leading dim `-1` when the input carries a symbolic batch, so MPSGraph infers it.
With this, the earlier "conv aborts" belief is corrected — **conv2d and SDPA ops
are themselves symbolic-batch-safe; the abort was always a surrounding view op**
— and real `TransformerEncoder`s (attention head-split + SDPA + merge) and CNNs
(conv + flatten) now share **one** symbolic-batch executable across batch sizes
(parity ≤ 7e-7 across BS {2,4,8}). The static-compile path is unchanged (the
helper is a no-op without a symbolic input). Remaining known limit: explicit
scalar broadcast (`x * 0.5`) still materialises a batch-shaped constant and
aborts under symbolic — fused-op models (BERT / GPT / ResNet / ViT) avoid it, so
the symbolic path stays an experimental opt-in.

### Added — Grouped-query / multi-query attention

`nn.MultiheadAttention` gained `num_kv_heads` (keyword, must divide `num_heads`;
`None` → standard MHA, fully backward-compatible). With fewer K/V heads the module
projects a smaller key/value space — `k_proj_weight` / `v_proj_weight` become
`(num_kv_heads * head_dim, …)`, shared across `num_heads // num_kv_heads` query
heads — and the **K/V cache stores the smaller set** (the real GQA win for
incremental decode). Each K/V head is repeated to match the queries just before
attention via the new `nn.functional.repeat_kv(hidden_states, n_rep)`. `1` = MQA.
The pattern used by Llama / Mistral / Qwen / Gemma. Parity-verified against the
reference SDPA's `enable_gqa=True` and a hand-rolled GQA (≤1e-5).  Two thin
convenience subclasses are also exported for discoverability:
`nn.GroupedQueryAttention(embed_dim, num_heads, num_kv_heads, …)` (with
`num_kv_heads` required) and `nn.MultiQueryAttention(embed_dim, num_heads, …)`
(fixes `num_kv_heads=1`) — both delegate to `MultiheadAttention`.

### Fixed — device/dtype preserved on empty-input gradient norm + NaN quantile

`clip_grad_norm_` / `get_total_norm` returned their zero norm via `zeros(1)`
(global-default device/dtype) when no parameter carried a gradient, and
`nanquantile`'s all-NaN early returns (both the `dim=None` and per-`dim`
paths) built the NaN result without `device=input.device`. Both silently
produced a CPU / float32 tensor for GPU or mixed-precision inputs, causing
downstream device-mismatch errors. Each path now preserves the input's
device and dtype (falling back to the global default only when there are no
parameters at all). Surfaced by a stability audit.

### Fixed — error handling no longer masks the real failure

`DataLoader` now distinguishes a queue timeout from a worker crash / closed
queue — the latter shuts down and re-raises the *real* error instead of a
bogus "timed out". `linalg` `*_ex` (cholesky / inv / solve) catch only the
engine's `LucidError`, so OOM / unrelated errors propagate rather than being
reported as a singular matrix. `Module.__call__` runs the always-forward
hooks under their own guard so a failing cleanup hook can't mask the original
forward exception. Sharded serialization validates that metadata is
JSON-serializable before attaching it to the index.

### Fixed — exception-safe MPSGraph compile

The five `MpsBuilder::compile_*` paths allocated `CompiledExecutable` with a
raw `new` before running fallible work (set insertion); a throw mid-build
leaked it. They now use `make_unique` + `release()` (ownership unchanged).

### Tooling

Dev-infra hardening, no runtime impact: `ci.yml` now gates main code-pushes
(+ ccache, `pybind11` pinned for reproducible stub generation); an api-data
drift gate (source-hash `--check` + post-processor diff) plus a
full-pipeline pre-commit hook; a reST→markdown converter regression suite,
ESLint, and a Playwright smoke for the docs site (contract audit now 30
rules); compile-db deploy target aligned to 26.0; and dedicated padding /
upsampling / transformer unit tests. The docs `SubsectionHeading` recipe is
now a single component.

### Added — Reference-style KV cache for incremental generation

Autoregressive generation gained a full key/value cache subsystem under
`lucid.utils.cache`, mirroring the established reference-framework layout.
`DynamicCache` grows its per-layer K/V by concatenation and ships the usual
maintenance helpers (`crop` / `reset` / `batch_repeat_interleave` /
`batch_select_indices` / `reorder_cache`); `StaticCache` pre-allocates a fixed
`(B, H, max_cache_len, D)` buffer and writes each step in place at the next
position; and `EncoderDecoderCache` pairs a growing self-attention cache with a
fill-once, read-only cross-attention cache (tracked by an `is_updated` flag).
`generate(cache_implementation="dynamic"|"static", max_cache_len=...)` selects
the cache; sampling was factored into a shared `lucid/models/_sampling.py` reused
across every causal-LM head.

`StaticCache.update` returns a **filled-prefix view** of its buffer (narrowed to
the written width), so the decoder-only attention does q·kᵀ over only the real
keys — O(filled), not O(max_cache_len). This makes `StaticCache` the *faster*
path on compute-bound batches (in-place write + filled-prefix attention beat
`DynamicCache`'s growing concat — ~1.4× at GPT-2-base / B=16), tied at `B=1`, and
makes an over-sized `max_cache_len` free. Both caches turn the prefix re-encode
from O(T²) into O(T).

### Added — `scatter_set` engine primitive

Added a set-mode member to the axis-scatter family (`scatter_add` / `amax` /
`amin` / `prod` / **`set`**) across the CPU (Accelerate) and GPU (MLX
`put_along_axis`) backends, the autograd VJP, and a `MPSGraphScatterModeSet`
compile emitter. `index_copy` now lowers to a **single** `scatter_set` instead of
a `scatter_add`-of-delta, so it is one op on every stream — including inside a
compiled graph.

### Changed — `GenerationMixin` renamed to `CausalLMMixin`; vectorized sampling

The generation mixin was renamed `GenerationMixin` → `CausalLMMixin` to avoid
implying diffusion / other generative families; it is causal-LM specific. The
sampling helpers (repetition penalty, top-k, top-p, multinomial) were rewritten
as fully vectorized on-device tensor ops, removing the per-row `.item()` CPU
round-trips that previously dominated decode.

### Fixed — `TransformerDecoder` forwards key-padding masks

`TransformerDecoder.forward` silently dropped `tgt_key_padding_mask` /
`memory_key_padding_mask` instead of threading them into each layer, so padded
cross-attention attended to pad positions. Both masks are now passed through.

### Performance — `StaticCache` attends over the filled prefix

`StaticCache.update` narrows its returned K/V view to the filled prefix (via
`lucid.narrow`) so attention costs O(filled) not O(max_cache_len); the write and
the stored buffer stay full, so it is bit-identical to the masked-full-buffer
result. Recovers the up-to-~12× wasted q·kᵀ an over-sized buffer used to spend,
making eager `StaticCache` faster than `DynamicCache` on compute-bound batches.

### Removed — `compile_decode` generation path

The opt-in compiled single-token decode (`generate(compile_decode=True)`, the
`StaticCache` MPSGraph decode drivers, `supports_compiled_static_decode`) was
removed: measurement showed it was dominated in every regime — the full-buffer
`copy_`-back and launch-bound dispatch are the ceiling, and the eager
`StaticCache` filled-prefix path above is faster (1.4× at batch, tied at `B=1`)
without compiling. `DynamicCache` (default) and eager `StaticCache` cover all
generation; no public cache class changed.

---

## [3.5.0] — 2026-06-05

### Fixed — Inference no longer leaks the autograd graph (saved-output self-cycle)

Eager forward-only / inference loops *without* `no_grad` grew unbounded in memory
and slowed per-call until OOM (115 → 265 → 1459 → 4699 ms → SIGKILL after a
handful of `m(ids)` calls). The bogus "BERT 4.25× reference" headline was this
blow-up contaminating the timing median. Root cause:
`AutogradNode::saved_impl_output_` held this node's *own* output `TensorImpl` with
a strong `shared_ptr`, and the output already owns the node via `grad_fn` — a
`node ↔ output` self-cycle, the only forward-pointing strong reference in an
otherwise backward-pointing autograd DAG. With no `backward()` to clear `grad_fn`
(inference), every per-call graph was retained forever. Made
`saved_impl_output_` a `weak_ptr`; the create_graph reader re-fetches the live
grad_fn-bearing output via `lock()` (or reconstructs a data-only leaf from the
saved Storage). First-order backward and inference are untouched; tanh/sigmoid/exp
double-backward parity ≤ 7e-9. BERT-base inference: a 40-call eager loop is now
flat at 6.4 GB (was OOM by call ~6); inference under `no_grad` was always fine.

### Performance — Element-wise activations fused via `mx.compile`

GPU activations were multi-op MLX composites (`gelu` ≈ 9 primitives), and MLX
eager does not fuse element-wise chains, so each primitive was a separate Metal
kernel launch + a full DRAM round-trip. A matched primitive bench showed GEMMs /
fused SDPA / LayerNorm already at parity-or-better vs the reference framework, but
GELU was 2.7× slower (1.71 vs 0.63 ms on `(32,128,3072)`) — about 70 % of BERT's
per-layer gap. Added `mlx_unary_fused` / `mlx_binary_fused` helpers that route a
capture-less composite through `mlx::core::compile(fn, shapeless=true)`, tracing
it once into a single fused kernel reused across all shapes and dtypes, and routed
the genuine composites (`silu`, `gelu`, `gelu_exact`, `softplus`, `selu`, `mish` —
forward and backward) through them. `gelu_exact` 1.71 → 0.55 ms (faster than the
reference's 0.63); **BERT-base inference forward 106 → 92 ms = 1.3× → ~1.02× the
reference**. Bit-exact (metal-vs-CPU maxdiff ≤ 6e-7; F16/BF16 exact). Single-op
activations (relu/sigmoid/exp) are left unfused (no gain). Helps every model with
composite activations (ViT / ConvNeXt / EfficientNet …).

### Performance — On-device RNG (dropout mask + general random tensors)

Random tensors were built by a per-element CPU Philox loop then uploaded to the
device. Because `m.train()` enables dropout, this made BERT's *training-mode*
forward 10× its inference forward (956 vs 92 ms) — a single dropout mask on
`(32,128,768)` cost ~19 ms. (Isolation proved the autograd graph adds only ~3 ms
and the backward is a healthy ~1.3× the forward — the cost was entirely the
dropout RNG.) Added `IBackend::bernoulli_mask` and
`random_{uniform,normal,bernoulli,randint}` with GPU overrides that fill in one
kernel via `mlx::core::random`, keyed from the framework `Generator` (one draw per
fill) so results stay reproducible from the global seed; the CPU path is
unchanged. Single dropout 18.9 → 1.57 ms (12×); **BERT-base training step
(fwd+bwd) 1067 → 230 ms = 4.6×, faster than the reference's 284 ms**;
`bert_base()` weight init on a metal device 853 → 5 ms (170×). Exact mask/sample
values differ from the old CPU stream by design (Generator advances one draw per
fill, not `numel`); same-seed reproducibility holds.

### Performance — BERT self-attention routed through fused scaled-dot-product attention

`_BERTSelfAttention` computed attention by hand (`q kᵀ / scale` → (+ additive
mask) → softmax → dropout → `@ v`), materializing the `(B, H, T, T)` scores tensor
across several kernels. It now calls `F.scaled_dot_product_attention` (one fused
kernel, no scores materialization). Q/K/V stay three separate `Linear`s, so
pretrained checkpoints load unchanged, and the result is bit-exact with the manual
path (metal parity maxdiff 0.0 masked, 2e-7 unmasked). `attention.self` 1.29×
unmasked / 1.19× masked; **BERT-base eager forward 92 → 84 ms = ~0.94× the
reference** (compiled forward 81 ms = ~0.90×).

### Performance — ConvNeXt compile: depthwise conv-grad off the MPSGraph slow path

MPSGraph's grouped (depthwise) conv weight-gradient hits a ~14× slower path when
its incoming gradient is a `transposeTensor:` output (ConvNeXt's channels-last
permute VJP), and the generic grouped kernel is itself ~9× slower than the
dedicated depthwise op at 7×7. The cost was re-localized to the channels-last
**permute**, not LayerNorm (an earlier guess). `Conv2dVjp` now (a) launders the
gradient through a non-foldable `× 2.0` / `× 0.5` pair to dodge the transpose slow
path (bit-exact, rel 2.6e-7) and (b) routes the depthwise weight-gradient through
the dedicated `depthwiseConvolution2DWeightsGradient` kernel. **ConvNeXt-tiny
compile 2258 → 658 ms (8.65× → 2.52× reference), then to ~0.85× (a win) once the
dedicated kernel lands**; ResNet / MobileNet show no regression; 131 compile
tests pass.

### Fixed — Numerically stable `F.log_softmax` (and `cross_entropy`)

`F.log_softmax` computed the naive `log(softmax(x))` — even though its own
docstring promised the max-subtracting `x - log(sum(exp(x)))` form and the C++
engine already has a stable `log_softmax` kernel. At large logits the non-max
softmax probabilities round to 0, so the subsequent `log(0) = -inf` produced
`-inf`/`nan` log-probs, loss, and gradients (broke past `|logit| ≈ 90`). The
Python wrapper now routes through the engine's `log_softmax_op`
(`x - m - log(sum(exp(x - m)))`); `cross_entropy` (= `log_softmax` + NLL)
inherits the fix. Forward output is identical to the naive form at normal logits
(matches the numpy reference) but stays finite to `|logit| = 1000+`; verified
finite loss + gradients where it previously NaN'd. `F.softmax` was already stable
(routed straight to the engine kernel). Surfaced while training a from-scratch
ResNet-50 on CIFAR-10 whose logits drifted into the unstable range. New
regression tests in `test_nn_functional.py`.

### Added — Pretrained weights: DDPM (CIFAR-10 + LSUN-Church)

The first **generative** pretrained weights — the official ``google/ddpm-*``
diffusers checkpoints (Apache-2.0), converted into Lucid's ``DDPMUNet``.
``pretrained=True`` is an *inference-ready generator* (the ``_gen`` wrapper
samples images via ancestral DDPM); denoising-step parity vs the reference
``UNet2DModel`` is ≤ 6.6e-4 (CIFAR-10 4.8e-6):

- **ddpm_cifar** / **ddpm_cifar_gen** ← ``google/ddpm-cifar10-32`` (32×32).
  `DDPMCifarWeights.CIFAR10`.
- **ddpm_lsun** / **ddpm_lsun_gen** ← ``google/ddpm-church-256`` (256×256).
  `DDPMChurchWeights.LSUN_CHURCH`.

New converter ``tools/convert_weights/ddpm.py`` maps the diffusers
``UNet2DModel`` to Lucid: stage-grouped ``down_blocks[i].resnets[j]`` →
flat ``down_res[k]``; split ``to_q``/``to_k``/``to_v``/``to_out.0`` (Linear) →
fused ``qkv``/``proj`` (Conv2d 1×1).  ``ddpm_imagenet64`` keeps no weights (its
config is Improved-DDPM, not the original; no matching checkpoint).  NCSN / VAE
are not shipped — no canonical permissively-licensed checkpoint exists.

### Changed — DDPM model: canonical Ho-2020 conventions (parity fixes)

Loading the official checkpoints exposed three deviations from the canonical
DDPM U-Net (all now fixed; random-init behaviour is unchanged in shape):

- **Time embedding** uses the ``[sin, cos]`` ordering (Ho 2020 / diffusers
  ``flip_sin_to_cos=False``); Lucid previously emitted ``[cos, sin]``.
- **Downsample** uses asymmetric ``(0,1,0,1)`` padding + a ``padding=0``
  stride-2 conv (TF ``SAME`` on even inputs), not a symmetric ``padding=1``.
- **GroupNorm** ``eps`` is ``1e-6`` (was ``1e-5``).

### Changed — `nn.TimestepEmbedding` gains `flip_sin_to_cos`

New keyword-only ``flip_sin_to_cos: bool = True`` selects the raw sinusoid
ordering: ``True`` (default, unchanged) → ``[cos, sin]``; ``False`` →
``[sin, cos]`` (original DDPM).  Backward-compatible — existing callers are
unaffected.

### Added — Pretrained weights: BERT fine-tuned task heads (SQuAD + CoNLL NER)

Three *full* fine-tuned BERT checkpoints on canonical NLP benchmarks ship via
:mod:`lucid.weights`, so the QA / NER factories are now inference-ready with
``pretrained=True`` (parity vs the reference framework ≤ 2.3e-5 on logits):

- **bert_base_qa** ← ``csarron/bert-base-uncased-squad-v1`` (MIT, SQuAD v1.1;
  EM ≈ 80.9 / F1 ≈ 88.1).  `BERTBaseQAWeights.SQUAD_V1`.
- **bert_large_qa** *(new factory)* ← the official Google
  ``bert-large-uncased-whole-word-masking-finetuned-squad`` (Apache-2.0;
  EM ≈ 86.9 / F1 ≈ 93.2 — the strongest BERT SQuAD result).
  `BERTLargeQAWeights.SQUAD_V1`.
- **bert_base_token_cls** ← ``dslim/bert-base-NER`` (MIT, CoNLL-2003; F1 ≈ 91.3).
  This is a **cased** BERT-Base (vocab 28 996, 9-way BIO head), so
  ``pretrained=True`` builds the matching cased config — tokenize with the
  cased :class:`BERTTokenizer`.  `BERTBaseNERWeights.CONLL2003`.

Converter (``tools/convert_weights/bert.py``) gains ``qa`` / ``token_cls``
kinds: the head + encoder come from the task model, and the pooler (dropped by
HF's ``add_pooling_layer=False`` but present in the checkpoint file) is
recovered via ``AutoModel`` so Lucid's ``BERTModel`` pooler slot fills with the
checkpoint's own weights.  GLUE/SST-2 is intentionally not shipped — no clean
canonical + permissively-licensed BERT checkpoint exists.

### Changed — Text task-head factories: best-available canonical weights

QA (``bert_base_qa`` / ``bert_large_qa``) and NER (``bert_base_token_cls``)
``pretrained=`` now loads the *full fine-tuned* task model above (was: encoder
+ random head).  Sequence-classification (``*_cls``) keeps the encoder-into-
``.bert`` behaviour below (no canonical GLUE checkpoint).

### Changed — Text task-head factories load the pretrained encoder (head random)

The eight downstream task-head factories now honour `pretrained=` / `weights=`
by loading the matching pretrained **encoder** trunk into their encoder
submodule and leaving the task head randomly initialised — the standard
fine-tuning starting point, mirroring the reference
`AutoModelForX.from_pretrained(<encoder>)` behaviour.  No new checkpoints are
uploaded: each head reuses its family's existing encoder checkpoint.

- **bert** — `bert_base_cls`, `bert_large_cls`, `bert_base_token_cls`,
  `bert_base_qa` load `bert_base` / `bert_large` encoder weights into
  `model.bert` (`strict=True`; classifier / `qa_outputs` head stays random).
- **gpt** / **gpt2** — `gpt_cls`, `gpt2_small_cls` load the `gpt` /
  `gpt2_small` decoder trunk into `model.transformer`.
- **roformer** — `roformer_cls`, `roformer_token_cls` load the `roformer`
  encoder into `model.roformer`.
- Each factory gains a keyword-only `weights=<EncoderWeightsEnum>` argument and
  `pretrained: bool | str`; `pretrained=False` is unchanged (fully random).
  The full task (GLUE / SQuAD / NER) checkpoints are intentionally **not**
  shipped — they are dataset-specific, not architecture-canonical.  The
  `transformer`-family heads keep random init (no pretrained encoder exists).

### Added — Pretrained weights: RoFormer (Chinese, CLUECorpusSmall)

- **roformer** (Su et al. 2021) — `roformer` + `roformer_mlm` ←
  `junnyu/roformer_chinese_base` (Chinese WordPiece, 50 000 vocab).
  Forward parity vs the reference framework ≤6.4e-6.

### Changed — RoFormer interleaved RoPE + opt-in `apply_rotary_emb(interleaved=)`

RoFormer is the *original* rotary-position-embedding paper and uses the
**interleaved** pairing `(x_{2i}, x_{2i+1})`, whereas Lucid's shared RoPE
uses the half-split LLaMA pairing `(x_i, x_{i+d/2})`.  Loading the upstream
checkpoint into the half-split path produced garbage (last_hidden_state
diverged by 1.62).  Fix:

- `nn.functional.apply_rotary_emb` gains an opt-in keyword-only
  `interleaved: bool = False`; the default path is byte-identical to the
  prior half-split behaviour (`_rotate_half`, `cat([freqs, freqs])`) — a
  regression guard confirms `apply_rotary_emb(...)` ≡ `_rotate_half` at
  0.0 diff, and the negative control (half-split on RoFormer weights) gives
  1.82.  RoFormer uses a family-local interleaved cos/sin table
  (each frequency repeated twice), byte-identical to the upstream table.
- The converter drops HF's fixed sinusoidal RoPE buffer
  (`*embed_positions.weight`) + the tied duplicate `decoder.bias`, and
  injects the untrained pooler from init (it is absent upstream and affects
  only `pooler_output`).

### Added — Pretrained weights: GPT-1 + GPT-2 text families

Decoder-only pretrained weights, all loadable + runnable out of the box.
Conversion is an identity key map plus the **Conv1D→Linear weight
transpose** (HF stores the attention/MLP projection weights as `(in, out)`;
Lucid `nn.Linear` wants `(out, in)` — applied to every `c_attn` / `c_proj`
/ `c_fc` weight; `c_proj` is square so only forward parity catches a missing
transpose).  Forward parity vs the reference framework: GPT-1 1.3e-5,
GPT-2 1.4e-4.

- **gpt** (GPT-1, Radford et al. 2018) — `gpt` + `gpt_lm` ←
  `openai-community/openai-gpt` (BookCorpus, 40 478 vocab).
  - **Fix:** `GPTConfig.layer_norm_eps` corrected 1e-12 → **1e-5** (the
    reference GPT-1 / GPT-2 value); the inherited 1e-12 broke parity at
    5.3e-2 over the 12 post-LN blocks.
- **gpt2** (Radford et al. 2019) — `gpt2_{small,medium,large,xlarge}` +
  their `_lm` heads (8 factories) ← `gpt2` / `gpt2-medium` / `gpt2-large` /
  `gpt2-xl` (WebText, byte-level BPE 50 257 vocab; `lm_head` tied to `wte`).

### Changed — Acronym capitalization in the BERT family

Renamed every `Bert*` identifier to `BERT*` (class names, config, tokenizer,
weights enums, internal `_BERT*` helpers) to match the codebase's
acronym-caps convention (`GPT2Model`, `ViTBase16Weights`, `CvT13Weights`).
Lowercase forms are unchanged: factory names (`bert_base`), module paths,
`model_type="bert"`, and Hub slugs (`lucid-dl/bert-base`).

### Added — Pretrained weights: BERT text family (Wikipedia + BookCorpus)

First text-domain pretrained weights.  `pretrained=True` downloads the
upstream checkpoint from the Hub, verifies its SHA-256, and strict-loads
it — `bert_base(pretrained=True)` runs an encoder forward pass out of the
box.  Conversion is a pure identity parameter map (Lucid mirrors the HF
`BertModel` naming one-for-one), validated by forward parity vs the
reference framework (`last_hidden_state` 8.0e-6 base; masked-LM logits
4.1e-5 base, top-prediction exact).

- **bert** — eight checkpoints on the Hub under `lucid-dl/bert-*`:
  - Base encoders `bert_{tiny,mini,small,medium}` ← Turc et al. 2019
    "Well-Read Students" pre-distilled sizes
    (`google/bert_uncased_L-*_H-*_A-*`); `bert_base` / `bert_large` ←
    Devlin et al. 2018 `google-bert/bert-{base,large}-uncased`.
  - Masked-LM heads `bert_base_mlm` / `bert_large_mlm` ← the same
    checkpoints' `cls.predictions` head (sourced from
    `BertForPreTraining` so the pooler weights are real; the NSP head and
    HF's duplicate tied `decoder.bias` are dropped).
  - All `WIKIPEDIA_BOOKSCORPUS` tag, uncased, 30 522-token vocab; tokenize
    with `lucid.models.text.bert.BertTokenizer`.
- **Infrastructure** — text models consume token ids, so the conversion
  card renderer (`tools/convert_weights/_templates.py`) gained text task
  → HF `pipeline_tag` mappings (`base`→feature-extraction,
  `masked-lm`→fill-mask, `causal-lm`→text-generation, …) and a token-id
  usage snippet.  Weight entries carry a no-op preprocessing transform
  (tokenization is a `lucid.utils.tokenizer` concern, not a tensor op).

### Added — Pretrained weights: Mask2Former Swin (ADE20k semantic segmentation)

The most complex segmenter — deformable pixel decoder + masked-attention
transformer decoder. `pretrained=True` loads the official ADE20k
checkpoint and infers out of the box.

- **mask2former** — `mask2former_swin_{tiny,small,base,large}` ← HF
  `facebook/mask2former-swin-{tiny,small,base,large}-ade-semantic`
  (Cheng et al., 2022; ADE20k, 150 classes; 47.7 / 51.3 / 53.9 / 56.1
  mIoU; 47.4–216M params).  Full rebuild to HF's tree (semantic parity
  ≤8.4e-6): HF-style **Swin** backbone, **MSDeformAttn pixel decoder**
  (6-layer deformable encoder on the new
  `multi_scale_deformable_attention` op), **9-layer masked-attention
  transformer decoder** (cross-attn over 3 cycling feature levels,
  attn-mask from the previous layer's `sigmoid(mask) < 0.5`) + learnable
  queries/level embeddings, class + mask MLP heads.  base/large use the
  384-pretrained Swin (window 12; tiny/small window 7) — and the
  Mask2Former `SwinBackbone` runs with `always_partition=True`, so
  shifted-window attention is **kept** even when the feature map equals
  the window (the opposite of the classification Swin).  Enums on
  `lucid.models.weights` (tag `ADE20K`, `Segmentation` transforms).
  (The simplified ResNet/FPN Mask2Former stub was replaced; HF ships
  only Swin ADE-semantic checkpoints.)

- **detection ops** — `multi_scale_deformable_attention` added to
  `_detection` (a `grid_sample` composite; reference parity 9.5e-7),
  reusable for any deformable-attention model.

### Added — Pretrained weights: MaskFormer (ADE20k semantic segmentation)

Mask-classification transformer segmenter — extends the segmentation
sweep beyond per-pixel FCN.

- **maskformer** — `maskformer_resnet50` / `maskformer_resnet101` ← HF
  `facebook/maskformer-resnet{50,101}-ade` (Cheng et al., 2021; ADE20k,
  150 classes; 44.5 / 45.5 mIoU).  Full `_model.py` rebuild to HF's
  module tree (parity 1.7e-5 on the semantic logits): HF-style ResNet
  encoder + FPN pixel decoder (conv+GroupNorm, `mask_projection`),
  DETR-style 6-layer transformer decoder with per-layer query/spatial
  positional injection (cross-attention over the projected C5 feature),
  a 3-layer mask MLP (`mask_embedder`), and reference-exact sine
  position embedding.  Semantic output drops the no-object slot
  (`softmax(class)[…,:-1] ⊗ sigmoid(mask)`, einsum at FPN resolution
  then bilinear upsample) → `(B, 150, H, W)`.  Enums
  `MaskFormerResNet50Weights` / `MaskFormerResNet101Weights` on
  `lucid.models.weights` (tag `ADE20K`, `Segmentation` transforms).

### Added — Pretrained weights: FCN (semantic-segmentation pattern)

First semantic-segmentation model with pretrained weights — extends the
detection sweep to dense prediction.

- **fcn** — `fcn_resnet50` / `fcn_resnet101` ← torchvision
  `FCN_ResNet{50,101}_Weights.COCO_WITH_VOC_LABELS_V1` (Long et al.,
  2015; 21 classes = 20 Pascal-VOC + background; 60.5 / 63.7 mIoU).
  Near-identity converter (the 334-key state dict matches torchvision
  exactly bar the stem naming — `backbone.conv1`/`bn1` →
  `backbone.stem.0`/`stem.1`).  One reference-faithfulness fix to
  `_make_layer`: a dilated stage's **first block keeps the previous
  stage's dilation** (layer3 → 1 then 2, layer4 → 2 then 4) instead of
  applying the new dilation uniformly — this closed a 2.1 → 1.0e-5
  per-pixel logit gap.  Enums `FCNResNet50Weights` / `FCNResNet101Weights`
  on `lucid.models.weights` (tag `COCO_WITH_VOC_LABELS_V1`, `Segmentation`
  transforms preset).

### Added — Pretrained weights: Mask R-CNN ResNet-50-FPN (COCO instance segmentation)

Instance segmentation — `pretrained=True` loads the official COCO
checkpoint and returns detections + per-instance masks out of the box.

- **mask_rcnn** — `mask_rcnn_resnet50_fpn` ← torchvision
  `MaskRCNN_ResNet50_FPN_Weights.COCO_V1` (He et al.; 91 classes, box AP
  37.9 / mask AP 34.6, 44.4M params).  Built on the shared Faster R-CNN
  ResNet-50-FPN infra (backbone / FPN / RPN / box head byte-identical →
  295 shared keys) plus the mask branch (`roi_heads.mask_head` 4×Conv3×3
  + `roi_heads.mask_predictor` ConvTranspose→Conv1×1, 12 keys, 307 total,
  strict-load).  Mask RoI-align at 14×14 → 28×28 per-instance class
  masks.  Mask-branch parity 1.4e-6.  Enum `MaskRCNNResNet50FPNWeights`
  on `lucid.models.weights` (tag `COCO_V1`, `Detection` transforms).

### Added — Pretrained weights: Faster R-CNN ResNet-50-FPN (COCO, two-stage)

First two-stage detector with pretrained weights — `pretrained=True`
loads the official COCO checkpoint and runs inference out of the box.

- **faster_rcnn** — `faster_rcnn_resnet50_fpn` ← torchvision
  `FasterRCNN_ResNet50_FPN_Weights.COCO_V1` (Ren et al.; 91 classes, box
  AP 37.0, 41.8M params).  Full architecture rebuild from the legacy
  VGG16 single-scale design to the reference ResNet-50-FPN two-stage
  pipeline: `_FrozenBatchNorm2d` (eps 0) ResNet backbone +
  `_FeaturePyramidNetwork` (inner/layer blocks + LastLevelMaxPool) + RPN
  (3×3 conv + cls/bbox heads over 5-level anchors) + RoIHeads
  (`multiscale_roi_align` with the canonical FPN level assignment →
  TwoMLPHead → FastRCNNPredictor) + per-class decode / NMS post-process.
  Verified by a staged parity gate (backbone+FPN 5.7e-6, RPN 1.6e-5, RoI
  head 2.3e-5, final detections 1.8e-4).  Enum
  `FasterRCNNResNet50FPNWeights` on `lucid.models.weights` (tag `COCO_V1`,
  `Detection` transforms).

- **detection ops** — `roi_align` rewritten with a vectorized 4-corner
  bilinear gather reproducing the reference RoIAlign exactly across all
  `sampling_ratio` / `aligned` settings (the reference's
  `MultiScaleRoIAlign` uses `aligned=False`); new shared `_detection`
  modules (`_FrozenBatchNorm2d`, `_ResNetBody`, `_FeaturePyramidNetwork`,
  `_ReferenceAnchorGenerator`, `multiscale_roi_align`) reused across the
  R-CNN family.

### Added — Pretrained weights: DETR (COCO detection sweep — pilot)

First object-detection model with full COCO-pretrained weights, opening
the detection/segmentation weight sweep (classification sweep complete).
`pretrained=True` now yields an inference-ready detector reproducing the
paper's box AP, not just an ImageNet backbone.

- **detr** — `detr_resnet50` / `detr_resnet101` ← Facebook DETR
  (`facebookresearch/detr`, torch hub; Apache-2.0; COCO 2017, 91 classes,
  box AP 42.0 / 43.5).  Reference-faithful rebuild of `_model.py` so the
  official checkpoint loads strict + reproduces inference (parity:
  logits 2.1e-5, boxes 8.3e-6):
  - custom DETR transformer replacing `nn.Transformer` — reference-exact
    submodule names, **no** final encoder norm, a final decoder norm, and
    per-layer positional re-injection (encoder Q/K; decoder self Q/K =
    `tgt + query_pos`, cross Q = `tgt + query_pos` / K = `memory + pos`);
  - `_PositionEmbeddingSine` (normalize, scale 2π, temperature 1e4)
    matching the reference to 8e-7;
  - `_FrozenBatchNorm2d` backbone (eval-only, no `num_batches_tracked`);
  - COCO config `num_classes=91`.
  - Enums `DETRResNet50Weights` / `DETRResNet101Weights` on
    `lucid.models.weights` (tag `COCO_2017`, `Detection` transforms preset).

The detection conversion infrastructure (task-aware model cards, the
`Detection` preset wiring, `ObjectDetectionOutput`) is reused unchanged.


### Added — Pretrained weights: GoogLeNet + EfficientFormer (reference-faithful rebuilds)

Two families needed a topology rebuild to match their upstream
checkpoints; both now ship pretrained weights (enums on
`lucid.models.weights`, parity ~6e-6):

- **googlenet** — `googlenet_cls` ← torchvision
  `GoogLeNet_Weights.IMAGENET1K_V1` (Szegedy et al., 2014).  Rebuilt to
  the batch-normalised reference: every conv is now a `Conv→BN(eps
  1e-3)→ReLU` block, the "5×5" branch uses the reference's 3×3 conv,
  the stem/inter-stage pools use ceil-mode sizing (a stateless
  `_CeilMaxPool2d` shim emulates `ceil_mode`, which the engine pool
  ignores), `maxpool4` is kernel-2, and the classifier owns the two
  auxiliary heads so the checkpoint key-set matches.
- **efficientformer** — `efficientformer_l{1,3,7}_cls` ← timm
  `efficientformer_l*.snap_dist_in1k` (Li et al., 2022; SNAP_DIST_IN1K).
  Full rebuild to timm's module tree: `_Stem`, per-stage
  `downsample`+`blocks`, 4D `_MetaBlock2d` (pooling token-mixer +
  conv-MLP) with a parameter-free `_Flat` marker at the 4D→3D
  transition, 3D `_MetaBlock1d` (LeViT-style attention with a learned
  `attention_biases` table), and a distilled dual head averaged at
  inference.

### Fixed — Reference-parity model corrections (ViT / MaxViT / MobileNetV1 / ResNeSt / Swin)

Five families carried subtle forward-path divergences from their
reference implementations that blocked pretrained-weight parity.  Each
fix is a faithfulness correction (verified to bring the smallest variant
to ~1e-5 logit parity), not a weight-fitting hack:

- **vit** — `ViTConfig.layer_norm_eps` added (default `1e-6`, the
  original ViT value) and threaded through both per-block norms and the
  final pre-head norm; Lucid previously used the generic `1e-5`.
  (`vit_base_32` parity 0.017 → 1.9e-5.)
- **maxvit** — three corrections in `_model.py`: BatchNorm `eps=1e-3`
  (was `1e-5`), GELU `approximate="tanh"`, and the relative-position
  bias offset sign (`cj - ci`, key-minus-query).  (`maxvit_tiny` 5.43 →
  3.8e-6.)
- **mobilenet** (v1) — stem + depthwise/pointwise activations switched
  from `ReLU` to `ReLU6` (all public checkpoints train with ReLU6).
  (`mobilenet_v1` 28.0 → 1.0e-5.)
- **resnest** — stage 1 no longer force-enables AVD pooling; AVD now
  fires only on downsampling blocks (`stride > 1`), matching the
  reference.  (`resnest_50` 4.39 → 1.8e-6.)
- **swin** — `_SwinBlock` now disables the cyclic shift and its
  attention mask when the window covers the whole feature map
  (`window_size >= min(H, W)`, e.g. the 7×7 stage 3), matching the
  reference.  (`swin_tiny` 0.53 → 3.3e-6.)

### Added — Pretrained weights: ViT / MaxViT / MobileNetV1 / ResNeSt / Swin

Enabled by the corrections above; all enums on `lucid.models.weights`:

- **vit** — `vit_{base_16,base_32,large_16,large_32}_cls` ← torchvision
  `ViT_*_Weights.IMAGENET1K_V1` (Dosovitskiy et al., 2020).
- **maxvit** — `maxvit_{tiny,small,base,large}_cls` ← timm
  `maxvit_*_tf_224.in1k` (Tu et al., 2022; IN1K).
- **mobilenet** — `mobilenet_v1_cls` ← timm
  `mobilenetv1_100.ra4_e3600_r224_in1k` (Howard et al., 2017).
- **resnest** — `resnest_{50,101,200,269}_cls` ← timm
  `resnest{50d,101e,200e,269e}.in1k` (Zhang et al., 2020; per-variant
  eval resolution 224/256/320/416).
- **swin** — `swin_{tiny,small,base}_cls` ← torchvision
  `Swin_*_Weights.IMAGENET1K_V1`; `swin_large_cls` ← timm
  `swin_large_patch4_window7_224.ms_in22k_ft_in1k` (Liu et al., 2021).

### Added — Pretrained weights: PVTv2 (all 6 variants)

- **pvt** — `pvt_v2_b{0,1,2,3,4,5}_cls` ← timm `pvt_v2_b*.in1k`
  (Wang et al., 2022; IN1K).  Clean identity-rename map; b0/b1 parity
  ~7e-4; E2E verified b0/b1/b5.  Presets 224 crop / 249 resize /
  bicubic.  Enums on `lucid.models.weights`.  `pvt_v2_b1` required a
  config correction (`_CFG_B1` depths `(2,2,4,2)` → `(2,2,2,2)`,
  17.3M → 14.0M params) to match the paper / timm before its
  checkpoint could load.

### Added — Pretrained weights: InceptionNeXt

- **inception_next** — `inception_next_{tiny,small,base}_cls` ← timm
  `inception_next_*.sail_in1k` (Yu et al., 2023; SAIL_IN1K).  Parity
  1.2e-5 (tiny).  Enums on `lucid.models.weights`.

### Added — Pretrained weights: EfficientNet (B0–B7)

- **efficientnet** — `efficientnet_b{0..7}_cls` ← torchvision
  `EfficientNet_B{0..7}_Weights.IMAGENET1K_V1` (Tan & Le, 2019).  Pure
  key-rename (torchvision's nested `features[1..7]` MBConv stages
  flattened onto Lucid's `features[3..N]`; the head's flat index is
  derived from the per-variant block count).  Per-variant presets
  (B0 224/256 … B7 600/600, all bicubic).  b0 parity 2.6e-6; E2E
  verified b0 + b4.  Enums on `lucid.models.weights`.

### Added — Pretrained weights: VGG (full set, 8 variants)

- **vgg** — `vgg_{11,13,16,19}_cls` + `vgg_{11,13,16,19}_bn_cls` ←
  torchvision `VGG*_Weights.IMAGENET1K_V1` (Simonyan & Zisserman, 2014).
  Rename key map; E2E verified (incl. 528 MB vgg_16_bn).  acc@1 from
  torchvision meta (69.0–74.2).  Enums on `lucid.models.weights`.

### Added — Pretrained weights: SE-ResNet

- **senet** — `se_resnet_{18,34,101,152}_cls` ← timm `legacy_seresnet*.in1k`
  (IN1K); `se_resnet_50_cls` ← timm `seresnet50.ra2_in1k` (RA2_IN1K).
  Clean topology match; enums on `lucid.models.weights`.

### Added — Pretrained weights: ResNet (full set) + ResNeXt

- **resnet** — ImageNet-1k weights for the 4 remaining canonical ResNets
  + both Wide ResNets (resnet_18 already shipped): `resnet_34_cls`,
  `resnet_50_cls`, `resnet_101_cls`, `resnet_152_cls`,
  `wide_resnet_50_cls`, `wide_resnet_101_cls` ← torchvision
  `*_Weights.IMAGENET1K_V1`.  Identity-ish key map (stem/head rename);
  E2E verified incl. wide_resnet_101 (127M).
- **resnext** — `resnext_50_32x4d_cls`, `resnext_101_32x8d_cls` ←
  torchvision `*_Weights.IMAGENET1K_V2`; `resnext_101_32x4d_cls` ← timm
  `resnext101_32x4d.gluon_in1k` (GLUON_IN1K).  Enums on
  `lucid.models.weights`.

### Added — Pretrained weights (multi-agent batch: 6 families)

- Pretrained ImageNet-1k weights for 8 variants across 6 vision families,
  recipe-authored + parity-verified by a multi-agent workflow and uploaded
  to the `lucid-dl` HF org.  Each loads via `<factory>(pretrained=True)` /
  `weights=<Enum>` (enums re-exported from `lucid.models.weights`):
  - **inception** `inception_v3_cls` ← torchvision `Inception_V3_Weights.IMAGENET1K_V1`
  - **inception_resnet** `inception_resnet_v2_cls` ← timm `inception_resnet_v2.tf_in1k` (TF_IN1K)
  - **xception** `xception_cls` ← timm `legacy_xception.tf_in1k` (TF_IN1K; 299 crop / bicubic / 0.5 mean-std)
  - **mobilenet_v2** `mobilenet_v2_cls` ← torchvision `MobileNet_V2_Weights.IMAGENET1K_V1`
  - **mobilenet_v3** `mobilenet_v3_large_cls` / `mobilenet_v3_small_cls` ← torchvision `MobileNet_V3_*_Weights.IMAGENET1K_V1`
  - **sknet** `sk_resnet_18_cls` / `sk_resnet_34_cls` ← timm `skresnet{18,34}.ra_in1k` (RA_IN1K)
  
  All verified end-to-end (download → SHA → load → forward); the workflow's
  parity checks landed in the 1e-6 range vs the source models.  Minor
  per-family model fixes were applied to reach exact parity (eps/bias/head
  details).

**Strong-augment suite — RandomErasing + AutoAugment family + Mixup/CutMix + RA-Sampler.**
Closes the torchvision `ClassificationPresetTrain` parity gap in one phased PR:
8 new public classes, 5 new functional ops, integrated into the G0
`TransformsPreset` framework, with reference-framework numerical parity
verified across 180 parity tests.

### Added — DenseNet pretrained weights + DenseNet-161

- **`lucid.models.vision.densenet`** — pretrained ImageNet-1k weights for
  all four canonical DenseNet variants (Huang et al., CVPR 2017),
  converted from torchvision's ``DenseNet*_Weights.IMAGENET1K_V1`` and
  hosted on ``lucid-dl/densenet-{121,161,169,201}``:
  - `densenet_121_cls`  8.0M   74.43% top-1
  - `densenet_161_cls`  28.7M  77.14%  ← **new variant** (k=48, 96-ch stem)
  - `densenet_169_cls`  14.1M  75.60%
  - `densenet_201_cls`  20.0M  76.90%
  
  ``densenet_161`` / ``densenet_161_cls`` are newly added — the wide
  k=48 / 96-channel-stem variant from paper Table 1 that Lucid did not
  previously register (the existing line was 121/169/201/264).
  ``densenet_264`` keeps random-init only (no public checkpoint).
  
  Lucid's DenseNet mirrors torchvision's module layout exactly, so the
  converter is a pure **identity key map** — no rewrites.  Numerical
  parity vs torchvision: max abs logit diff ``3-7e-6``.  Load via:
  ```python
  from lucid.models import densenet_161_cls
  from lucid.models.weights import DenseNet161Weights
  m = densenet_161_cls(pretrained=True)
  m = densenet_161_cls(weights=DenseNet161Weights.IMAGENET1K_V1)
  ```

### Changed — AlexNet single-stream re-derivation

- **`lucid.models.vision.alexnet`** — backbone re-implemented as the
  Krizhevsky 2014 single-stream "One Weird Trick" variant
  (arXiv:1404.5997) with channel widths `(64, 192, 384, 256, 256)` and
  no `LocalResponseNorm`, replacing the previous NIPS 2012 paper-faithful
  channel widths `(96, 256, 384, 384, 256)` with LRN.  This is the
  topology every published reference ImageNet checkpoint targets, so
  pretrained weights now load directly.  R-CNN's internal AlexNet-style
  backbone (`lucid.models.vision.rcnn._AlexNetBackbone`) is kept on the
  original 96-channel topology — R-CNN is faithful to Girshick CVPR 2014
  and is unaffected by this change.
  - `alexnet()` param count: 3.7M → 2.5M (conv trunk only)
  - `alexnet_cls()` param count: 62.4M → 61.1M
  - `feature_info` channels: `[96, 256, 384, 384, 256]` →
    `[64, 192, 384, 256, 256]`

### Added — Pretrained weights

- **`lucid.models.vision.alexnet`** — pretrained ImageNet-1k weights for
  `alexnet_cls`.  Hosted on
  [`lucid-dl/alexnet`](https://huggingface.co/lucid-dl/alexnet).
  Converted from `torchvision.AlexNet_Weights.IMAGENET1K_V1`
  (acc@1 = 56.522 / acc@5 = 79.066).  Numerical parity vs reference:
  max abs logit diff `9.5e-7` on a random 224×224 input.  Load via:
  ```python
  from lucid.models.vision.alexnet import alexnet_cls, AlexNetWeights
  m = alexnet_cls(pretrained=True)                       # DEFAULT tag
  m = alexnet_cls(pretrained="IMAGENET1K_V1")            # by tag name
  m = alexnet_cls(weights=AlexNetWeights.IMAGENET1K_V1)  # by enum
  ```

### Added — CoAtNet paper-faithful variants (no pretrained weights yet)

- **`lucid.models.vision.coatnet`** — full Table 5 lineup from Dai et al.,
  NeurIPS 2021 (arXiv:2106.04803).  Previously only `coatnet_0` was
  registered; this PR fills in the 5 remaining paper-cited variants
  (CoAtNet-1 through CoAtNet-5).  Existing 4-stage builder accepts the
  new `(stem_width, dims, blocks_per_stage, attn_heads)` tuples
  unchanged — no architectural surgery required.  No pretrained
  weights ship: the only public CoAtNet checkpoints (timm's `_rw_*`
  series) are a Ross Wightman re-implementation with a different
  topology (different MBConv expand ratio + `se_early` block + head),
  so they are not paper-cited and therefore skipped per H11.  New
  factories:
  - `coatnet_1` / `coatnet_1_cls` — 42M params, 83.3% top-1
  - `coatnet_2` / `coatnet_2_cls` — 75M params, 84.1% top-1
  - `coatnet_3` / `coatnet_3_cls` — 168M params, 84.5% top-1
  - `coatnet_4` / `coatnet_4_cls` — 275M params, 85.0% top-1
  - `coatnet_5` / `coatnet_5_cls` — 688M params, 85.8% top-1
  
  CoAtNet-6 and CoAtNet-7 land in the immediately-following commit
  (mixed-S3 stage support via a new `mixed_s3` config field).

- **`lucid.models.vision.coatnet`** — CoAtNet-6 and CoAtNet-7 from
  paper §A.2 / Table 12.  Adds a new `mixed_s3: tuple[int, int, int] | None`
  field to `CoAtNetConfig` and a corresponding branch in `_build_body`
  so stage 3 can host an MBConv sub-stage followed by a 1×1 channel
  expansion and a transformer sub-stage at the wider width (paper:
  *"we move 2/3 of the MBConv blocks of S2 into S3 and double its
  hidden dimension"*).  ~1.5B / ~2.4B params respectively — only
  meaningful with very-large-scale pretraining; the paper's headline
  88.4-89.0% ImageNet numbers come from JFT-3B + 512×512 finetune.
  Not buildable on a 16 GB Mac host; unit tests therefore exercise
  the mixed-S3 builder via a tiny proportional config that fits in
  test memory.

- **`lucid.models.vision.convnext`** — pretrained ImageNet-1k weights
  for `convnext_{tiny,small,base,large}_cls` (Liu et al., 2022, Table 9).
  Hosted on
  [`lucid-dl/convnext-{tiny,small,base,large}`](https://huggingface.co/lucid-dl).
  Converted from torchvision's `ConvNeXt_*_Weights.IMAGENET1K_V1` tag
  (which redistributes Facebook AI Research's official checkpoints).
  Numerical parity vs torchvision: max abs logit diff `4-5e-6` across
  all three sizes verified (large skipped on 16 GB host).  Acc@1:
  82.520 / 83.616 / 84.062 / 84.414.
  - `ConvNeXtConfig` gains a `layer_norm_eps: float = 1e-6` field; every
    LayerNorm in the trunk (stem / block / downsample / head) now uses
    this eps.  Was the root cause of a `5.6e-2` initial parity gap —
    Lucid's default LayerNorm eps `1e-5` diverges numerically from the
    reference ConvNeXt recipe (paper / FAIR official / torchvision all
    use `1e-6`).
  - New `Architecture.transform_value` optional hook in
    `tools/convert_weights/_base.py` to massage individual tensors
    before they land in Lucid; ConvNeXt's `layer_scale` ships as
    `(C, 1, 1)` for NCHW broadcasting and the converter squeezes it
    down to `(C,)` for Lucid's explicit elementwise multiply.
  - Load via:
    ```python
    from lucid.models import convnext_tiny_cls
    from lucid.models.weights import ConvNeXtTinyWeights
    m = convnext_tiny_cls(pretrained=True)
    m = convnext_tiny_cls(weights=ConvNeXtTinyWeights.IMAGENET1K_V1)
    ```
  - `convnext_xlarge_cls` weights (350M params, ImageNet-22k → 1k) land
    in a follow-up commit sourced from timm — torchvision does not
    publish a 1k-class xlarge head.

- **`lucid.models.vision.cvt`** — pretrained weights for all three
  paper-cited variants (Wu et al., ICCV 2021), sourced from Microsoft's
  HuggingFace ``transformers`` CvT checkpoints.  Required three model
  fixes to reach exact parity with the reference:
  - **Stem padding** — the 7×7 stride-4 stem uses ``padding=2`` (not
    ``kernel//2 = 3``); the wrong padding shifted the entire stage-0
    feature map.
  - **Attention scale** — CvT scales attention logits by the *full*
    embedding dim (``dim ** -0.5``), not the per-head dim.  Invisible
    on stage 0 (single head) but a large divergence on stages 1-2.
  - **CLS token** — the last stage carries a learnable CLS token that
    participates in attention (split off before the conv projection,
    re-attached before the linear projection) and is what the
    classifier reads (``layernorm(cls).mean(1)``).  Added a
    ``cls_token`` per-stage flag to ``CvTConfig`` + the full split /
    re-attach path through ``_ConvProj`` / ``_CvTAttention`` /
    ``_CvTStage``.  Also dropped the spurious per-stage LayerNorm and
    biased the conv-projection's linear layer to match the reference.
  
  Hosted on [`lucid-dl/cvt-{13,21,w24}`](https://huggingface.co/lucid-dl).
  Verified parity vs ``transformers``: cvt_13 backbone CLS-token max abs
  diff ``9.2e-5``, full-logit head max abs diff ``4.5e-6`` with top-5
  predictions matching exactly.  (The reference torch CvT forward
  SIGBUS-crashes in this M1 / py3.14 env — a torch CPU-BLAS GEMM bug
  unrelated to Lucid — so parity was measured on the backbone CLS token
  at a reduced 64×64 input plus a numpy-computed head reference.)
  cvt_13/cvt_21 are ImageNet-1k @ 224; cvt_w24 is ImageNet-22k →
  ImageNet-1k @ 384 (277M params).  Load via:
  ```python
  from lucid.models import cvt_13_cls
  from lucid.models.weights import CvT13Weights
  m = cvt_13_cls(pretrained=True)
  m = cvt_13_cls(weights=CvT13Weights.IN1K)
  ```

- **`lucid.models.vision.cspnet`** — paper-faithful rebuild + pretrained
  ImageNet-1k weights for the three paper-cited variants (Wang et al.,
  CVPRW 2020).  Pre-3.5 CSPNet shipped only ``cspresnet_50`` and at
  the wrong channel widths (7.5M vs paper 21.6M).  Replaced with a
  generic ``CSPNet`` trunk parameterised by ``CSPNetConfig`` (per-stage
  ``depths`` / ``out_chs`` / ``strides`` / ``groups`` / ``expand_ratio`` /
  ``block_ratio`` / ``bottle_ratio`` / ``cross_linear`` / ``down_growth``
  / ``block_type`` tuples) covering all three paper architectures.
  All three variants match the timm-reported param count to 0.00%:
  ``cspresnet_50`` 21.62M, ``cspresnext_50`` 20.57M, ``cspdarknet_53``
  27.64M.
  
  Weights sourced from ``timm/csp{resnet50,resnext50,darknet53}.ra_in1k``,
  hosted on ``lucid-dl/csp{resnet-50,resnext-50,darknet-53}``.
  Numerical parity vs timm: max abs logit diff ``3-4e-6`` across all
  three variants.
  
  Module + state-dict naming mirrors ``timm.models.cspnet`` so the
  converter is a *single* trivial rename (``head.fc → classifier``).
  ``_ConvBnAct`` uses ``LeakyReLU(0.01)`` everywhere (paper / timm
  recipe) and the stem is 7×7 stride-2 + 3×3 max-pool stride-2 — total
  stem stride 4, matching ResNet.
  
  Load via:
  ```python
  from lucid.models import cspresnet_50_cls
  from lucid.models.weights import CSPResNet50Weights
  m = cspresnet_50_cls(pretrained=True)
  m = cspresnet_50_cls(weights=CSPResNet50Weights.RA_IN1K)
  ```

- **`lucid.models.vision.crossvit`** — paper-faithful rebuild + pretrained
  ImageNet-1k weights for all six paper-cited variants (Chen et al.,
  ICCV 2021, Table 2).  Pre-3.5 CrossViT was a single-stage toy at
  20-50% of paper-cited params; replaced with the full paper
  architecture (dual-input 240/224, K=3 ``MultiScaleBlock``s, CLS-token
  cross-attention per stage).  All six variants land within 1% of the
  paper-published param count (7.0 / 8.6 / 26.7 / 27.4 / 43.3 /
  105.0 M).  Sourced from ``timm/crossvit_<variant>_240.in1k``, hosted
  on [`lucid-dl/crossvit-<variant>`](https://huggingface.co/lucid-dl).
  Numerical parity vs timm: max abs logit diff ``7.7e-6`` on crossvit_tiny.
  
  Side-effect: added a Python-level **bicubic 2D resampler** to the
  CrossViT model (the large-branch input is bicubic-rescaled, and
  Lucid's engine-level ``F.interpolate`` does not yet ship a bicubic
  kernel).  Implemented as a separable row+col pass with the
  Mitchell-Netravali ``a=-0.75`` weights on top of Lucid native ops
  (``arange`` + ``clamp`` + advanced indexing); matches PyTorch
  ``F.interpolate(mode='bicubic', align_corners=False)`` bit-for-bit
  on the CrossViT input distribution.  Promotion to a proper engine
  kernel is filed for a separate PR.
  
  Load via:
  ```python
  from lucid.models import crossvit_tiny_cls
  from lucid.models.weights import CrossViTTinyWeights
  m = crossvit_tiny_cls(pretrained=True)
  m = crossvit_tiny_cls(weights=CrossViTTinyWeights.IN1K)
  ```

- **`lucid.models.vision.convnext`** — pretrained weights for
  `convnext_xlarge_cls` (Liu et al., 2022, Table 11).  Hosted on
  [`lucid-dl/convnext-xlarge`](https://huggingface.co/lucid-dl/convnext-xlarge).
  Sourced from `timm/convnext_xlarge.fb_in22k_ft_in1k` (Facebook AI
  Research's ImageNet-22k pretraining → ImageNet-1k finetune; ~350M
  params, acc@1 ≈ 87.0% at 224×224).  Numeric parity vs timm: max
  abs logit diff `2.4e-5`.  Preset uses **bicubic** interpolation +
  resize_size=256 (timm default; differs from the four
  IMAGENET1K_V1 torchvision-sourced variants which use bilinear +
  variant-specific resize).  Adds a new `ConvNeXtTimmArch`
  converter class in `tools/convert_weights/convnext.py` for sourcing
  weights from timm rather than torchvision (key layout differs:
  `stem.0/1`, `stages.S.blocks.N.{conv_dw, mlp.fc1/fc2}`,
  `stages.S.downsample.0/1`, `head.norm/fc`).  Load via:
  ```python
  from lucid.models import convnext_xlarge_cls
  from lucid.models.weights import ConvNeXtXLargeWeights
  m = convnext_xlarge_cls(pretrained=True)
  m = convnext_xlarge_cls(weights=ConvNeXtXLargeWeights.FB_IN22K_FT_IN1K)
  ```

### Added

- **`lucid.utils.transforms`** — 4 new policy classes + 1 new transform:
  - `RandomErasing(p, scale, ratio, value)` (Zhong et al., 2017,
    arXiv:1708.04896) — single rectangular region erase, with
    constant / per-channel-tuple / `"random"` (i.i.d. normal) fill.
  - `TrivialAugmentWide(num_magnitude_bins, interpolation, fill, p)`
    (Müller & Hutter, 2021 — arXiv:2103.10158) — uniform sample of
    1 op + 1 magnitude per call.
  - `RandAugment(num_ops, magnitude, num_magnitude_bins, ...)` (Cubuk
    et al., 2020 — arXiv:1909.13719) — `num_ops` ops uniform-sampled
    with replacement; shared magnitude.
  - `AutoAugment(policy, num_magnitude_bins, ...)` (Cubuk et al.,
    2019 — arXiv:1805.09501) — 3 paper-faithful policy tables
    (`"imagenet"` / `"cifar10"` / `"svhn"`), 25 sub-policies each
    (verbatim from Tables 2/6/7).
- **`lucid.utils.transforms.functional`** — 5 new ops:
  - `adjust_sharpness(img, factor)` — PIL `ImageFilter.SMOOTH`
    convention with 1-pixel border preserved (parity with reference
    framework).
  - `autocontrast(img)` — per-channel min-max stretch to `[0, 1]`,
    flat channel passthrough.
  - `posterize(img, num_bits)` — bit-mask quantisation via
    uint8 round-trip, bit-exact PIL parity.
  - `solarize(img, threshold)` — invert pixels at or above threshold.
  - `invert(img)` — `1 - img`.
- **`lucid.utils.data`** — 4 new public exports:
  - `MixupCollator(alpha, *, num_classes, p)` (Zhang et al., 2018 —
    arXiv:1710.09412) — Beta(α,α) lambda mix; produces soft labels.
  - `CutMixCollator(alpha, *, num_classes, p)` (Yun et al., 2019 —
    arXiv:1905.04899) — random patch paste; effective λ recomputed
    after border clamping per paper Eq. 1.
  - `RandomMixupCutMixCollator(...)` — uniform random choice between
    the two per batch.
  - `RASampler(dataset, num_replicas, rank, shuffle, seed, num_repeats)`
    (Hoffer et al., 2020 — arXiv:1901.09335) — emits each unique
    index `num_repeats` times consecutively for in-batch
    augmentation diversity.
- **`lucid.utils.transforms.ImageClassificationAugment`** — 2 new
  `__init__` kwargs:
  - `auto_augment: str | None = None` — timm-style spec parser
    accepts `"ta_wide"`, `"ta"`, `"ra[-mM][-nN]"`,
    `"aa_imagenet"` / `"aa_cifar10"` / `"aa_svhn"`.
  - `random_erasing: float = 0.0` — applied **after** `Normalize`
    per reference recipe ordering.
- **AutoAugment shared infrastructure** — internal module
  `lucid.utils.transforms._autoaugment` exposes a 15-op vocabulary
  (`_OP_NAMES`), magnitude lookup (`_magnitudes_for`), and dispatch
  (`apply_op`) shared by all three policy classes; new op vocabulary
  is `Identity / ShearX / ShearY / TranslateX / TranslateY / Rotate /
  Brightness / Color / Contrast / Sharpness / Posterize / Solarize /
  AutoContrast / Equalize / Invert`.

### Verified — Numerical reference-framework parity

180 parity tests in `lucid/test/parity/transforms/` and
`lucid/test/parity/utils/` opt into reference-framework comparison
(`pytest -m parity`).  All pass against torch 2.12 / torchvision 0.27.

Reference-parity conventions adopted in `apply_op`:

- **ShearX / ShearY** anchor at `center=[0, 0]` (top-left, legacy
  AutoAugment paper convention) and sign-flip the angle to match the
  reference framework's matrix convention (Lucid's `affine_matrix`
  uses forward-warp ``y_out += tan·x``; reference uses inverse-warp
  ``y_out -= tan·x``).
- **Rotate** sign-flips the angle to match the reference framework's
  image-convention (positive degrees → clockwise) instead of Lucid's
  default math-convention (positive degrees → counter-clockwise).
- **TranslateX / TranslateY** — no flip needed; Lucid accepts the
  magnitude as a fraction of image size (per ``ImageClassificationAugment``
  contract), reference framework accepts integer pixels, converted at
  the parity-test boundary.

Known structural difference (not a bug): Lucid's `warp_affine` uses
`align_corners=True` while reference framework's `F.affine` uses
`align_corners=False`, so bilinear-interpolated geometric outputs
differ by up to ~1 source-sampling pixel.  Parity tests use NEAREST
interpolation with marker-position checks (semantic correctness) plus
a bounded-mean drift check on BILINEAR random images.

### Fixed

- `F.adjust_sharpness` — 1-pixel border is now preserved (matches
  PIL `ImageFilter.SMOOTH` convention) instead of bleeding through
  zero-padded `conv2d`.  Previously border pixels could clip to 1.0
  on a uniform input.

### Tested

- **615 new unit tests** across 5 files (`test_erasing.py`,
  `test_autoaugment_ops.py`, `test_mix.py`, `test_ra_sampler_spec.py`,
  plus extensions to `test_presets.py`).
- **180 new parity tests** across 5 files (`test_strong_aug_functional_parity.py`,
  `test_autoaugment_family_parity.py`, `test_random_erasing_parity.py`,
  `test_mix_collators_parity.py`).
- Full repo regression: 856/856 model tests, 770/770 utils unit
  tests, 30/30 weights tests — zero regression.

### Documentation

- Added retrospective `obsidian/retro/retro-strong-augment-suite.md`.
- Added op-contract `obsidian/op-contracts/op-autoaugment-magnitude.md`.
- Added engine quirk `obsidian/engine/engine-multiplicative-mask-broadcast.md`.
- Updated `obsidian/api/api-python-utils-data.md` for the 4 new
  exports (`__all__` count 21 → 25).
- Updated `obsidian/INDEX.md` with 3 new note references.

---

## [3.4.1] — 2026-05-22

**No-compile speed sweep across the norm family + Adam + ReLU.**  Pure
algorithmic restructures (CSE, `mean = sum × 1/N`, saved intermediates,
bias-correction folding) closing the remaining ref-framework gap on
ResNet-18 by 12.7 % wall, plus a critical AMP correctness fix that
enables transformer F16 training on Lucid for the first time since
3.3.0.  No new public API surface, no graph capture, no MPSGraph
dispatch changes — same MLX path, fewer kernel dispatches and fewer
recomputations.

**Headline (Mac Studio M4 Max, 5-run median):**

  ResNet-18 / CIFAR-10 / BS=32 F32:  36.76 → 32.10 ms  (-12.7 %)
                                     1.79× → ~1.53× ref-framework
  GPT-2-base step F32 (BS=32):                 ~193 ms   (~1.085× ref)
  GPT-2-base step AMP F16 (BS=32):  FAILED → 188 ms     (~1.091× ref)

**4-axis ref-framework gap after this release:**

| Workload              | Lucid vs ref |
|---                    |---           |
| Conv F32 (ResNet-18)  | 1.53×        |
| Conv AMP F16          | 1.13×        |
| Transformer F32       | 1.085×       |
| Transformer AMP F16   | 1.091×       |

Three of four are within 10 % — production parity.  The Conv F32 gap
remains the residual (multi-output backward structurally blocks MLX
kernel fusion); AMP F16 closes it.

### Performance

- **BN forward + running-stats EMA fusion** — `BatchNormNdBackward<N>::forward`
  now accepts optional `running_mean` / `running_var` / `momentum` parameters
  and performs the EMA update **in-place** inside the C++ forward kernel,
  reusing the same `saved_mean_` / `saved_rstd_` it already computes for
  autograd.  Eliminates the duplicate mean+var reduction over `x` that the
  Python `_update_running_stats` path required.  ResNet-18 step
  36.76 → 34.25 ms (−2.5 ms / −7 %).
- **Conv backward contig sweep** — drop trailing `mlx::core::contiguous` on
  returned `dW` in `conv_nd_backward` / `conv_transpose_nd_backward` and
  the input contigs feeding `conv_general` in the `compute_dx` / `compute_dW`
  lambdas.  Mirrors the 3.1.0 forward sweep + 3.4.0 norm-backward sweep.
  Conv2d backward microbench (ResNet-18 shapes): 21.36 → 20.76 ms.
- **Fused ReLU backward** — new `IBackend::relu_backward` virtual; GPU lowers
  to a single `mlx::core::where(greater(x, 0), g, 0)` kernel, CPU to a tight
  loop.  Replaces the prior 3-op chain (greater + astype + multiply) which
  MLX did not fuse across the Bool→F32 typecast boundary.  ReLU bwd
  microbench: 0.307 → 0.268 ms / call (−12.7 %), per-op parity with ref.
- **BN backward algorithmic restructure** — CSE `multiply(grad, xnorm)`
  (was computed twice) and replace the 4-reduction structure (sum + sum +
  mean + mean) with 2 keep-dims sums and 2 scalar multiplies by 1/N.
  ResNet-18 wall 33.74 → 32.78 ms (−1 ms).
- **BN forward polish** — same `mean → sum × 1/N` pattern in the forward
  path, plus drop trailing `contiguous(...)` on y / mean / rstd outputs.
  Framework polish (no measurable wall change as forward already fuses
  1.9×; fewer kernel dispatches per BN forward).
- **BN saved-xnorm** — `IBackend::batch_norm_forward` now returns 4 elements
  `[y, mean, rstd, xnorm]` (xnorm is the existing lazy MLX intermediate,
  zero extra forward cost); `IBackend::batch_norm_backward` gains a
  `saved_xnorm` parameter and the MLX path consumes it directly, skipping
  the `centered = x - mean` + `xnorm = centered * rstd` recomputation
  (2 element-wise ops on the full input tensor per BN bwd call).
  ResNet-18 wall 32.78 → 32.36 ms; BN bwd microbench shapes all 10–20 %
  faster.
- **Adam bias-correction algebraic fold** — fold `1/bc1` and `√bc2` /
  `1/√bc2` factors into pre-computed scalars `lr_eff = lr · √bc2 / bc1`
  and `eps_eff = ε · √bc2`, dropping the `m_hat = m_new / bc1` and
  `v_hat = v_new / bc2` materialisations per parameter (2 full-tensor
  broadcast multiplies × 60+ params per Adam.step).  ResNet-18 wall
  32.36 → 32.10 ms; pure Adam GPU 3.71 → 3.56 ms.
- **Norm family-wide `mean → sum × 1/N`** — extend the BN backward
  restructure to `layer_norm_backward`, `rms_norm_backward`,
  `group_norm_backward`.  ResNet wall unchanged (no LN/RMS/GN there);
  framework-wide benefit for every transformer / Llama-family LLM /
  segmentation workload using these norms.

### Fixed

- **AMP plumbing for LayerNorm / RMSNorm / GroupNorm forwards** — the three
  op schemas declared `AmpPolicy::ForceFP32` but their forwards never used
  `SchemaGuard` / `astype_op` to enforce it.  Under `with amp.autocast(F16):`
  the upstream op (typically `Embedding` with `AmpPolicy::Promote`) emits
  F16 while `gamma` / `beta` Parameter leaves stay F32, so the norm op's
  pre-cast `x->dtype() == gamma->dtype()` check threw `DtypeMismatch` and
  broke every transformer AMP F16 training run.  Fix mirrors
  `BatchNormNdBackward::forward`'s AMP path: `SchemaGuard` +
  `astype_op(x / gamma / beta, eff_dt)` so all three operands share the
  policy-resolved dtype before the kernel.  GPT-2-base AMP F16:
  FAILED → 188 ms (1.091× ref).

### Investigated, reverted

- **Conv-BN-ReLU fused autograd node (Option β)** — implemented a
  standalone `ConvBnRelu2dBackward` (`FuncOp<,5>`) + `conv_bn_relu_2d_op`
  fused forward that replaces 3 separate apply() calls with 1.  Bit-perfect
  parity (max|Δ|=0 on output + 5 gradients) but wall step +0.14 ms vs the
  unfused path (32.36 → 32.36 ms, within noise).  The autograd Engine
  cycle savings (~18 cycles × ~20 µs ≈ 0.36 ms expected) are dominated by
  MLX kernel execution time — which is unchanged because the fused C++
  apply() builds the same lazy MLX chain as the three separate apply()
  calls.  Implication: filling the
  `FusionPass::try_fuse_conv_bn_relu` placeholder properly would not
  deliver wall improvement on MLX 0.31.  ResNet wall is at the no-compile
  MLX floor.  Code reverted to keep the working tree clean; finding
  documented in
  `obsidian/perf/perf-bn-running-stats-fusion-2026-05-22.md`.

### Tests

- 221/221 nn parity + unit tests pass (`pytest lucid/test/parity/nn/
  lucid/test/unit/nn/`).
- 27/27 optim parity + unit tests pass.

### Vault notes

- `obsidian/perf/perf-bn-running-stats-fusion-2026-05-22.md` — full
  arc of this release, including the negative finding on Option β
  and the no-compile MLX floor analysis.
- `obsidian/api/api-cpp-tree.md` — Last verified bumped through every
  C++ surface change (BN forward 4-element return, BN backward
  `saved_xnorm` param, IBackend `relu_backward` virtual).

---

## [3.4.0] — 2026-05-21

**Per-op MPSGraph dispatch arrives.**  Apple's MPSGraph (the graph compiler
PyTorch MPS uses internally) now coexists with MLX inside the same
`GpuBackend`.  Per-op `should_dispatch_*` policies route the slowest
seven op families to fused MPSGraph kernels with an executable cache;
everything else still runs through MLX.  `device="metal"` semantics
are unchanged — the dispatch is invisible to user code, toggleable via
`LUCID_MPS_DISABLE=1` and observable via `LUCID_MPS_DEBUG=1`.

Two op families also got **MLX-side algorithm fixes** instead of MPSGraph
dispatch — embedding backward replaces a catastrophic onehot-matmul
(820 MB intermediate at GPT-2 vocab) with `mlx::core::scatter_add_axis`,
and LayerNorm / RMSNorm forward replace the 7-op composition with MLX's
own fused `fast::layer_norm` / `fast::rms_norm` primitives.

Phase 0 microbenchmarks (see `lucid_smoke/bench_op_microbench.py`,
measured on Mac Studio M4 Max) drove every dispatch decision.  Where
MPSGraph turned out to be net-negative (softmax backward, smaller silu
shapes), it was demoted from the gate.

### Performance — Mac Studio M4 Max (F32, vs PyTorch MPS 2.9.1)

| Op (worst-shape) | 3.3.0 (Lucid) | 3.4.0 (Lucid) | Torch | ratio change |
|---|---:|---:|---:|---|
| `gelu` fwd ffn-big (32×128×3072) | 13.90 ms | **1.18 ms** | 0.44 ms | 31× → **2.67×** torch |
| `gelu` bwd ffn-big | 14.37 ms | **1.66 ms** | 0.47 ms | 31× → **3.55×** torch |
| `embedding` bwd gpt2 (B×L=4096, V=50257) | 34.73 ms | **0.76 ms** | 1.26 ms | 28× → **0.61×** torch ← Lucid faster |
| `embedding` bwd bert (V=30522) | 21.13 ms | **0.57 ms** | 0.92 ms | 24× → **0.61×** torch ← Lucid faster |
| `layer_norm` fwd llama (16×256×4096) | 2.43 ms | **0.55 ms** | 0.55 ms | 4.4× → **1.00×** torch (parity) |
| `layer_norm` fwd gpt2 (32×128×768) | 0.46 ms | **0.21 ms** | 0.23 ms | 2.2× → **0.94×** torch ← Lucid faster |
| `layer_norm` bwd llama (gated dispatch) | 4.95 ms | 4.96 ms* | 2.57 ms | 1.92× → 1.93× torch |
| `rms_norm` fwd llama | 1.51 ms | **0.53 ms** | 0.53 ms | 2.8× → **1.01×** torch (parity) |
| `batch_norm` train bwd large_acts (32×64×112²) | 7.04 ms | **4.03 ms** | 1.31 ms | 5.47× → **3.08×** torch |
| `silu` bwd ffn-big (gated dispatch) | 2.63 ms | **1.72 ms** | 0.46 ms | 5.75× → **3.68×** torch |

*Within noise on this run; dispatch threshold tuned by gate.

End-to-end on a representative GPT-2-base step (B=16, L=128, V=50257,
d_model=768, d_ff=3072): **~205 ms (estimated 3.3.0) → 112 ms (3.4-dev)**
on Mac Studio M4 Max — roughly **2.2× → 1.21× PyTorch MPS** for transformer
training.  ResNet-18 / CIFAR-10 5-epoch unchanged from 3.3.0
(302.9 s / 1.79× PyTorch) — Wave A targets transformer hot paths, not
CNN ops.

### Added

- **New C++ engine sub-directory** `lucid/_C/backend/gpu/mps/` housing
  `MpsBridge.{h,mm}` (process-wide `MTLDevice` + `MTLCommandQueue`,
  `array_to_buffer` / `buffer_to_array` round-trip primitives — see
  `obsidian/engine/engine-mps-bridge-2026-05.md` for the bridge design),
  `MpsDispatch.{h,cpp}` (per-op heuristics + `LUCID_MPS_DISABLE` /
  `LUCID_MPS_DEBUG` env vars), and `MpsKernels.{h,mm}` (per-op fused
  MPSGraph kernels with a process-wide `MPSGraphExecutable` cache —
  graph compile is one-time per (shape, dtype, eps) signature; warm
  calls reuse the executable).
- **New `_C_engine.gelu_exact(a)`** Python binding wired into Python
  `F.gelu(x, approximate="none")` (the default exact erf-based GELU).
  Replaces a 10-op Python `_erf_approx` polynomial composition with a
  single autograd-aware engine call that dispatches the forward and
  backward to a fused MPSGraph kernel (or falls back to an MLX
  composition using `mlx::core::erf` natively).  Eliminates ~9 `_C_engine`
  ops from every `F.gelu(x)` Python call.
- **`IBackend::gelu_exact` + `IBackend::gelu_exact_backward`** virtuals,
  with implementations in both CPU and GPU backends; new
  `lucid::GeluExactBackward` autograd node (in `Activation.h`) and
  matching schema entry `"gelu_exact"`.
- **`IBackend::silu_backward`** virtual.  Previously the SiLU backward
  was composed at the autograd-node level from seven storage primitives
  (`sigmoid_storage` / `mul_scalar_storage` / …); it now delegates to the
  backend so the GPU path can dispatch a fused MPSGraph kernel for
  FFN-scale activations and the CPU path can use a single scalar loop.
- **`lucid_smoke/bench_op_microbench.py`** — 15 op families × ~60 shape
  variants × {F32, F16} microbench harness with paired Lucid (MLX) and
  PyTorch (MPS) measurements; outputs JSON, drove every dispatch
  decision in this release.

### Changed

- **`F.gelu(x, approximate="none")`** internally uses
  `_C_engine.gelu_exact` (a single autograd-aware op) instead of the
  10-op Python `_erf_approx` composition.  Numerical output is closer to
  PyTorch's exact GELU (uses `mlx::core::erf` / MPSGraph `erfWithTensor:`
  directly, vs the Abramowitz-Stegun polynomial approximation that the
  Python path used previously).  Bit-for-bit parity with PyTorch MPS
  (`max|lucid - torch| = 0` on every shape tested).  Private helper
  `_erf_approx` removed from `lucid/nn/functional/activations.py`.
- **`GpuBackend::embedding_backward`** rewritten from an onehot-matmul
  composition (`(M_total × N) × (N × D)` matmul of an
  `(M_total, N)`-shaped float-mask onehot tensor — 820 MB intermediate
  for GPT-2 `(B*L=4096, V=50257)`) to a direct
  `mlx::core::scatter_add_axis` call with index broadcast.  Same MLX
  primitive that the engine's existing `scatter_add_axis` op binds —
  see `obsidian/engine/engine-mlx-scatter-axis-vs-multiaxis` for the
  convention.  46× faster than 3.3.0 on GPT-2-input scale and now beats
  PyTorch MPS by 1.7×.  No MPSGraph dispatch needed.
- **`GpuBackend::layer_norm_forward`** and `rms_norm_forward` now use
  `mlx::core::fast::layer_norm` / `fast::rms_norm` (MLX's fused
  primitives, single Metal kernel) for the main output; saved-tensor
  `mean` and `rstd` for the backward are computed in parallel via
  `mlx::core::mean` + `var` reductions.  4-5× forward speedup on
  llama-scale, matches PyTorch MPS parity.
- **`IBackend::batch_norm_backward`** signature extended with
  `double eps` parameter; `BatchNormNdBackward<N>` stores `eps_` on
  the autograd node so the GPU MPSGraph kernel can reconstruct
  variance from `saved_rstd` (`var = 1/rstd² - eps`) for the canonical
  `normalizationGammaGradient*` / `normalizationBetaGradient*` /
  `normalizationGradient*` ops.  CPU backend ignores the new parameter
  (uses `saved_rstd` directly via the chain-rule formula).  Closes 1.75×
  of the BN large_acts backward gap (5.47× → 3.08× PyTorch).
- **`GpuBackend::softmax_backward`** wired with an MPSGraph dispatch
  hook gated at `axis_size >= 1024`, but the gate is currently hardcoded
  to return false — Phase 4 measurement showed both the MPSGraph
  canonical `softMaxGradientWithIncomingGradient:` and a hand-rolled
  chain were ~30 % slower than the MLX chain on `(4096, 50257)`
  (MPSGraph framework overhead exceeded the kernel saving).  Kernel
  code retained for reference / future re-evaluation.
- **`GpuBackend::gelu` / `gelu_backward`** (tanh-approximation variant)
  now route through MPSGraph when policy allows (universal — no shape
  gate).  Bit-for-bit parity with the MLX fallback path.

### Fixed

- **Depthwise / grouped Conv2d backward on Metal** no longer raises
  `[conv] If groups > 1, the output channels must be divisible by the
  number of groups. Got 1 output channels and 128 groups.`  Both the
  dx-via-flipped-conv and dW-via-channel-permute tricks in
  `GpuBackend::conv_nd_backward` were passing `opts.groups` to MLX's
  `conv_general`, but the channel rearrangement those tricks perform
  doesn't compose with MLX's grouped conv layout — they only worked
  for `groups == 1` despite the production code calling MLX with
  `opts.groups` regardless.  Fix: when `opts.groups > 1`, slice `x` /
  `W` / `grad_out` per group, run the ungrouped conv-tricks with
  `groups=1` on each slice, then concatenate.  Mirrors the per-group
  loop pattern already in `CpuBackend::conv_nd_backward`.  Six new
  parametrized parity tests at
  `lucid/test/parity/nn/test_conv_parity.py::TestConvGroupedParity`
  cover `{groups=2, groups=4, depthwise=16}` × `{forward, backward}`.
  ResNet-18 (which uses `groups=1` only) unaffected; **MobileNet /
  EfficientNet / depthwise paths now trainable on Metal**.  See
  `obsidian/debug/debug-conv-grouped-backward-2026-05.md`.
- **`Tensor.numpy()` (and other GPU→CPU bridge sites)** on a
  lazily-transposed MLX array no longer returns bytes in the
  underlying buffer's layout instead of the logical shape order.
  `conv_nd_forward`'s output transpose was deliberately left lazy
  (perf, see 3.0.3) so downstream MLX ops could fuse the stride;
  but `MlxBridge::download_gpu_to_cpu` was reading
  `arr.data<uint8_t>()` directly, which per MLX docs is contiguous
  bytes regardless of stride.  Fix: force
  `mlx::core::contiguous(arr)` before the memcpy.  Only affected
  direct `.numpy()` / `.tolist()` / `.to(device='cpu')` on raw
  unmaterialised conv outputs; downstream training paths were fine
  because the next op (BN, ReLU, …) materialised through MLX's
  stride-aware kernels.  Regression covered by new
  `lucid/test/unit/metal/test_metal.py::TestMetalLazyTransposeBridge`
  (permute-view + grouped Conv2d forward + grouped Conv2d backward
  grad).  See `obsidian/engine/engine-mlx-data-ignores-strides.md`.

### Performance (additional measurement notes)

- **`LUCID_MPS_DEBUG=1`** env var prints each dispatch decision plus
  per-call phase timing (sync / buffer alloc / kernel run) to stderr.
- **`LUCID_MPS_DISABLE=1`** env var disables the dispatch entirely
  (every op falls through to the MLX path) — useful for A/B comparing
  the dispatch vs the underlying MLX path, or for narrowing down
  which op a regression came from.
- Shape gates per op (Phase 4 tuned, M4 Max measurements):
  - `gelu` / `gelu_exact`: universal (every shape wins)
  - `batch_norm_train` fwd + bwd: `numel >= 8 M` (ImageNet-scale only;
    ResNet stays on MLX)
  - `layer_norm_backward`: `normalized_size >= 512 AND outer >= 256`
    (real transformer layers; skip Q/K/V small projections)
  - `silu_backward`: `numel >= 6 M` (FFN scale; CNN activation shapes
    stay on MLX)
  - `softmax_backward`: disabled (MPSGraph was net-negative)

### Vault notes

- `obsidian/architecture/arch-mps-dispatch-2026-05.md` — design rationale
- `obsidian/engine/engine-mps-bridge-2026-05.md` — bridge primitives + spike
- `obsidian/engine/engine-mlx-data-ignores-strides.md` — strided-bridge fix
- `obsidian/debug/debug-conv-grouped-backward-2026-05.md` — grouped conv fix
- `obsidian/perf/perf-mlx-op-baseline-2026-05.md` — Phase 0 baseline
- `obsidian/perf/perf-mpsgraph-shortlist-2026-05.md` — shortlist decisions

---

## [3.3.0] — 2026-05-20

AMP / mixed-precision activation **end-to-end**, with five engine-level
fixes that turn the surface plumbing into a feature users can actually
train with.  The autocast infrastructure (`AutocastGuard`,
`SchemaGuard`, `AmpPolicy`) has been wired into the codebase since the
3.0 series, but the **four hot ops that would benefit most —
`LinearBackward`, `ConvNdBackward<N>`, `MatmulBackward`,
`BatchNormNdBackward<N>`** — never called `SchemaGuard` to honor the
autocast scope.  Result: `with lucid.amp.autocast(F16):` had **no
effect** on the entire backbone of every CNN / MLP / transformer —
F32 was used regardless.  This release plumbs SchemaGuard into all
four; on top of that, five subtle gradient-flow bugs that would have
caused the plumbed AMP path to silently produce **random-accuracy
gradients** (10 % top-1 on ResNet-18 / CIFAR-10 — the model can't
learn even though wall-clock looks 2.5× faster) are fixed below.

### Fixed

- **AMP autocast scope now actually changes dtype** for `Conv1d` /
  `Conv2d` / `Conv3d` (`AmpPolicy::Promote`), `nn.Linear`
  (`AmpPolicy::Promote`), `lucid.matmul` (`AmpPolicy::Promote`), and
  `nn.BatchNorm{1,2,3}d` (`AmpPolicy::ForceFP32`).  Each forward
  invokes `SchemaGuard{schema_v1, x->dtype(), x->device()}` to
  resolve `effective_dtype()`, then casts its operands to that
  dtype.  Outside an autocast scope this is a no-op; inside
  `with amp.autocast(F16):` Conv / Linear / Matmul dispatch native
  F16 to MLX (Apple GPU runs F16 conv/matmul at roughly 1.4–1.8×
  FP32 throughput).
- **AMP cast now preserves the autograd chain (`AstypeBackward`).**
  The first attempt at the four ops above routed the cast through
  `detail::maybe_cast_for_kernel`, which produced a TensorImpl with
  `requires_grad=false`.  Downstream, `NaryKernel::wire_autograd`
  saw `any_grad=false` on the cast inputs and silently skipped the
  whole backward wiring — every parameter inside an autocast scope
  had `p.grad is None` after `loss.backward()`, the optimizer step
  ran on zero updates, and the model trained at random accuracy
  even with `GradScaler` enabled.  Replaced with the autograd-aware
  `astype_op`, which now wires a new `AstypeBackward` node when the
  input has `requires_grad`; the backward casts the incoming
  gradient back to the source dtype, keeping the chain intact and
  ensuring F32 parameter slots accumulate F32 gradients.  Same-dtype
  `astype_op(t, t->dtype())` is a no-op fast path that returns the
  input verbatim — the F32 baseline pays zero overhead.
- **`Tensor.to(dtype=...)` no longer strips the autograd grad_fn.**
  The same-device branch in `_to.py` called `clone_with_grad`
  unconditionally, which creates a fresh leaf `TensorImpl` and drops
  the `grad_fn` that `astype_op` had just wired.  Now the call is
  guarded behind `impl.requires_grad != self._impl.requires_grad` —
  the cast's freshly-installed backward node survives, so
  `logits.float()` mid-graph (the canonical AMP wrap-up that brings
  loss inputs back to F32) propagates gradients correctly.
- **`GradScaler.unscale_` no longer flushes F16 gradients to zero.**
  At the default `init_scale=2**16`, the unscale coefficient
  `1/65536 ≈ 1.526e-5` is **subnormal** in F16 (min-normal is
  `6.1e-5`); Apple Silicon's Metal backend flushes subnormals to
  zero, so a naive `full(shape, inv_scale, g.dtype=F16, ...)` coef
  becomes the zero tensor and every unscaled gradient collapses to
  0.  Additionally, mixed-dtype multiply (F16 grad × F32 coef) is
  rejected by `BinaryKernel`'s same-dtype validator (would
  segfault).  Now `unscale_` casts the gradient to F32 first, then
  multiplies by an F32 coef — matching the reference framework's
  AMP path.  The optimizer receives clean F32 gradients to update
  the F32 parameter slots with.
- **`AccumulateGrad` and `accumulate_into` now coerce mixed-dtype
  gradients.**  In ResNet-style residual blocks two paths can
  converge on the same parameter at different effective dtypes —
  e.g. the `c1` Conv emits F16 grad while a sibling BN
  (`ForceFP32`) emits F32.  The leaf accumulator now casts incoming
  grads to the parameter's own dtype before storing; the
  intermediate-node accumulator (`accumulate_into` in
  `autograd/Helpers.cpp`) casts the source to the destination's
  dtype before adding.  Without this, GPU `mlx::core::add` and CPU
  `cpu_add_inplace` would throw `DtypeMismatch` and the backward
  pass would fail to even complete on every multi-path AMP model.
- **`gpu_backend::full(dtype=F16)`** was `NotImplementedError`.
  Triggered by Python scalar promotions touching a cast F16 tensor
  inside autocast (e.g. BatchNorm's running-stats update builds an
  F16 scalar tensor).  Now creates an F32 scalar then `astype` to
  F16 — same path the rest of the F16 dispatch uses.  Also wired
  I8 / I16 cases that had been left as `NotImplementedError`.
- **`BatchNormEvalBackward` (the `model.eval()` BN path) now honors
  AMP.**  The eval-mode op declared `AmpPolicy::ForceFP32` in its
  schema but `forward()` never called `SchemaGuard` — under
  `model.eval()` + `with amp.autocast(F16):` the F16 activations
  were passed straight into the F32 running-mean / running-var
  buffers.  The backend's `batch_norm_eval_forward` doesn't validate
  dtype consistency and silently produced NaN outputs, so on
  Mac Studio ResNet-18 / CIFAR-10 the **training loop converged
  normally (80 % train acc) but `evaluate()` reported
  `test_loss=nan, test_acc=10 %`**.  Now `forward()` resolves
  `eff_dt = F32` via SchemaGuard and `astype_op`-casts all five
  inputs (x / mean / var / γ / β) up to F32 before the kernel call,
  matching the training-mode path.
- **`BatchNorm` / `InstanceNorm` running stats no longer drift to
  F16 under autocast.**  ``_update_running_stats`` mixes the F32
  buffer with the batch reduction in a sequence of ``mul`` / ``add``
  ops; ``mul`` is registered ``AmpPolicy::Promote`` and ``var`` is
  ``AmpPolicy::KeepInput``, so inside ``with amp.autocast(F16):``
  every iteration silently demoted the running buffers from F32 to
  F16.  After thousands of training steps the F16 precision loss
  poisoned the stats and ``model.eval()`` produced 10–18 % test
  accuracy on CIFAR-10 even though training itself converged.
  Wrapped the update in ``AutocastGuard(F32)`` (RAII via CPython
  refcount drop on exit) and ``.to(buffer_dtype)``-cast ``x`` *before*
  computing batch_mean / batch_var so the F32 buffers stay F32 and
  the variance is computed at full precision.  Mac Studio
  ResNet-18 / CIFAR-10 after the fix: ``test_acc=77.75 %`` vs F32
  baseline ``79.95 %`` — the residual 2.2 pp gap is the standard
  F16-precision tax, not a correctness bug.
- **Strict dtype-match checks** in Conv / Linear / Matmul / BN
  fired before `SchemaGuard` could unify dtypes under autocast
  (upstream Conv had cast x to F16 while `gamma` / `beta` were
  still F32 on the Parameter slots).  Moved each check to *after*
  the AMP cast, where all operands share the policy-resolved
  dtype.

### Optimised

- **`eval_tensors_async` — new C++ binding around
  `mlx::core::async_eval`.**  Schedules batched GPU evaluation
  *without* blocking the CPU thread, but still finalises the MLX
  lazy expression graph at schedule time so parent activation
  references are released and downstream allocators can reclaim
  memory.  Exported as `lucid._C.engine.eval_tensors_async(list)`.
  Drop-in replacement for `eval_tensors` whenever the caller only
  needs the lazy-chain break, not the GPU completion barrier.
- **`_eval_running_stats_metal` switched to `eval_tensors_async`.**
  BatchNorm / InstanceNorm running-stats update no longer issues a
  GPU sync per layer.  3.2.1 had introduced the sync as a memory
  leak fix (running stats live outside the loss graph, so they were
  never evaluated and accumulated one full forward graph per step);
  switching to `async_eval` keeps that fix while dropping the
  per-BN barrier.  **Single biggest win in this release** — see the
  Performance section.
- **`Adam` / `AdamW` per-step scalar cache (`AdamScalarCache`).**
  The 8 broadcast scalars (`β1`, `1-β1`, `β2`, `1-β2`, `eps`, `lr`,
  `1/bc1`, `1/bc2`) are now built **once per step** at the first
  parameter and reused across the remaining ~64 parameters of a
  typical ResNet-18 step — instead of constructing
  `params.size() * 8` MLX scalar arrays per call (520 for
  ResNet-18).  Cache invalidates when `step_count_` advances or the
  param dtype changes (mixed-precision case) or `set_lr` is called.
  Effect on the timing-loop is currently in the measurement-noise
  band (~0.2 ms / step on M4 Max), but the infrastructure is sound
  and pays off more once the MLX schedule gets cheaper or the
  pattern is reused by other optimizers.
- **Backward-path `contiguous(...)` sweep — extension of 3.1.0's
  forward sweep.**  Removed redundant `wrap_mlx_array(contiguous(...))`
  on the return path of `batch_norm_backward`, `layer_norm_backward`,
  `rms_norm_backward`, and `group_norm_backward` — MLX `multiply` /
  `sum` produce contiguous tensors and `reshape` preserves
  contiguity, so the trailing materialisation was breaking lazy
  fusion at the autograd boundary.  Forward kernels of these ops
  were already cleaned in 3.1.0; the 3.4-perf-sweep applies the
  same treatment to their backward halves.  Per-call savings are
  small (~0.1 ms) but consistent with the 3.1.0 sweep philosophy.
- **`_update_running_stats` micro-clean.**  Dropped the redundant
  `.detach()` calls on `batch_mean` / `batch_var` / `new_rm` /
  `new_rv` inside the `with no_grad():` context — every tensor
  computed there already has `requires_grad=False`, so detach was a
  Python+pybind round-trip with no observable effect.  Same change
  applied to InstanceNorm's equivalent path.

### Performance

- **M1 Pro TinyResNet train step** (BS=32, 4 residual blocks):
  - F32 baseline:    median 93.3 ms
  - AMP F16:         median 86.5 ms (**−7 %**)
- **Mac Studio M4 Max ResNet-18 / CIFAR-10** (BS=32, 1 epoch,
  measured *after* the 3.4 perf sweep above):

  | Mode             | 3.3.0 baseline | **3.3.0 final** | Δ            |
  |------------------|----------------|-----------------|--------------|
  | F32 (1 epoch)    | 68.23 s        | **58.62 s**     | **−14.1 %**  |
  | F32 (step median)| 43.24 ms       | **36.27 ms**    | **−16.1 %**  |
  | F32 forward      | 16.69 ms       | **9.91 ms**     | **−40.6 %**  |
  | AMP F16 (1 epoch)| 88.86 s        | **77.58 s**     | **−12.7 %**  |
  | AMP F16 (step)   | 56.66 ms       | **49.27 ms**    | **−13.0 %**  |

  vs **PyTorch MPS 2.9.1** on the same workload (`torch_resnet_cifar`
  with `torch.from_numpy` pre-tensorised data, identical optimizer /
  hyperparams):

  | Mode    | PyTorch | Lucid 3.3.0 baseline | **Lucid 3.3.0 final** |
  |---------|---------|----------------------|------------------------|
  | F32     | 32.46 s | 68.23 s (2.10×)      | **58.62 s (1.80×)**    |
  | AMP F16 | 68.58 s | 88.86 s (1.30×)      | **77.58 s (1.13×)**    |

  Memory remains better than the reference framework — peak GPU
  398 MiB (F32) / 444 MiB (AMP) vs reference 430 / 510 MiB
  respectively.  Numerical parity preserved (Lucid F32 test acc
  55.10 % vs reference 55.41 % on 1-epoch CIFAR-10, within noise).
  AMP correctness verified end-to-end at 5 epochs: 77.75 % vs F32
  79.95 %, the standard F16-precision tax.

  The single biggest contributor is the `async_eval` switch — it
  removes 16 GPU sync barriers per forward (one per BatchNorm
  layer in ResNet-18), saving ~5.9 ms / forward and ~9.2 s / epoch.

  The residual 1.80× gap on F32 is *not* Python-overhead bound:
  step time scales **linearly with batch size** (BS=32 → 36 ms,
  BS=128 → 143 ms; ratio 3.93×) — Python dispatch overhead is
  fixed-cost so the time would grow *sub-linearly* if Python were
  the bottleneck.  The gap is dominated by **MLX op-level lazy
  graph vs MPSGraph fused-kernel** scheduling:  Apple's
  MPSGraph fuses `conv + bias + activation + BN` into a single
  kernel launch, while MLX schedules each op as a separate node.
  ResNet-18 backward (where the gap is largest, ~6.4 ms vs
  PyTorch 11.55 ms — yes, Lucid backward kernels are actually
  *faster* in isolation, but full-step is slower because Adam
  and forward Python overhead are larger).  Closing this requires
  either `lucid.compile()` (graph capture + MLX `compile`) or
  upstream MLX adopting MPSGraph kernels — both out of scope here.

### Investigated, no action

- **Adam foreach-fusion** — projected 8–15 % speedup based on the
  per-param Python-dispatch model.  Actual measurement: Adam.step()
  lazy-build cost is **0.48 ms (0.5 %)** of training step on M1 Pro.
  The 27 ms figure that motivated the projection was eval-time GPU
  compute (deferred to next `loss.item()`), not Python dispatch.
  Lucid's C++ `Optimizer::step()` already loops in a single pybind
  dispatch and MLX's lazy graph already batches the per-param
  updates.  No real opportunity; the projection assumed PyTorch's
  per-param Python-dispatch model.
- **Other optimizers (SGD / RMSProp / NAdam / RAdam / Adamax /
  Adagrad / Adadelta) per-step scalar cache.**  Same pattern as
  `AdamScalarCache` would mechanically apply, but the Adam version
  produced noise-level savings on M4 Max (~0.2 ms / step) and the
  other optimizers have *fewer* per-step scalars to hoist.  Skipped
  in this release; the infrastructure landed in `Adam.h` /
  `Adam.cpp` so a follow-up can roll it out symmetrically when the
  underlying MLX dispatch cost rises (or when a benchmark surfaces
  a real win).
- **`conv_nd_backward` redundant-`contiguous(...)` removal.**  Each
  of the trailing `contiguous` wraps there carries an explicit
  "PERF" comment justifying its presence (MLX `conv_general`
  kernel selection requires contiguous inputs and the
  transpose-then-contig sequence is wired into the
  forward-symmetric pattern).  Touching them would be a
  correctness risk for marginal gain.
- **`DataLoader` per-step overhead** — measured at ~1.55 ms / step
  on the current workload, which translates to ~2.4 s / epoch for
  1562 iterations.  Decomposition: 0.34 ms for the
  `next(iter)` + `.to('metal')` + sync of one batch, the rest is
  Python-side loop bookkeeping (collate, list construction).  The
  inherent batch-slicing + collate API cost cannot be made smaller
  without breaking the `__getitem__`-per-sample contract that
  user-defined `Dataset` subclasses depend on; switching to
  `TensorDataset` (vectorised `__getitems__` fast path that landed
  in 3.2.0) did not change the median step time on this workload
  because the timing was already dominated by the GPU step, not
  the data prep.

### API

- **`lucid.amp.autocast(dtype=lucid.float16)`** is functional
  end-to-end for the four ops above.  Usage matches the reference
  framework's `cuda.amp.autocast`:
  ```python
  import lucid.amp as amp
  scaler = amp.GradScaler()
  for x, y in loader:
      opt.zero_grad()
      with amp.autocast(dtype=lucid.float16):
          out = model(x)              # Conv / Linear / Matmul → F16
          out_f32 = out.float()       # cast back for loss
          loss = loss_fn(out_f32, y)  # F32 loss (BN forces F32 inside)
      scaler.scale(loss).backward()    # grads land at parameter dtype
      scaler.step(opt)                 # unscale in F32
      scaler.update()
  ```
  On CPU the F16 path is silently demoted to F32 (Accelerate has no
  F16 arithmetic).  No public Python API surface change — the
  autocast context and `GradScaler` already existed.  New C++
  export: `lucid::AstypeBackward` (autograd node for `astype_op`,
  exposed only through the existing `astype_op` free function).

### Tests

All 50 AMP / autograd / integration tests pass; 596 nn + ops unit
tests pass; existing F32 training paths are byte-identical to 3.2.2
(SchemaGuard fast-path returns input dtype when no autocast active).
`test_amp_train.py` updated to cast the model output back to F32
before computing the loss — the canonical AMP pattern that the
plumbing now actually exercises.  Pre-existing 5 `flatten` failures
in `test_parity_func.py::TestJVPParity` / `TestJacFwdParity` /
`TestVmapJacfwdParity` predate this release (verified on 3.2.2
baseline) and are unrelated; see func module backlog.

---

## [3.2.2] — 2026-05-20

Codebase-wide inefficiency sweep prompted by a deep audit after the
3.2.1 BN-leak hotfix.  Six independent improvements grouped by cost
(critical leak fix + five medium-ROI hot-path optimisations) + a
broader contiguous-removal sweep that extends 3.1.0's work.

### Fixed

- **`nn.InstanceNorm{1,2,3}d._update_running_stats` lazy-graph leak.**
  Same root cause as 3.2.1's BatchNorm fix: the running-stats update
  `(1 - m) * running_mean + m * batch_mean` builds a lazy MLX
  expression that holds the entire forward graph (conv weights +
  activations) as parents through the `batch_mean` parent.
  `.detach()` clears autograd but not the MLX lazy chain, and
  `loss.item()` only evaluates the loss path — running stats
  accumulate one full forward graph per step.  Trigger condition:
  `InstanceNorm(track_running_stats=True)` on Metal (default is
  False, so most users are unaffected, but the opt-in path used by
  RNN / time-series models was vulnerable).  Fix mirrors the 3.2.1
  one-liner: force-eval running stats after update via
  `_eval_running_stats_metal()`.

### Performance

- **`_REGISTRY` linear scan → O(1) dict lookup** in
  `lucid._ops.__init__._make_free_fn`.  Each free-function bind
  previously walked all ~500–1000 ops; with the new
  `_REGISTRY_BY_FREE_FN` index the lookup is constant-time.  Module-
  load cost ~1 ms saved, and the path is also hit by late-bound name
  resolution.
- **`nn.Module.__call__` early-exit on hookless modules.**  Skips
  the four `OrderedDict` iterations (`_GLOBAL_FORWARD_PRE_HOOKS`,
  `self._forward_pre_hooks`, the post-fwd equivalents, and the
  backward-hook check) when no hooks are registered.  Saves ~15–20 µs
  per `forward()` call on the 99 % case; over a ResNet-18 forward
  (50+ module calls) that's ~1 ms / batch.
- **Default dtype/device cache in `lucid._dispatch.normalize_factory_kwargs`.**
  Process-lifetime cache of `to_engine_dtype(get_default_dtype())`
  and `_parse_device(get_default_device())`.  Invalidated by
  `lucid.set_default_dtype` / `lucid.set_default_device` (rare in
  practice).  Was costing ~0.5–1.2 µs per op call before; now ~0.1 µs.
  Mirrors the same pattern that `lucid._factories.converters`
  already used for the ndarray-fast-path device cache.
- **Conditional `Optimizer.step()` wrapper.**  Previously every
  optimizer subclass had its `step()` unconditionally wrapped in
  `_step_with_eval` that checked `AUTO_EVAL_AFTER_STEP` at runtime —
  even though the default has been False since 3.0.3.  Now the
  wrapper is installed only when `AUTO_EVAL_AFTER_STEP = True` at
  subclass declaration; the default path runs the user's raw
  `step()`.  Saves ~0.7 µs / step.  *Behaviour note*: toggling
  `AUTO_EVAL_AFTER_STEP` at runtime no longer enables auto-flush for
  subclasses declared with the default.  To opt back in, set the
  class attribute before the subclass is defined.
- **Contiguous-sweep follow-up (3.1.0 extension).**  21 more
  `wrap_mlx_array(::mlx::core::contiguous(<expr>), dt)` sites
  identified as safe to drop (operands produce fresh contiguous
  output):
    * `lucid/_C/backend/gpu/GpuBackend.h`: 16 sites — `zeros`, `ones`,
      `reverse_along_axis`, `trace`, `trace_backward`, `where`
      forward + backward, `masked_fill`, `gather`,
      `scatter_add_axis_backward`, `pad`, `concatenate`, `stack`,
      `topk` (values), `argsort`.
    * `lucid/_C/ops/ufunc/Scan.cpp`: 4 sites — `cummax_backward` /
      `cummin_backward` F32 / F64 paths.
    * `lucid/_C/ops/utils/Nextafter.cpp`: 1 site — `nextafter` view cast.
  Cumulative effect on training loops that pass through these ops:
  modest individually (~0.1–0.5 % each); over a full forward
  graph the deferred-materialization wins add up to ~1–2 % on
  workloads that use these ops.

### Cumulative estimated impact

| Change | Per-call overhead saved | Per-epoch effect (LeNet-5/MNIST) |
|---|---|---|
| `_REGISTRY` dict lookup | ~2 µs (one-shot at module load) | negligible runtime |
| `Module.__call__` early-exit | ~15–20 µs / forward | ~+1 % throughput |
| dispatch dtype/device cache | ~1 µs / op | ~+0.5 % |
| optimizer wrapper conditional | ~0.7 µs / step | ~+0.3 % |
| Contiguous sweep (21 sites) | varies | ~+1 % on relevant workloads |
| **Total** | | **~+2–3 % LeNet, +OOM safety for InstanceNorm** |

### Tests

501 tests pass (factories, autograd, device, metal, nn unit, nn parity,
ops parity, optim parity, data utils parity).  No public-API
regression; all 3.2.1 behaviour preserved except for the documented
``AUTO_EVAL_AFTER_STEP`` runtime-toggle edge case.

### Migration

`Optimizer.AUTO_EVAL_AFTER_STEP` runtime toggle: if you previously
relied on `Adam.AUTO_EVAL_AFTER_STEP = True` *after* declaration to
enable auto-flush, set it inside the subclass body instead.  All
other changes are transparent.

---

## [3.2.1] — 2026-05-20

BatchNorm running-stats lazy-graph leak hotfix.  Found during a
CIFAR-10 / ResNet-18 measurement on Mac Studio: training consistently
OOM'd at ~batch 400 (bs=32) regardless of memory pressure or cache
clearing.  Bisected to:

  * Simple Linear-only training: no leak ✓
  * Conv2d-only training: no leak ✓
  * BatchNorm2d-only training: no leak ✓
  * Conv2d + BatchNorm2d (CBR pattern): **+4 MB/iter** leak 🔥
  * Residual block (2× CBR + skip): **+8 MB/iter** leak 🔥
  * Full ResNet-18: **+37 MB/iter** leak → OOM after few hundred batches

### Root cause

`nn.BatchNorm{1,2,3}d._update_running_stats` constructs the new
``running_mean`` / ``running_var`` as a *lazy MLX expression*:

```python
new_rm = (1 - eff) * running_mean + eff * batch_mean
self._buffers["running_mean"] = new_rm.detach()
```

`.detach()` clears the autograd graph but **leaves the MLX lazy
expression intact**.  The new buffer holds the old running_mean,
batch_mean, and indirectly the entire forward graph that produced the
batch's input (conv weights + activations) as graph parents.

The training loop's only force-evaluation point is ``loss.item()``,
which materialises the path connected to the loss.  BN running stats
are **not** connected to the loss (they're statistics, not gradients
flow targets), so the running-stats lazy chain accumulates one full
forward graph per training step and is never collected.

Pure-MLX experiments verified that MLX *does* release parents after
``mx.eval()`` — so the fix is just to eval the running stats
explicitly after the update.

### Fix

`nn.BatchNorm{1,2,3}d._update_running_stats` now calls
`_eval_running_stats_metal(self._buffers)` after assigning the new
running_mean / running_var.  That helper dispatches a single
`engine.eval_tensors([running_mean, running_var, num_batches_tracked])`
which forces materialisation and detaches the lazy expression's
parents.

### Measurement (M4 Max Mac Studio, ResNet-18 / bs=16)

| Pattern | Active memory growth | 30-iter total |
|---|---|---|
| Before fix | +8 MB/iter (residual block) | 228 MB after 20 iter |
| **After fix** | **stable** | **64 MB across all iters** |

For full ResNet-18 the growth was +37 MB/iter → 5-epoch projection 286 GB (impossible).  After fix: stable across full training.

### Performance

No measurable throughput regression — the eval call adds a sync
barrier for ~tens of small tensors per BN layer, which is the same
work MLX would have done anyway when the running stats are finally
read.  CPU-only path is unaffected (the helper skips when buffers are
on CPU).

### Tests

44 BN + norm parity tests pass on local M1 Pro.  Mac Studio full
ResNet-18 / CIFAR-10 5-epoch training now completes (was OOM on 3.2.0
and earlier).

### Migration

No user code change needed — fix is transparent.  Existing models
using `nn.BatchNorm{1,2,3}d` benefit immediately on `pip install --upgrade`.

---

## [3.2.0] — 2026-05-17

Training-pipeline overhead pass.  After 3.1.0's GPU-kernel fusion sweep
brought Lucid's forward to within +3.9 % of raw MLX, the next layer of
the LeNet-5 / MNIST profile pointed at Python-side hot loops: 48 % of
per-epoch time in `engine.item()`, 30 % in `Dataset.__getitem__` →
`lucid.tensor(np_array)`, and small per-call overhead in `.to(device)`
/ `.long()`.  3.2.0 collapses each of those.

A new isolated raw-MLX vs PyTorch-MPS measurement (Mac Studio M4 Max,
LeNet-5, varying batch sizes) also corrected the framing of the gap:
**MLX matches or beats PyTorch MPS at the GPU-kernel level** for
forward+backward on training-scale workloads (0.52× at BS=16, 0.60× at
BS=64).  The ~2.2× wall-clock gap on the full training script is
non-GPU pipeline overhead; 3.2.0 targets it directly.

### New (small) public API

- **`lucid.nn.functional.accuracy(logits, target, *, dim=-1)`** — fused
  `(argmax == target).float().mean()`, returns a 0-d Tensor in
  `[0, 1]`.
- **`lucid.nn.functional.correct_count(logits, target, *, dim=-1)`** —
  fused `(argmax == target).long().sum()`, returns a 0-d int64 Tensor.
  Pairs naturally with the `running_correct += ... .item()` training
  pattern: one Python wrap instead of four.
- **`Dataset.__getitems__(indices) -> already-batched`** — optional
  protocol method.  When present on a dataset, `DataLoader` skips the
  per-sample `__getitem__` loop + `collate_fn` and passes the result
  through directly.  Backward-compatible: datasets without
  `__getitems__` keep working unchanged.
- **`TensorDataset.__getitems__`** — vectorised override using fancy
  indexing.  When the wrapped tensors live on Metal, the resulting
  batch tensors stay on Metal — no per-batch `.to(device)` round-trip
  in the training loop.

### Performance

- **`TensorImpl::item()` direct memory read.**  Old path:
  `to_bytes()` → `download_gpu_to_cpu()` → fresh `CpuStorage` +
  `py::bytes` allocation + extract + decode.  New path: pointer-offset
  into the storage buffer (CPU) or `mx::array::data<T>()` after `eval()`
  (GPU), then decode the single scalar.  cProfile of LeNet-5/MNIST
  training counted `engine.item()` as 1.63 s of 3.34 s per epoch (48 %).
  Measured on M4 Max:
    * CPU 0-d item: ~5 µs → **0.25 µs** (20× faster)
    * Metal item (already-evaluated): ~870 µs → **0.29 µs** (3000× faster — old path's bytes-roundtrip was the dominant cost)
    * Metal item-after-compute: **221 µs**, which is now the genuine
      `mx::array::eval()` sync cost; PyTorch MPS's `.item()` is in the
      same ballpark.  Lucid overhead is effectively zero on this path.
- **`Tensor.to(device=...)` no-op fast path.**  When the kwarg is the
  only argument and the tensor is already on the requested device, the
  whole arg-parse + dtype/device normalisation walk is bypassed via a
  string→engine.Device lookup table.  3 µs/call → 1.12 µs/call (M4 Max).
- **dtype shortcut methods no-op fast paths** (`.long() .float()
  .double() .half() .int() .bool() .cpu() .metal()`).  All eight now
  short-circuit to `return self` when the source already matches the
  target dtype/device — the docstrings already documented this as
  no-op semantics, but the implementation went through `to(...)` 's
  full machinery (~2.5 µs).  Now ~0.96 µs.
- **`lucid.tensor(np.ndarray)` fast path.**  For the hot
  `lucid.tensor(np_array)` case with no dtype/device override, skip
  `normalize_factory_kwargs`, the `_try_numpy_free_to_impl` isinstance
  gauntlet, `_np_dtype_to_engine`'s `np.dtype.name` lookup, and
  `np.ascontiguousarray` (gated on the array's `C_CONTIGUOUS` flag).
  Microbench: 9.0 µs/call → 2.17 µs/call (4.1× faster).
- **`TensorDataset` + vectorised batch fetch.**  With pre-tensorised
  data, the DataLoader path goes from 60 k `__getitem__` calls +
  64-element stack per batch to one fancy index per wrapped tensor.
  Measured per-batch cost on (60 000, 1, 28, 28) MNIST-shape:
    * old `NumpyMNIST` per-sample pattern: **793 µs/batch**
    * `TensorDataset` (CPU): 722 µs/batch (−9 %)
    * **`TensorDataset` (Metal, dataset already on GPU): 246 µs/batch
      (−69 %, 3.2× faster)**
  The Metal-resident variant also makes the per-batch `.to(device=)` in
  user code a no-op (already on Metal) — both effects compose.

### Notes on what *didn't* help (investigated, then deferred)

A pipeline-overhead profile evaluated four hypothetical wins.  Two of
them lost; only one of the wins generalises cleanly to all users.

| Mode | 1-epoch wall | vs baseline | Verdict |
|---|---|---|---|
| BASELINE (per-sample tensor + 2 `.item()` / batch) | 2.50 s | — | reference |
| Lazy GPU metric accumulation (no per-batch `.item()`) | 2.68 s | +7.1 % | **regression** — lazy graph bloats |
| Batched-collate (`__getitem__` returns numpy slice) | 1.89 s | −24.5 % | win, ships as the `TensorDataset` pattern above |
| Multi-worker DataLoader (nw=2) | 2.52 s | +0.8 % | neutral on MNIST-sized data |
| Multi-worker DataLoader (nw=4) | 2.66 s | +6.4 % | regression on small data |

Net: per-batch `.item()` sync is *not* a bottleneck once the dataset
path is fast — it actually acts as natural backpressure that keeps the
MLX lazy graph manageable.  Multi-worker DataLoader stays on the
roadmap for ImageNet-scale workloads but adds no value here.

### Tests

361 tests pass: 142 nn unit + 73 nn parity + 118 ops/optim/autograd
parity + 11 data utils parity + integration data-pipeline + factory /
device / metal regression.  No public-API regression.  All 3.1.0
behaviour preserved.

### Migration note

No code change required to benefit from the `.item()` / `.to()` /
`lucid.tensor(np_array)` fast paths — they're internal.

For the `TensorDataset` win, the recommended pattern is:

```python
# 3.2.0+ recommended pattern for in-memory datasets
import lucid
from lucid.utils.data import TensorDataset, DataLoader

# Pre-load entire dataset to GPU once
X = lucid.tensor(train_x_np).to("metal")
y = lucid.tensor(train_y_np).to("metal")
loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

# Training loop — batches are already on Metal
for x, y in loader:
    logits = model(x)
    loss = loss_fn(logits, y)
    loss.backward()
    opt.step()
```

The per-sample `__getitem__ → lucid.tensor(np_array)` pattern continues
to work for streaming or larger-than-memory datasets.

---

## [3.1.1] — 2026-05-17

DataLoader-side Python overhead pass.  Deep cProfile of LeNet-5/MNIST
training revealed that `lucid.tensor(np_array)` is the single hottest
Python call in a real training loop (≈ 120 k calls / epoch via
per-sample tensorisation inside `Dataset.__getitem__`), accounting for
**~33 % of per-epoch CPU time** at BS=64.  The non-GPU side of Lucid's
PyTorch gap — not GPU kernel speed — is what 3.1.1 targets.

### Performance

- **`lucid.tensor(np_array)` fast path.**  For the hot case
  `lucid.tensor(np_array)` with no dtype / device / requires_grad
  override, skip:
    * `normalize_factory_kwargs` (dtype + device parsing — ~150 ns/call)
    * `_try_numpy_free_to_impl` isinstance gauntlet (ndarray bails out)
    * `_np_dtype_to_engine` (`.name` lookup → string formatting — measured
      at ~120 ns/call on M1 Pro just for ``np.dtype.name``)
    * `np.ascontiguousarray` (gated on the array's `C_CONTIGUOUS` flag —
      a no-op when the array is already contiguous, but the call itself
      cost ~1 µs)
  When the array is already C-contiguous, the path collapses to a
  single `_C_engine.TensorImpl(arr, default_device, False)` constructor
  call.  Microbench on M1 Pro:
    * Before: 9.0 µs / call (60 k iter median, fp32 (1, 28, 28) array)
    * After: **2.17 µs / call (−76 %, 4.1× faster)**
- **Cached default-device enum.**  Resolving the default device through
  `get_default_device() → _parse_device` cost ~50 ns × 120 k = ~6 ms /
  epoch.  Cached now in `_CACHED_DEFAULT_DEVICE_ENUM`; invalidated by
  `lucid.set_default_device` (rare in practice — set once per process).

### Notes on what *didn't* help

A deep training-pipeline profile evaluated four hypothetical wins:

| Mode | Wall-clock (1 epoch) | vs baseline | Verdict |
|---|---|---|---|
| BASELINE (per-sample `lucid.tensor` + 2 `.item()` / batch) | 2.50 s | — | reference |
| Lazy GPU metric accumulation (no per-batch `.item()`) | 2.68 s | **+7.1 %** | **regression** — lazy graph bloats |
| Batched-collate (`__getitem__` returns numpy slice) | 1.89 s | −24.5 % | win |
| Batched-collate + lazy metric (combined) | 1.65 s | −34.1 % | best |
| Multi-worker DataLoader (nw=2) | 2.52 s | +0.8 % | neutral |
| Multi-worker DataLoader (nw=4) | 2.66 s | +6.4 % | regression on small data |

Key takeaways folded into the 3.1.1 release:

- `.item()` per-batch sync is **not** the bottleneck — removing it
  causes lazy-graph bloat that costs more than the saved sync time.
  Per-batch sync acts as natural backpressure.
- Multi-worker DataLoader **does not help** for cheap-to-load datasets
  (MNIST-size).  Subprocess spawn + IPC overhead exceeds the loading
  cost.  Reserve `num_workers > 0` for ImageNet-scale data.
- The biggest realisable win — batched `__getitem__` returning numpy
  slices instead of pre-tensorised samples — is a *user-side* pattern,
  not a Lucid internal change.  The 3.1.1 fast path makes even the
  legacy pre-tensorised pattern 4× faster, so existing code benefits
  without modification.

### Tests

171 factory + ops parity tests pass (same coverage as 3.1.0).
No public API surface change; drop-in replacement for 3.1.0.

---

## [3.1.0] — 2026-05-16

Metal performance pass — focus on lazy-graph fusion.  Earned by a
deep per-layer profile of LeNet-5 that revealed Lucid's GPU forward
was **+57.9 % slower** than the raw MLX equivalent (M1 Pro, BS=64,
fp32, fwd-only, model output).  Root cause: a defensive
`mlx::core::contiguous(...)` wrap on the return path of many GPU
backend ops, applied as a habit when the operation was already
guaranteed to produce contiguous output.  Each redundant
`contiguous()` materialises the lazy graph at that point, breaking
MLX's ability to fuse adjacent kernels and forcing a memcpy that
the next op would otherwise have folded into its own kernel
launch.

After the sweep, M1 Pro LeNet-5 forward is **+3.9 % vs raw MLX**
(essentially parity — was +57.9 %).

### Performance

- **Conv2d / ConvTranspose2d input contiguous-before-conv_general.**
  Symmetric counterpart to 3.0.3's *output* contig removal — force a
  contiguous NHWC buffer for x and W before invoking
  `mlx::core::conv_general()`.  When the kernel receives a strided
  transpose-view, MLX dispatches a slower stride-aware path; with a
  contiguous input it picks the fastest contiguous-NHWC kernel.
  Microbench (W mutates every iter, simulating training pattern):
  484 µs → 446 µs per call (**−7.8 %**).  Applied to all 5 conv-kernel
  call sites (forward + backward dx + backward dW + conv_transpose
  forward + conv_transpose backward).
- **`matmul` — drop trailing `contiguous(out)`.**  The MLX matmul
  kernel always produces a fresh contiguous buffer; the defensive
  wrap was forcing a redundant memcpy and breaking fusion with
  downstream activation / bias-add.
- **`linear` forward + backward — drop trailing `contiguous()` on
  all four outputs** (forward out, backward dx, dW, db).  The single
  biggest find of the 3.1 sweep — Lucid's Linear was **+12 to +25 %
  slower** than raw MLX Linear (fc1/fc2/fc3 in the LeNet-5 profile)
  for this exact reason.  After fix:
    * Lucid fc1 solo: 383 µs → **232 µs** (**−39 %**; now **−2.7 %
      vs raw MLX**)
    * Lucid fc2 solo: 364 µs → 234 µs (**−36 %**)
    * Lucid fc3 solo: 307 µs → 242 µs (**−21 %**)
  The fix also lets the surrounding chain fuse better — Conv2d solo
  costs dropped from 466 µs → 336 µs (conv1) and 596 µs → 385 µs
  (conv2) on the same M1 Pro measurement, even though Conv2d itself
  wasn't touched in this change — the lazy graph extends past the
  matmul/linear boundary now.
- **`softmax` / `log_softmax` (forward + backward) — drop redundant
  `contiguous()` wrap.**  Both are computed-fresh ops; the wrap was
  forcing materialisation right where loss kernels want to fuse the
  result.
- **`cross_entropy_loss` forward + backward — drop redundant
  `contiguous()` on saved softmax / valid_count / dx.**  Saved
  tensors used in autograd were being re-materialised at save time
  then re-read in the backward; both round-trips removed.
- **`variance`, `cumsum`, `cumprod`, `cummax`, `cummin` — drop
  redundant `contiguous()` wrap.**  All MLX-native reductions /
  scans that produce contiguous output naturally.

### Measurement summary (M1 Pro, BS=64, fp32)

LeNet-5 model forward (model output only, no loss):

| Build | Lucid fwd µs | MLX fwd µs | Δ vs MLX |
|---|---|---|---|
| 3.0.3 (pre-sweep) | 1537 | 973 | +57.9 % |
| 3.1.0 (this) | 770 | 741 | **+3.9 %** |

Per-layer fusion benefit (sum of solo-eval / chain-eval):
- 3.0.3: 60 % (3805 µs solo sum → 1537 µs chained)
- 3.1.0: 72 % (3456 µs solo sum → **1169** µs chained)

### Tests

All conv unit + parity tests pass (37 conv tests).  73 nn parity,
118 ops / optim / autograd parity, 19 vision-model parity (LeNet /
AlexNet / ConvNeXt / EfficientNet / DenseNet / GoogLeNet /
InceptionV3) — no numerical regression.

### Backward compatibility

No API changes.  Internal-only optimisation — every public op
signature, every Tensor method, every Module shape contract is
unchanged.  Drop-in replacement for 3.0.3.

### What got skipped (was on the 3.1 wish list, deferred to 3.2+)

- **W-NHWC sidecar cache** at the `nn.Conv2d` module level — the
  user's original 3.1 request.  Investigation revealed that the
  cache *can't* help training workloads (every `optimizer.step()`
  bumps the parameter version, invalidating any cache; cache miss
  rate = 100 % in training) and the kernel-selection benefit it
  would have provided is already captured by the
  contiguous-before-conv_general change above.  The Python-module-
  level cache would still benefit inference loops (W reused across
  many forwards without mutation) — kept on the 3.2 backlog for the
  inference-perf milestone.
- **Fused CrossEntropy** — the engine's `cross_entropy_loss` is
  already a single MLX expression chain (softmax →
  take_along_axis → log → negate → multiply → reduce); not two
  separate log_softmax + nll passes.  The 3.1 contiguous removal
  on the loss path is the actually-useful optimisation.
- **Fused Adam** — the C++ Adam step is already expressed as one
  MLX expression chain per parameter (~14 lazy ops fused into one
  or two kernel launches per param at eval time).  The 730 µs / 10
  params = 73 µs / param measured cost is at the Metal kernel-
  launch floor; cross-parameter fusion isn't possible since each
  param has a different shape.

---

## [3.0.3] — 2026-05-16

Correctness + Metal-perf pass.  Found during a real LeNet-5 / MNIST
training smoke on M4 Max Mac Studio: training accuracy was stuck at
exactly 1.56 % (= 1 / batch) every step despite loss decreasing
identically to PyTorch.  Root cause was a silent `bool.sum()` bug;
fixing it surfaced two more never-implemented integer dispatch paths
and two redundant Metal sync points that together cost ~5–37 % of
step throughput.

### Fixed

- **`bool` / `int` reductions** — `lucid._C.engine.sum` /
  `engine.prod` now auto-promote `Bool` / `I8` / `I16` / `I32` inputs
  to `I64` before reducing, matching PyTorch's `bool.sum() → int64`
  semantics.  Pre-3.0.3 behaviour was: CPU raised
  `NotImplementedError: cpu_backend::reduce: dtype not supported`,
  Metal silently returned a 0-d `bool` (acting like `any()`) — that
  was the source of the 1.56 % stuck-accuracy training bug.  Caller
  code like ``(pred == y).sum().item()`` now reports the real count
  on every supported dtype.
- **`Tensor.astype` Cartesian-product cast** — `CpuBackend::astype`
  now covers every {F16, F32, F64, I8, I16, I32, I64, Bool} ×
  {same} pair.  Previously several pairs (notably `Bool → I64`,
  `I64 → Bool`, `I16 → I64`, `F64 → I8`, `Bool → F64`) were
  `NotImplementedError`, which broke ``Tensor.long()`` /
  ``Tensor.bool()`` chains on integer / bool inputs.  F16 is handled
  via a two-step F32 bridge so the dispatch table stays simple.
- **Native I64 reduction kernel** — added to
  `CpuBackend.reduce_axes` so the promoted bool/int reduce path runs
  on integer math directly, not round-tripped through F64 (which
  would have lost precision past `2^53`).

### Changed

- **`Optimizer.step()` no longer auto-flushes Metal params.**  Every
  concrete `step()` was historically wrapped to call
  `_metal_eval_params()` after the update, forcing
  `mlx.core.eval()` on every parameter tensor.  Metal profiling
  (LeNet-5 / MNIST, M4 Max, May 2026) showed this shattered the MLX
  lazy-graph pipeline that would otherwise chain
  forward → backward → step into one submission, and cost between
  5 % and 37 % of step throughput depending on batch size.  Default
  is now lazy — the new class-level flag
  ``AUTO_EVAL_AFTER_STEP: ClassVar[bool] = False`` controls the old
  behaviour.  Set it to ``True`` per-class (or per-instance) to
  restore the synchronous flush when you need ``step()`` to act as a
  sync point.  Matches PyTorch, which never auto-eval's after
  ``step()``.
- **`Tensor.backward()` no longer pre-evals the forward graph.**
  Historical docstring claimed a `self._impl.eval()` before the
  backward pass gave a ~2× speedup; current measurement on M4 Max
  shows it's neutral-to-negative because the MLX backward kernel
  triggers the necessary evaluation on its own.  The explicit
  pre-eval was redundant.  Removed.  No correctness or autograd
  semantics change.

### Performance

- **Conv2d / ConvTranspose2d / conv backward — drop redundant
  `mlx::core::contiguous()` after the final NHWC→NCHW transpose.**
  Lucid's GPU conv path is `transpose(x, NCHW→NHWC) → transpose(W,
  NCHW→NHWC) → conv_general → add(bias) → transpose(NHWC→NCHW)` —
  the trailing `contiguous()` was a defensive copy under the
  assumption that downstream ops needed a row-major buffer.  MLX
  ops are stride-aware, so the call was forcing a memory copy that
  the next op (relu / pool / batchnorm / next conv) would normally
  fuse with its own kernel.  Removing it lets the transpose stay as
  a lazy view all the way down to the final `mx.eval()`.  Touches
  4 sites: `conv_nd_forward`, `conv_nd_backward (dx)`,
  `conv_transpose_nd_forward`, `conv_transpose_nd_backward (dx)`.
  Measured impact (M1 Pro, BS=64, fp32):
    * Conv2d microbench (single conv layer, LeNet shape):
      `transpose+conv+transpose+contig` 740 µs → `transpose+conv+transpose` 624 µs (**−15.7 %**).
    * LeNet-5 full forward: 2680 µs → 2219 µs (**−17.2 %**).
    * LeNet-5 full step (fwd + bwd + opt): 6947 µs → 6610 µs (5-run median, **−4.8 %**).
  All 20 conv unit + parity tests still pass.

### Tooling

- New profiling baseline note in obsidian:
  - 5-epoch LeNet-5 / MNIST on M4 Max Metal: 27.9 s (Lucid 3.0.2) →
    26.4 s (this release).  PyTorch MPS reference: 12.1 s.  Remaining
    ~2.2× gap is structural MLX small-op kernel-launch overhead,
    closable only by ``lucid.compile()`` (graph capture / fusion) —
    tracked separately as the 3.1 Tier-S item.

---

## [3.0.2] — 2026-05-16

Standalone-mode hotfix.  The core Lucid lifecycle — `import lucid`,
tensor construction, forward, backward, optimiser step, device
transfer, RNN pack/unpack, autograd.grad, lucid.func transforms,
register_hook — now runs without numpy installed.  NumPy is reduced
to a strict opt-in extra (`pip install lucid-dl[numpy]`) used only at
its documented bridge methods: `Tensor.numpy()`, `from_numpy`,
`from_dlpack`, and `lucid.tensor(np_array)` with an actual ndarray
input.  Also drops the BNNS scalar API + legacy CBLAS / CLAPACK
deprecations the 3.0.x line had been silencing under
`-Wno-deprecated-declarations`.

### Fixed

- **`Tensor.to(device=...)` no longer requires numpy.**  The 3.0.x
  ``_to.py`` path called ``data_as_python()`` (returns a numpy view)
  then ``TensorImpl(np.ndarray, ...)`` to round-trip across devices,
  which forced ``import numpy`` on every device transfer.  Replaced
  with a new C++ method ``TensorImpl.transfer_to_device(target,
  requires_grad)`` that runs the copy inside the engine via
  ``mlx::core::copy()`` (CPU→GPU) or ``gpu::download_gpu_to_cpu()``
  (GPU→CPU).  SharedStorage tensors still use ``transfer_storage``
  for zero-copy relabelling.
- **`lucid.tensor([list])` no longer requires numpy.**  Pure-Python
  scalars / lists / tuples now build a TensorImpl directly via
  ``struct.pack`` + ``TensorImpl.from_bytes``, with dtype inference
  matching numpy semantics (`float → F32`, `int → I64`, `bool → Bool`).
  Ragged sequences, BF16 / complex64 target dtypes, and ``ndarray``
  inputs still go through the numpy bridge (with the existing
  ``pip install lucid[numpy]`` ImportError guidance when missing).
- **`lucid.autograd.{grad, backward}`, `Tensor.register_hook`, and the
  `lucid.func.{grad, jacrev, jacfwd, hessian}` family** no longer pull
  numpy in.  Internal grad accessors switched from
  ``grad_as_python()`` (returns numpy ndarray) to the existing
  ``grad_as_impl()`` (graph-mode grad) / ``grad_to_tensor()`` (detached
  grad) pair, which produce TensorImpls directly.
- **`lucid.nn.utils.rnn.pack_padded_sequence` /
  `pad_packed_sequence`** read `lengths` / `batch_sizes` /
  `unsorted_indices` via a new module-private helper that
  `struct.unpack`s the integer tensor's raw bytes — no numpy.
- **Wheel `LC_RPATH` dual-entry layout.**  3.0.1 set
  `INSTALL_RPATH "@loader_path/../../mlx/lib"` and
  `BUILD_WITH_INSTALL_RPATH ON`, which broke editable installs
  (`pip install -e .`): the build artifact's lone RPATH pointed at a
  wheel-style site-packages layout that doesn't exist in the source
  tree.  3.0.2 lists `@loader_path/../../mlx/lib` *first* (correct for
  wheels) and ``${LUCID_MLX_LIBRARY_DIR}`` *second* (correct for
  editable installs), tried in order by dyld.

### Changed

- **macOS Accelerate modernisation.**  The 3.0.x compile options
  carried `-Wno-deprecated-declarations` to silence the BNNS scalar API
  deprecation Apple introduced in macOS 15 SDK.  That flag was
  simultaneously hiding the *separate* CBLAS / CLAPACK legacy
  Fortran-name interface deprecation Apple introduced in macOS 13.3,
  which would surface the moment we removed the BNNS workaround.
  Resolved both in one pass:
  - **BNNS scalar API**: removed the Conv2d / BatchNorm2d / LSTM fast
    paths that called `BNNSFilter*`, `BNNSLayerParameters*`, and
    `BNNSDirectApplyLSTM*`.  Conv and BatchNorm fall through to the
    existing CPU im2col / column reduction paths.  LSTM inference now
    delegates to ``CpuBackend::lstm_forward_train`` and trims the
    returned tuple to ``[out, hn, cn]`` (the proj_size > 0 branch
    already used this pattern).  Side-effect: F64 / bidirectional /
    multi-layer / no-bias LSTM inference, which previously failed the
    fast-path guards and threw ``not_implemented``, now works correctly.
  - **CBLAS / LAPACK new interface**: defined
    ``ACCELERATE_NEW_LAPACK`` globally on
    ``lucid_compile_options`` so all ``cblas_*`` and ``*_`` calls
    route to the new symbol layout, and switched ``Lapack.cpp``'s
    ``using i32 = __CLPK_integer`` to ``__LAPACK_int`` (the new
    typedef, ABI-identical on LP64 macOS).
  - With both fixed, ``-Wno-deprecated-declarations`` is dropped —
    future Accelerate deprecations now surface immediately.

### Tooling

- **Smoke step doesn't silently rebuild after host MLX strip.**
  `scripts/ci_publish.sh` detects an already-built wheel in `dist/`
  and reuses it instead of running `pip wheel .` again.  Required by
  `publish.yml`'s new flow: build → strip host MLX from runner →
  smoke against the artefact in a fresh venv (catches RPATH absolute-
  path regressions like 3.0.0's).

### Documentation

- `obsidian/api/api-cpp-tree.md` lists `TensorImpl.transfer_to_device`.
- `obsidian/api/api-python-toplevel.md` notes the `lucid.tensor()`
  numpy-free fast path.

---

## [3.0.1] — 2026-05-16

Hotfix for a dylib RPATH bug in 3.0.0 that made the wheel unusable on
fresh installs.

### Fixed

- **`engine.cpython-*-darwin.so` RPATH baking** — 3.0.0 baked the
  build machine's absolute MLX library path
  (`/Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14/site-packages/mlx/lib`)
  as the wheel's only `LC_RPATH` entry. At runtime `dyld` followed
  that absolute path verbatim, ignoring the user's venv-installed MLX
  in `site-packages/mlx/lib/`. On any machine whose framework Python
  had a different MLX version (or no MLX at all), `import lucid`
  failed with `Symbol not found: __ZN3mlx4core10as_strided...`.
  Fixed by switching `lucid/_C/CMakeLists.txt` to
  `INSTALL_RPATH "@loader_path/../../mlx/lib"` +
  `BUILD_WITH_INSTALL_RPATH ON` +
  `INSTALL_RPATH_USE_LINK_PATH OFF`, so the .so resolves libmlx
  relative to its own location inside `site-packages/lucid/_C/`.
  Works in venv and system Python equivalently.

### Tooling

- **`release-testpypi.yml` smoke hardening** — the editable install
  in the build-deps step (`pip install -e ".[test]"`) was masking
  RPATH regressions because it kept the build env's MLX 1:1 with the
  baked path. Smoke now `pip uninstall -y mlx` after the wheel is
  built, then re-installs MLX into a clean venv and imports — exactly
  what a real user sees. Any future RPATH absolute-path leak fails
  the workflow at this step.

---

## [3.0.0] — 2026-05-16

First production release. Lucid is now PyTorch-compatible across the public
surface (~100% parity in every measured module) and runs natively on Apple
Silicon via MLX (GPU) and Apple Accelerate (CPU). The C++ engine has been
fully rewritten under a new OOP architecture (IBackend / Dispatcher / OpSchema
/ kernel framework) and is the single source of truth for numerics.

**Platform support:** macOS 26 (Tahoe) or later on Apple Silicon (M1–M4),
Python 3.14. Wheels are published as `cp314-cp314-macosx_26_0_arm64`. MLX
0.31+ is bundled as a hard runtime dependency (engine.so links against
libmlx.dylib with RPATH baked in at build time).

### Added — New Modules

- **`lucid.fft`** — full 22-function module: `fft`/`ifft`/`fft2`/`ifft2`/`fftn`/`ifftn`,
  `rfft`/`irfft`/`rfft2`/`irfft2`/`rfftn`/`irfftn`, `hfft`/`ihfft`/`hfft2`/`ihfft2`/
  `hfftn`/`ihfftn`, `fftshift`/`ifftshift`/`fftfreq`/`rfftfreq`. Backward through
  `fft`/`ifft`/`rfft`/`irfft` etc. is implemented; `norm` ∈ {`'backward'`, `'ortho'`,
  `'forward'`} matches PyTorch semantics.
- **`lucid.signal.windows`** — 12 spectral windows: `bartlett`, `blackman`,
  `cosine`, `exponential`, `gaussian`, `general_cosine`, `general_hamming`,
  `hamming`, `hann`, `kaiser`, `nuttall`, `triangular`. All composite, no
  engine work.
- **`lucid.special`** — sub-package with 33 functions: `erf`/`erfc`/`erfinv`/
  `erfcx`, `i0`/`i0e`/`i1`/`i1e`, `ndtr`/`ndtri`/`log_ndtr`, `xlog1py`/`xlogy`/
  `entr`, `digamma`/`polygamma{0,1,2,3}`/`multigammaln`, `lgamma`,
  `spherical_bessel_j0`, plus Bessel J/Y/K (arbitrary order via Miller's
  algorithm), Hurwitz ζ, and orthogonal polynomials (Hermite, Legendre,
  Chebyshev, Laguerre).
- **`lucid.distributions`** — 26 distributions, 9 transforms, 10 KL-pair
  closed forms, MC fallback in `kl_divergence`. Includes `Distribution` /
  `ExponentialFamily` bases, `Independent`, `TransformedDistribution`, full
  `constraints` registry, `kl_divergence` registry. Univariate continuous:
  Normal, LogNormal, Uniform, Exponential, Laplace, Cauchy, Gamma, Chi2, Beta,
  StudentT, Pareto, Weibull, HalfNormal, HalfCauchy, FisherSnedecor.
  Univariate discrete: Bernoulli, Geometric, Categorical, OneHotCategorical,
  Poisson, Binomial, NegativeBinomial. Multivariate: Dirichlet,
  MultivariateNormal, Wishart, LKJCholesky, MixtureSameFamily,
  RelaxedBernoulli, RelaxedOneHotCategorical (Concrete).
- **`lucid.amp`** — `autocast` context manager + `GradScaler` for mixed-precision
  training (fp16 / bfloat16 forward, fp32 master).
- **`lucid.profiler`** — `profile()` context manager + `record_function`,
  CPU and GPU timing, kernel-level breakdown.
- **`lucid.metal`** — public Metal escape hatches: `run_kernel()` for custom
  Metal shaders, `shared_tensor()` / `to_shared()` / `is_shared()` for
  zero-copy CPU↔GPU `MTLResourceStorageModeShared` buffers, `is_available()`,
  `synchronize()`.
- **`lucid.einops`** — `rearrange`, `reduce`, `repeat`, `pack`, `unpack`,
  `EinopsError`. (Sub-package canonical path only — no top-level alias.)
- **`lucid.serialization`** — `save` / `load` (PyTorch-compatible
  `weights_only=True` default), `save_sharded` / `load_sharded` (multi-file
  checkpoints with `index.json`), `map_location`.
- **`lucid.func`** — functional transforms: `vmap`, `grad`, `grad_and_value`,
  `vjp`, `jvp`, `jacrev`, `jacfwd`, `hessian`, `linearize`. `vmap` Stage 2
  adds element isolation for `vmap(jacrev/jacfwd/hessian)` via the
  `_ISOLATION_ATTR` marker; explicit `strategy='auto'|'isolated'|'vectorized'`
  dispatch; `randomness='error'` enforced through a `_vmap_ctx` thread-local;
  `chunk_size` respected in isolation mode for bounded peak autograd-graph
  memory; `linear_fn` from `linearize` auto-tagged for isolation so
  `vmap(lin)` uses correct per-tangent jvp dispatch. H9-compliant
  `lucid/func/__init__.pyi` covers all 9 public transforms.
- **`lucid.models`** — model zoo with config / registry / Auto / Hub /
  pretrained-checkpoint infrastructure. See _Added — Model Zoo_ below.

### Added — Engine Surface

- **Complex dtype**: `complex64` end-to-end (`real` / `imag` / `complex` / `conj`
  engine ops on both CPU=vDSP and GPU=mlx), plus composites `angle` / `polar` /
  `view_as_real` / `view_as_complex`. C64 backend extensions for `full` / `ones` /
  `mul`.
- **DLPack interop**: `from_dlpack` / `to_dlpack` + `Tensor.__dlpack__` /
  `Tensor.__dlpack_device__` (zero-copy when device + dtype match, NumPy bridge
  fallback otherwise).
- **NumPy independence**: import / repr / serialize / grad paths are all
  NumPy-free. NumPy is now an _optional_ extra used only at the 6 documented
  bridge boundaries.
- **`Generator` + RNG state**: `seed`, `initial_seed`, `manual_seed`,
  `get_rng_state`, `set_rng_state`. Philox-4x32-10 counter-based PRNG with
  external mutex for shared use.
- **Bitwise shifts**: `bitwise_left_shift`, `bitwise_right_shift` on both CPU
  and MLX.
- **`nextafter`** (CPU-only with GPU round-trip).
- **Index ops**: `put` / `index_put` / `index_put_` (composite via `scatter` +
  flat-index reduction).
- **Sampling**: `poisson` (Knuth for λ<30, Normal-approx for λ≥30, threaded
  through Lucid Philox).
- **Histogram**: `histogram2d`, `histogramdd` composites.
- **Engine ops**: `erf`, `erfinv`, `cummax`, `cummin`, `scatter_amax/amin/prod`,
  `clip` / `clamp` with scalar bounds.

### Added — `torch.nn`, `torch.nn.functional`, `torch.linalg`, etc.

- **`nn` modules** (≥30 new classes): MaxUnpool1d/2d/3d, FractionalMaxPool2d/3d,
  ReflectionPad3d, CircularPad1d/2d/3d, ChannelShuffle, SoftMarginLoss,
  MultiLabelSoftMarginLoss, TripletMarginWithDistanceLoss, Threshold, Hardtanh,
  LogSigmoid, ConstantPad1d/2d/3d, Transformer / TransformerEncoder /
  TransformerDecoder, FusedLinear, lazy variants of Conv* / ConvTranspose* /
  BatchNorm* / InstanceNorm*, MultiheadAttention with full attention contract.
- **`nn.functional`** (≥13 new): hardtanh, logsigmoid, softsign, threshold,
  lp_pool1d/2d, max_unpool1d/2d/3d, local_response_norm, soft_margin_loss,
  multilabel_soft_margin_loss, channel_shuffle, pdist, fused_linear_relu/gelu,
  pixel_shuffle / pixel_unshuffle, multi_head_attention_forward,
  `fractional_max_pool2d` / `fractional_max_pool3d`.
- **`nn.utils`** — 100% parity: `clip_grad_norm_`, `clip_grad_value_`,
  `parameters_to_vector`, `vector_to_parameters`, `weight_norm` /
  `remove_weight_norm`, `parametrize` framework, RNN utils
  (`pack_sequence` / `pad_sequence` / `pack_padded_sequence` /
  `pad_packed_sequence`), `prune` package, `copy_parameters_and_buffers`,
  `fusion.fuse_conv_bn_eval`.
- **`nn.init`** — 100% parity (13 functions including `trunc_normal_`,
  `kaiming_*`, `xavier_*`, `orthogonal_`, `dirac_`, etc.).
- **`linalg`** — 100% parity (37 functions). New: `cholesky_ex`/`inv_ex`/
  `solve_ex` (info-flag variants), `lu` (P/L/U extraction from `lu_factor`),
  `ldl_solve` (1×1 pivot), `diagonal`. Backward implemented for `cholesky`,
  `eigh`, `svd`, `qr`, `pinv`, `matrix_power` (25 gradcheck tests pass).
- **`autograd`** — `set_detect_anomaly` / `is_anomaly_enabled`,
  `autograd.profiler` namespace, `autograd.graph.allow_mutation_on_saved_tensors`
  (engine-backed), `autograd.graph.save_on_cpu` (stub), `Tensor.register_hook` +
  `RemovableHandle`, `checkpoint`, `enable_grad` fix.
- **`utils.data`** — 100% parity: `default_convert`, `collate`, `ChainDataset`,
  `StackDataset`, `DistributedSampler`.
- **`optim`** — proper `state_dict` round-trip including LBFGS state buffers.

### Added — Tensor / Top-level Polish

- Tensor PyTorch parity APIs: `itemsize`, `stride`, `data_ptr`, `storage_offset`,
  `H`, `type()`, `get_device`, `pin_memory`, `is_cuda` (always False on Apple
  Silicon), `reshape_as`, `untyped_storage`, `expand(-1)` correctness fix.
- Tensor convenience: `lerp`, `diff`, `scatter_`, `index_*` family,
  `register_hook`, `__iter__`, `__format__`, `new_*` factories,
  `element_size`.
- Top-level composite gap closure: `randperm`, `count_nonzero`, `frexp`,
  `tril_indices` / `triu_indices` / `combinations`, `finfo` / `iinfo`,
  `flip` / `fliplr` / `flipud`, threading stubs, determinism aliases,
  `relu` / `sigmoid` top-level.

### Added — Apple Silicon Native Path

- **Memory pool** — thread-local slab allocator with 23 size classes,
  `kMaxDepth=32`, automatic free-list reuse for ≤ 4 MB allocations
  (`Allocator.cpp`).
- **MetalAllocator + SharedStorage** — `MTLResourceStorageModeShared` buffers
  exposed via `lucid.metal.shared_tensor()` / `to_shared()`. Zero memcpy when
  cross-device transfer is on a SharedStorage tensor.
- **MetalKernelRunner** — `lucid.metal.run_kernel(source, inputs, outputs,
  threadgroups)` allows arbitrary user-supplied Metal compute kernels with full
  argument marshaling and output tensor allocation.
- **FusionPass** — `nn.FusedLinear` + `F.fused_linear_relu` /
  `fused_linear_gelu`. Inference path is a fused C++ kernel; training falls back
  to standard autograd for gradient correctness.
- **BNNS fast paths** — Conv1d/2d, BatchNorm1d/2d use Apple BNNS when
  applicable; LSTM uses BNNS for inference (proj_size supported).

### Added — Model Zoo

- **Foundation** — `ModelConfig` / `PretrainedModel` / `ModelOutput` /
  `Registry` / `Auto*` / `Hub` / mixins; 30 dedicated tests, mypy --strict
  clean. `models._registry.ModelFactory` is a `Protocol` with explicit
  `__name__` + `__call__` signature; `_RegistryEntry.model_class` +
  `default_config` fast-path fields. `AutoConfig.from_pretrained` returns
  `default_config` instantly when pre-registered (avoids full instantiation);
  `load_from_pretrained_entry` validates `entry.config.model_type ==
  model.config.model_type` before downloading weights.
- **Auto-classes** for every task tag: `AutoModel`, `AutoModelForCausalLM`,
  `AutoModelForMaskedLM`, `AutoModelForSeq2SeqLM`,
  `AutoModelForSequenceClassification`, `AutoModelForTokenClassification`,
  `AutoModelForQuestionAnswering`, `AutoModelForImageClassification`,
  `AutoModelForObjectDetection`, `AutoModelForSemanticSegmentation`,
  `AutoModelForImageGeneration`.
- **Vision — image classification (~156 registered variants):** LeNet-5
  (original tanh+avg + modern relu+max), AlexNet (paper-faithful 96/256/384/
  384/256 + LRN), VGG 11/13/16/19 + BN (VGG-16 138,357,544 params paper-exact),
  GoogLeNet / Inception v1 (with auxiliary classifiers, 0.3× weighted, 13.4M
  params), ResNet 18/34/50/101/152, DenseNet 121/169/201/264 (DenseNet-121
  7,978,856 params), Inception v3/v4/Inception-ResNet, Xception, MobileNet
  v1/v2/v3/v4, EfficientNet B0–B7 (B0 5,288,548 params reference-exact),
  ResNeXt, SENet, SKNet, ResNeSt, CSPNet, ConvNeXt T/S/B/L/XL (ConvNeXt-T
  28,589,128 params), ViT B/16 B/32 L/16 L/32 H/14 (ViT-B/16 86,567,656
  params), Swin T/S/B/L (Swin-T 28,288,354 params), CoAtNet, CvT, CrossViT,
  PVT, EfficientFormer, MaxViT, InceptionNeXt, ZFNet.
- **Vision — object detection:** R-CNN (AlexNet warped crop, class-specific
  bbox regression), Fast R-CNN (VGG16 + RoI Pool 7×7 + 2-FC head; smooth-L1
  σ=1), Faster R-CNN (VGG16 + RPN + RoI Pool; smooth-L1 σ=3 RPN; 9 anchors/
  cell), Mask R-CNN (ResNet-50-FPN + RoI Align + mask FCN 14→28 deconv),
  DETR R50/R101 (ResNet + transformer encoder-decoder + Hungarian set-
  prediction; 100 queries), EfficientDet D0–D7 (EfficientNet-B0 + BiFPN
  fast-normalised weighted fusion + focal + smooth-L1), YOLO v1/v2/v3/v4 +
  tiny (custom Darknet / Darknet-19 / Darknet-53 / CSPDarknet-53; YOLOv4 uses
  Mish per paper §3.4).
- **Vision — segmentation:** FCN (dilated ResNet-50/101 stride 8 + FCN head +
  aux head 0.4 weight), U-Net 2D/3D + ResUNet 2D/3D (`dim` switches Conv2d↔
  Conv3d / bilinear↔trilinear; `block` toggles residual DoubleConv),
  Attention U-Net (additive Wx+Wg→ReLU→ψ→sigmoid gates), MaskFormer (ResNet
  18/34/50/101 + FPN pixel decoder + N mask queries + Hungarian mask-cls
  loss), Mask2Former (ResNet 18/34/50/101 _or_ Swin T/S/B/L + multi-scale
  FPN + masked cross-attention with per-layer FPN level cycling).
- **Text (39 registered variants):** Transformer (Vaswani et al., 2017) base/
  large + seq2seq + cls + token-cls heads; BERT (Devlin et al., 2019) tiny/
  mini/small/medium/base/large + MLM/SequenceCls/TokenCls/QA heads; GPT
  (Radford et al., 2018) base + LM/Cls heads; GPT-2 (Radford et al., 2019)
  small/medium/large/xlarge + LM/Cls heads; RoFormer (Su et al., 2021) base +
  MLM/SequenceCls/TokenCls heads. Shared `_utils._text` infra (causal masks,
  position ids, RoPE).
- **Generative (16 registered variants):** VAE (Kingma & Welling, 2013)
  vanilla + hierarchical Sønderby/Ladder + image-gen heads; DDPM (Ho et al.,
  2020) CIFAR-10 / LSUN-256 / ImageNet-64 + image-gen heads; NCSN/NCSNv2
  (Song & Ermon, 2019) CIFAR-10 / CelebA-64 + image-gen heads. Shared
  `_utils._generative` infra (β / σ schedule helpers, `DiffusionScheduler`
  base, `DDPMScheduler` ancestral sampler, annealed Langevin dynamics).
- **Output dataclasses:** `ObjectDetectionOutput` (with optional `proposals`
  field so `postprocess(output)` works without re-running the RPN),
  `InstanceSegmentationOutput`, `SemanticSegmentationOutput`.
- **Shared utilities (`models._utils`):** `_common` (`make_divisible`
  canonicalised across 7 model families), `_classification` (`LayerScale`,
  `DropPath` with linear schedule across the trunk), `_detection` (box ops,
  NMS, AnchorGenerator, roi_align/roi_pool, FPN, RPN, RoIHead shared modules),
  `_kuhn_munkres_rectangular` (textbook Hungarian/JV implementation shared by
  DETR / MaskFormer / Mask2Former matchers; verified against
  `scipy.optimize.linear_sum_assignment` on 100+ random matrices).
- **safetensors round-trip:** `save_safetensors` / `load_safetensors` (optional
  `pip install lucid-dl[test]` brings in `safetensors`; clear `ImportError` if
  missing). `lucid.load()` auto-detects `.safetensors` extension and delegates.
  `PretrainedModel.save_pretrained(safe_serialization=True)` saves
  `model.safetensors` instead of `weights.lucid`. 0-d tensors (BatchNorm
  `num_batches_tracked`) round-trip via a `(1,)` + metadata tag, squeezed back
  to `()` on load.

### Added — Build / Distribution

- **macOS 26 (Tahoe) build target** — `MACOSX_DEPLOYMENT_TARGET=26.0` baked
  into `setup.py` default and the publish workflow. Wheels are tagged
  `cp314-cp314-macosx_26_0_arm64`.
- **PEP 561 typed package** — `lucid/py.typed` marker shipped in the wheel so
  mypy / pyright recognise lucid as a typed package. `pyproject.toml`
  `[tool.setuptools.package-data]` extended to bundle `py.typed`, all `*.pyi`
  stubs, and registry `*.json` files.
- **Trusted-publishing pipeline** — `publish.yml` rewritten to use PyPI OIDC
  trusted publishing (no API token), `python -m build --no-isolation` to
  preserve the libmlx.dylib RPATH, version-derived-from-tag with three-way
  consistency check against `pyproject.toml` and `lucid/version.py`. Test PyPI
  staging via `release-testpypi.yml` on the same `v*` tag push.

### Changed

- **`axis` → `dim`** — engine-wide rename to match PyTorch. Old `axis` /
  `axes` kwargs accepted via explicit `__signature__` shim where the engine
  function name still uses `axis` internally.
- **Sub-package canonical paths (H8)** — `linalg` ops are accessible only via
  `lucid.linalg.*`, einops only via `lucid.einops.*`. Top-level shortcuts
  (`lucid.norm`, `lucid.cross`, `lucid.einsum`, `lucid.vander`, etc.) and
  Tensor method aliases (`tensor.norm()`, `tensor.cross()`) **removed** —
  every op now has exactly one path.
- **Strict typing (no `Any` in stubs)** — `.pyi` files have zero `Any`. All
  function annotations use `lucid._types` aliases or fall back to `object`.
  `_types_base.py` was merged into `_types.py`.
- **No string type hints** — `from __future__ import annotations` removed
  globally; `TYPE_CHECKING` block + bare names used (Python 3.14 lazy
  annotations).
- **NumPy demoted to optional** — `pip install lucid-dl` no longer requires
  NumPy. Use `pip install lucid-dl[numpy]` for `from_numpy` / `.numpy()` /
  `from_dlpack` via NumPy. Six sanctioned bridge boundaries documented in
  `CLAUDE.md` H4.
- **`state_dict` v2** — `_load_from_state_dict` matches PyTorch signature;
  `_metadata` round-trip; `_version` keys preserved; `assign=` parameter
  supported.
- **Tier-1 namespace hygiene** — `Module` / `Parameter` / `Linear` / `Adam` are
  no longer accessible under the top-level `lucid.*` namespace; they live
  under their proper sub-package (`lucid.nn.*`, `lucid.optim.*`).
- **Builtin shadowing fixed** — `from lucid import *` no longer pollutes
  `float` / `int` / `bool` / `bytes`.
- **MLX dependency pin** — `mlx>=0.29` → `mlx>=0.31`. 0.31 is the first
  release that ships the native `macosx_26_0_arm64` MLX wheel and the
  `mlx-metal` split package matching our build target.
- **`ModelConfig.from_dict`** — unknown fields now warn+ignore instead of
  raising (forward-compatible checkpoint loading).
- **`PretrainedModel.config_class`** — default changed from `ModelConfig` to
  `None`; concrete subclasses that forget to set it now get a clear
  `TypeError`.
- **`_load_from_directory`** — no longer instantiates the model twice; uses
  `model_class` fast path when registered, else one factory call.

### Fixed

- **Cholesky `upper=True` backward** — gradient was using `tril` projection
  unconditionally; now correctly switches to `triu` when `upper=True` (Murray's
  formula).
- **`Conv*(bias=False)`** — engine binding now accepts `None` for the bias
  parameter; `Module.__setattr__` shadow fix prevents the attribute from
  leaking back into `_parameters`.
- **MaxPool backward + LSTM training** — both now run fully Metal-native
  (no GPU→CPU fallback during the backward pass).
- **GPU `scatter_add`** — wired correctly to MLX `scatter_add_axis`; previously
  fell back to CPU.
- **All engineering-fixable GPU→CPU fallbacks eliminated** — only true
  data-dependent ops (e.g. `nonzero`) round-trip through CPU, by design.
- **`flip` backward** — was silently returning `None`; now properly inverted.
- **`det` backward (batched)** — GPU was reducing over wrong axes for batched
  input; broadcast fix matches reference framework.
- **0-d `reduce_axes` recursion** — fixed infinite recursion when reducing a
  scalar tensor.
- **`expand(-1)`** — `-1` now correctly preserves the existing dimension size
  (was being treated as an error).
- **`upload_cpu_to_gpu()`** — uses `mlx::core::copy(external)` to schedule a
  Metal blit into a GPU-private buffer rather than wrapping as a SharedStorage
  external array. After the first eval, the array is fully native and avoids
  the ~131 µs/op external-array bandwidth penalty.
- **H5/H7 Hard Rule violations in `lucid.func` and parity tests** — purged.
- **`lucid.func.jvp` scalar output shape** — α gradient was `(1,)` instead of
  `()` for scalar primal outputs.
- **`CosineAnnealingWarmRestarts`** — reset `T_cur` / `T_i` before computing
  LR so restart epoch returns `base_lr` (not `eta_min`).
- **`ReduceLROnPlateau`** — patience check `>=` → `>` to match reference (was
  reducing one epoch too early).
- **`OneCycleLR`** — warmup end = `total_steps*pct_start - 1` (not floor);
  `init_lr = max_lr/div_factor` regardless of optimizer LR.
- **`nn.Transformer`** — added final `LayerNorm` to encoder and decoder by
  default; was missing 4 parameters vs the reference.
- **R-CNN family — RPN anchor ordering** — `Conv2d` output `(B, A, H, W)` was
  being flattened anchor-major while `AnchorGenerator` emits spatial-major
  `(G·A, 4)`. Fixed by permuting predictions to spatial-major before flatten.
- **YOLOv3 detection head — channel-count mismatch** — `_Darknet53` returns
  `p3_raw=128ch` / `p4_raw=256ch` but the head was built for 256/512. Rewired
  to use actual backbone widths.
- **`.clamp()` is positional-only in Lucid** — replaced every `clamp(min=...)`
  / `clamp(max=...)` single-kwarg call (in `_detection.py`, YOLOv1) with
  `clamp(low, high)`.
- **`lucid.tensor([int_list])` defaults to float32** — added `.long()` to all
  index-tensor construction sites in `_detection.py` + 4 R-CNN family models.
- **Device propagation across 30+ sites in detection train / postprocess
  paths** (R-CNN, Fast/Faster/Mask R-CNN, EfficientDet): every
  `lucid.zeros(...)`, `lucid.tensor([...])`, `lucid.full(...)` in the loss
  helpers / postprocessors now derives `device=` from input tensors so the
  models work on Metal training.
- **DETR / MaskFormer / Mask2Former Hungarian matcher** — custom JV variant
  iterated over the wrong axis and returned non-optimal assignments even on
  trivial inputs (a 5×3 trivial match returned 1/2/4 instead of 0/1/2).
  Replaced with a textbook rectangular Kuhn-Munkres implementation that
  cross-checks against `scipy.optimize.linear_sum_assignment`.
- **MaskFormer pixel decoder** — `out3` / `out4` / `out5` 3×3 smoothing convs
  were declared but never applied in forward (dead parameters + silent paper-
  fidelity deviation). Every FPN level now passes through its own smoothing
  conv per paper §3.2.
- **MaskFormer / Mask2Former `_binary_mask_iou`** — vectorised; the per-pixel
  Python double-loop with `.item()` (O(H·W) device→host syncs per call) was
  replaced with `(p>0.5).float() * (g>0.5).float()` + a single `.sum().item()`.
- **Swin `rel_pos_idx`** — re-registered as a non-persistent buffer (was a raw
  attribute via `object.__setattr__`, so `.to(device=...)` left it on CPU and
  broke metal-side `rel_pos_bias[idx]`).
- **Swin `_attn_mask`** — takes `device=x.device.type` so the shifted-window
  mask is built on the same device as activations.
- **MaxViT `_MaxViTBlock`** — pad spatial dims to `window_size` multiple before
  grid/window partition to handle non-divisible resolutions (e.g. 28×28 with
  `ws=7`).
- **MaxViT docstring** — replaced "Standard PyTorch padding=1" with framework-
  neutral wording (H5).
- **Paper-faithful audit pass on the model zoo** (closes the remaining ⚠️
  deviations flagged in the Wave-3 retrospective):
  - **EfficientDet BiFPN** — removed `.item()` round-trip in fast-normalised
    weighted fusion (per-step host sync removed).
  - **CoAtNet `_rel_idx`** — registered as non-persistent buffer so
    `.to(device=...)` works.
  - **EfficientNet stochastic depth** — was applied unconditionally; now
    respects `training` flag and per-block survival-probability schedule
    (Tan & Le 2019 §3.3).
  - **R-CNN family class-specific decode** — Fast / Faster R-CNN now decode
    bbox deltas with the predicted top-class deltas (paper §3.3) instead of
    class-0 / argmax-of-bg-included.
  - **ResNeSt `is_first` flag** — first block of each stage receives the
    correct `is_first=True` to drop the redundant 1×1 down-projection.
  - **MaskFormer / Mask2Former dice loss** — corrected denominator from
    `|p|·|g|` (cosine-style) to `|p|+|g|` per Milletari 2016.
  - **YOLOv1 w/h decoding** — paper §2 / Eq.1 uses sigmoid-bounded direct
    prediction (`sigmoid(raw)·{W,H}`); was incorrectly using YOLOv2's
    `exp(raw)·{W,H}` anchor formulation. Loss term updated to MSE on
    `√w_norm`, `√h_norm`.
  - **CvT `stride_kv`** — paper Table 1 specifies stride=2 for K/V conv-
    projection in *all* three stages; was only stage 0.
  - **CrossViT classification head** — paper §3.3 averages two per-branch
    classifier logits; was concat → single FC.
  - **MobileNetV2 `last_ch`** — `last_ch = make_divisible(1280·max(1,
    width_mult))` per paper §3.4 / torchvision; was hard-coded 1280 for all
    width multipliers.
  - **DDPM `learn_sigma=True`** — now raises `NotImplementedError` (Improved-
    DDPM hybrid `L_simple + L_vlb` loss not yet implemented) instead of
    silently emitting an unusable variance head.
  - **Inception v3 auxiliary classifier** — moved from after `inception_c1`
    (35×35) to after `inception_c3` (last 17×17 = Mixed_6e) per paper §6 /
    Fig.10.
  - **SKNet `_SKAttentionGate`** — `AdaptiveAvgPool2d(1)` lifted into
    `__init__` (was instantiated each forward call).
  - **EfficientFormer LayerScale + DropPath** — added per-residual-branch γ
    (init 1e-5) and linear stochastic-depth schedule per paper §4.1 (max-rate
    0.0 / 0.1 / 0.2 for L1 / L3 / L7).

### Performance

- **GPU `relu`** — 78 % overhead removed: `zeros_like(x)` (full-tensor
  allocation) replaced with broadcast scalar `array(0.0, dtype)`. Same fix
  applied to `elu_backward` (1.0 scalar instead of `ones_like`).
- **MLX template overhead** — removed redundant `::mlx::core::contiguous()`
  calls from `mlx_unary` / `mlx_binary` / `mlx_reduce` (every op was paying
  for an extra MLX graph node it didn't need). Added `mlx_unary_contiguous()`
  variant for ops that genuinely require contiguity.
- **`eval_gpu()` single-tensor fast path** — `_C_engine.eval_gpu(impl)` skips
  the ~25 µs Python list-construction overhead of `eval_tensors([impl])`.
- **SharedStorage zero-copy CPU↔GPU** — for SharedStorage-backed tensors,
  `.to('metal')` and `.to('cpu')` are now zero memcpy (relabel via
  `transfer_storage()`).
- **`.to('metal')` for regular tensors** — single Metal blit to GPU-private
  memory (was 2 copies via Python round-trip). Subsequent ops pay no
  external-array penalty.
- **NMS** — vectorised per-row IoU: replaced O(N²) pairwise
  `box_iou(box_i, box_j)` allocations with K vectorised
  `box_iou(boxes[idx:idx+1], boxes)` rows (K = number of survivors). Sort is
  now a single device-side `argsort` instead of N `.item()` calls inside
  Python `sorted`.
- **Anchor assignment** — Faster R-CNN / Mask R-CNN / EfficientDet RPN +
  RoI losses: replaced 2·A·M nested `.item()` loops with a single
  `argmax(dim=...)` / `max(dim=...)` reduction per axis and bulk
  materialisation. ~10× fewer device→host syncs.
- **Wave-3d unit test suite (CPU + Metal)** — 62 s → 53 s end-to-end as a
  result of the NMS / anchor-assignment vectorisation.

### Removed

- **Top-level shortcuts for sub-packages** — see _Changed_ above (H8).
- **`from __future__ import annotations`** — see _Changed_ above (H7).
- **scipy dependency** — `trunc_normal_` reimplemented without scipy.
- **`torch` / `PyTorch` literals from production code** — only allowed in
  `lucid/test/_fixtures/ref_framework.py` (test infra opt-in).
- **`cuda` references** — Apple Silicon only; `metal` is the GPU device name
  throughout.

### Tooling

- **`tools/new_op.py`** — op scaffolding CLI. Generates 9 boilerplate files
  (`.h` / `.cpp` + IBackend / CpuBackend / GpuBackend stubs + binding +
  CMake entry + `__init__.py` export + `_registry.py` `OpEntry`) in ~1 second.
  Supports `--kind unary|binary|composite`, `--save-input` / `--save-output`,
  `--amp keep|promote|fp32`, `--dry-run`. Auto-runs `gen_pyi.py` after apply.
- **`tools/gen_pyi.py`** — regenerates `engine.pyi`, `tensor.pyi`, and
  `__init__.pyi` from live runtime introspection. Strict typing, zero `Any`,
  `*args`/`**kwargs` only for genuinely variadic APIs (H9). `lucid.load()`
  stub now includes the `weights_only` parameter.
- **`tools/check_doxygen.py`** / `check_stubs.py` / `check_op_api.py` /
  `check_layers.py` / `check_op_template.py` / `check_kernel_template.py` /
  `check_phase1.py` — automated CI checks.
- **`tools/changelog.py`** — Keep-a-Changelog helper (add / propose / release
  / check).
- **Git hooks** — `.githooks/{post-commit,commit-msg}` for CHANGELOG hygiene.
- **`mypy --strict` baseline** — 0 errors locked in `mypy.ini`; only
  `operator` / `index` disabled. New code must pass before commit.
- **Test infrastructure rebuild (Phases 1-11)** — full from-scratch test
  layer in `lucid/test/`. 1574 unit tests pass (61 skipped). Cross-product
  CPU+Metal fixtures, lazy reference-framework loader, parity gating, golden
  numerical checks, integration train-loops (MLP / CNN / RNN / Transformer),
  microbench / e2e / memory perf tests, CI wiring. Adds 19 nn parity tests
  (LayerNorm / RMSNorm / GroupNorm / BatchNorm / InstanceNorm / LRN /
  MultiheadAttention / TransformerEncoderLayer), 4 transformer-decoder
  parity tests, 21 `optim.lr_scheduler` parity tests across 15 schedulers,
  25 `lucid.func` parity tests, 69 model-zoo detection + segmentation tests
  (including 6 scipy-cross-checked Hungarian correctness tests).
- **C++ Google Test suite** — 108 tests. Includes `Concurrency.*` stress
  tests covering thread-local allocator hammer, `MemoryTracker` counter
  consistency, and `Generator` mutex serialization.
- **Performance baseline suite (`benchmarks/`)** — A (self-regression with
  threshold guard) + B (vs. raw MLX) for ops, transfer, and training loops.
  `run_all.py --save` records baseline; `--check --threshold 15` fails if any
  result regresses by more than 15 %.
- **Hard Rules H1–H10** — fully enforced across the codebase. Verified by
  AST scan (zero violations).
- **Release pipeline** — `publish.yml` rewritten for tag-based trusted-
  publishing (PyPI OIDC, no API token); `release-testpypi.yml` gates against
  Test PyPI on the same `v*` tag push; both use `macos-26` Apple Silicon
  runners with `python -m build --no-isolation` to preserve libmlx RPATH.

### Documentation

- **Doxygen** — 184/184 = 100.0 % coverage of the public C++ engine surface.
- **`.pyi` stubs** — `engine.pyi`, `tensor.pyi`, `__init__.pyi`,
  `func/__init__.pyi` all up to date; verified by `tools/check_stubs.py`.
- **PEP 561** — `lucid/py.typed` marker shipped so external type checkers
  (mypy / pyright) recognise lucid as a typed package.
- **Obsidian vault (`obsidian/`)** — git-ignored team knowledge base
  documenting architecture decisions, engine quirks, op contracts, debugging
  recipes, performance numbers, retros, and roadmaps. Updated in real-time
  alongside code changes per `CLAUDE.md`.

---

## [Pre-3.0]

The 3.0 release is the project's first stable, externally consumable
release. Prior commits (~1300+) span the framework's iterative development
under the working titles _alpha-0.1_ through _alpha-0.14_, the lucid-1.x and
lucid-2.x experimental lines, and the lucid-3.0 OOP rewrite. No stable APIs
were guaranteed during that period and no semver was applied; users
upgrading from a pre-3.0 working copy should expect breaking changes
across every public surface.

---

[Unreleased]: https://github.com/lucid-official/lucid/compare/v3.16.4...HEAD
[3.16.4]: https://github.com/lucid-official/lucid/releases/tag/v3.16.4
[3.16.3]: https://github.com/lucid-official/lucid/releases/tag/v3.16.3
[3.16.2]: https://github.com/lucid-official/lucid/releases/tag/v3.16.2
[3.16.1]: https://github.com/lucid-official/lucid/releases/tag/v3.16.1
[3.16.0]: https://github.com/lucid-official/lucid/releases/tag/v3.16.0
[3.15.5]: https://github.com/lucid-official/lucid/releases/tag/v3.15.5
[3.15.4]: https://github.com/ChanLumerico/lucid/releases/tag/v3.15.4
[3.15.3]: https://github.com/ChanLumerico/lucid/releases/tag/v3.15.3
[3.13.0]: https://github.com/ChanLumerico/lucid/releases/tag/v3.13.0
[3.12.0]: https://github.com/ChanLumerico/lucid/releases/tag/v3.12.0
[3.11.1]: https://github.com/ChanLumerico/lucid/releases/tag/v3.11.1
[3.11.0]: https://github.com/ChanLumerico/lucid/releases/tag/v3.11.0
[3.10.2]: https://github.com/ChanLumerico/lucid/releases/tag/v3.10.2
[3.10.1]: https://github.com/ChanLumerico/lucid/releases/tag/v3.10.1
[3.10.0]: https://github.com/ChanLumerico/lucid/releases/tag/v3.10.0
[3.9.0]: https://github.com/ChanLumerico/lucid/releases/tag/v3.9.0
[3.8.0]: https://github.com/ChanLumerico/lucid/releases/tag/v3.8.0
[3.7.1]: https://github.com/ChanLumerico/lucid/releases/tag/v3.7.1
[3.7.0]: https://github.com/ChanLumerico/lucid/releases/tag/v3.7.0
[3.5.0]: https://github.com/ChanLumerico/lucid/releases/tag/v3.5.0
[3.0.0]: https://github.com/ChanLumerico/lucid/releases/tag/v3.0.0
