# Migrating from Lucid 3.17.0 to the next version

How to read an entry: what 3.17.0 did, what this version does, and what to change.

### `lucid.compile(dynamic=True)` proves a batch axis before it shares

3.17.0 used the executable of the first batch size for every other size, and some functions then answered wrongly. This version records a second size and shares only when both recorded the same computation. Same code. `save_compiled` raises `ValueError` for a dynamic executable that has answered one size only: call it with a second batch size before you save it.

### Half-precision parameters train with `float32` arithmetic on Metal

3.17.0 stepped a `float16` or `bfloat16` parameter in its own dtype on Metal, and `Adam` could give NaN. This version computes in `float32` and rounds the result once. The stored state keeps the parameter's dtype. Same code; numbers in half precision differ in their rounding.

### `nn.GRU` and `nn.RNN` on Metal refuse more writes between forward and backward

Each layer is one operation now, and its backward reads the input and the weights. Writing in place to the input of a layer with frozen weights, or to a weight when the input needs no gradient, raises `VersionMismatch`. Run the backward first, or write to a copy.

### PlaNet's loss follows the released code

The divergence is floored at `free_nats` per step before it is averaged, and `overshoot_weight` and `overshoot_reward_weight` default to 0.0 (1.0 before). To keep latent overshooting, set both weights in the config.

### Instance segmentation returns one pair per query

MaskFormer and Mask2Former returned up to 100 (class, mask) pairs per image, whatever the number of queries. They now return one pair per query, as the released processors do. A model with 100 queries gives the same number as before; one with 200 gives 200. Pass `max_detections=100` for the old cap.

### Pickled whole `Transformer` objects

A `Transformer` model that 3.17.0 pickled as an object does not load. State dicts and `save_pretrained` folders load as before.

### Tied embeddings keep the input table

Loading two different values for a tied pair (`load_state_dict`, `from_pretrained`) kept the output head's value in 3.17.0. This version keeps the input embedding's value and warns once. Files that hold the same value twice load as before, without a warning.

### `lucid.compiled_step` refuses `nn.GRU` and `nn.RNN`

3.17.0 traced their time loop, and the compiled call was 20 to 250 times slower than eager in the sizes we measured. This version raises and names `lucid.compile.make_step`, as it already does for `nn.LSTM`. `make_step` and `lucid.compile` run such a model eagerly. `save_compiled` refuses it.

### `nn.GRU` and `nn.RNN` on the CPU refuse more writes between forward and backward

The CPU has a kernel per layer now, as Metal. Writing in place to the input or a weight before the backward raises `VersionMismatch` in cases the time loop allowed. Run the backward first, or write to a copy.

### `load_state_dict(assign=True)` shares the loaded tensors

3.17.0 copied them. This version puts the tensors themselves in place, as the reference does:

- Training changes the state dict that you passed, buffers included. If a value was a view, the tensor it views changes too.
- A `Parameter` in the state dict becomes the module's own object, and its `requires_grad` takes the module's value. If it belongs to another model, that model is frozen or unfrozen with it.
- Two models that load the same state dict this way share their weights.
- Writing in place to a shared tensor between forward and backward raises: on the CPU at the write (`NotImplementedError`), on Metal in the backward (`VersionMismatch`).

For a copy of its own, pass clones: `model.load_state_dict({k: v.clone() for k, v in state.items()}, assign=True)`.

### Prefix tuning on encoder-decoders follows the reference's layer order

A new adapter gives decoder layer `j` the prefix block `2j mod L`, and `num_layers` defaults to the deeper of the two stacks. 3.17.0 gave layer `j` block `j` and used the encoder's depth. Adapter files that 3.17.0 and older versions saved keep their order and their output. A `state_dict` copied by hand into a new adapter carries no order: call `model.set_prefix_layer_order("per_layer")` after the copy.

### Prompt adapters of two layouts do not share a model

3.17.0 took a `SEQ_2_SEQ_LM` prompt adapter beside one of another task type and read it in the wrong layout. `add_adapter`, `load_adapter` and `set_adapter` now raise `ValueError`. Other task types still mix.

### Compiled code follows the values it reads from outside

3.17.0 kept the first call's value of anything a compiled function read besides its arguments: a global, a closure variable, an object's attribute, an item of a list or dict, the target inside a loss function. `lucid.compile`, `make_step`, `fused_step` and `compiled_decode_step` now compile again when such a value changes. Some calls behave differently for it:

- A wrapper compiles for at most eight sets of outside values. After that, a call with a new set runs eagerly and warns once. Pass a step counter or a changing rate as an argument, or keep it in a tensor.
- A call that both writes and reads an outside value, such as a counter, runs eagerly and warns once.
- A few reads are still not followed, for example `globals()[name]` and code on a pool's worker thread. The documentation of `lucid.compile` lists them.
