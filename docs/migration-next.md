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
