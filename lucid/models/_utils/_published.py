"""Which models publish weights, for the message that refuses one without any."""


def _published_beside(factory_name: str) -> str:
    """A sentence naming the models of ``factory_name``'s family that do publish weights."""
    # Imported here: the registry's factories import this module.
    from lucid.models._registry import _REGISTRY, list_models
    from lucid.weights import list_pretrained

    entry = _REGISTRY.get(factory_name)
    if entry is None:
        return ""
    held = [name for name in list_models(family=entry.family) if list_pretrained(name)]
    if not held:
        return f"  No model of the ``{entry.family}`` family publishes weights."
    listed = ", ".join(f"``{name}``" for name in held)
    return f"  Weights are published for {listed} (``lucid.weights.list_pretrained``)."
