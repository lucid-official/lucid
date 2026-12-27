"""State of the process and of the current thread that the whole library reads.

``_defaults`` holds the default dtype and device, ``_threads`` the advisory
thread counts, ``_engine_scope`` the active ``lucid.compile`` trace,
``_transform_scope`` the ``lucid.func`` transform that is running, and
``_tree_version`` the counter that moves with every change to a module tree.
"""
