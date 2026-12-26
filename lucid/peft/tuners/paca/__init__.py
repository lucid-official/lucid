r"""``lucid.peft.tuners.paca`` — PaCA: train a few input columns of the weight itself.

PaCA (Woo et al., 2025, arXiv:2503.01905 — Partial Connection Adaptation) picks ``r`` input
columns of each adapted weight and trains the change of those columns alone, with no extra
low-rank matrices: :math:`r\,d_{out}` numbers per layer, as many as the ``B`` factor of a
rank-:math:`r` LoRA pair.  The columns are chosen at random once (from ``random_seed``, or given
in ``paca_indices_pattern``) and stored in the adapter file.

Where the reference library keeps them, so ``isinstance(m, PacaLayer)`` and ``from
lucid.peft.tuners.paca import PacaConfig, Linear`` read as they do there.  One layer type for
the one module the method adapts, ``nn.Linear``.  ``PacaConfig`` and ``PacaModel`` are here and
exported from ``lucid.peft``.  Importing the package registers the method (its config under
``PeftType.PACA``, its tuner and layer), which is what makes ``get_peft_model`` and
``PeftModel.from_pretrained`` know it.
"""

from lucid.peft.tuners.paca._config import PacaConfig
from lucid.peft.tuners.paca._layer import Linear, PacaLayer
from lucid.peft.tuners.paca._model import PacaModel

__all__ = ["Linear", "PacaConfig", "PacaLayer", "PacaModel"]
