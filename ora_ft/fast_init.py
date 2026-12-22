"""Skip the random initialization of a checkpoint's 9B parameters, which load right after (minutes per process on CPU).

Imported for its effect. Building a policy from scratch is refused rather than left uninitialized.
"""

from transformers.initialization import no_init_weights

from lerobot.policies.ora.modeling_ora import OraPolicy

_init = OraPolicy.__init__


def _fast_init(self, config, **kwargs):
    if config.pretrained_path is None:
        return _init(self, config, **kwargs)
    with no_init_weights():
        _init(self, config, **kwargs)


OraPolicy.__init__ = _fast_init
