# SPDX-License-Identifier: Apache-2.0

import importlib
import pkgutil

from plugins._base import MethodSamplerBase

def discover() -> dict[str, type[MethodSamplerBase]]:
    for info in pkgutil.iter_modules(__path__):
        if not info.name.startswith("_"):
            importlib.import_module(f"{__name__}.{info.name}")

    return dict(sorted(MethodSamplerBase._registry.items()))
