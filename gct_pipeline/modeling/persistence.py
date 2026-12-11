from contextlib import ExitStack
from importlib import import_module
import sys

import joblib


def load_model(path):
    with ExitStack() as stack:
        for name, package in (
            ("design", "gct_pipeline.modeling.design"),
            ("combat", "gct_pipeline.radiomics.combat"),
            ("selection", "gct_pipeline.radiomics.selection"),
        ):
            if name not in sys.modules:
                sys.modules[name] = import_module(package)
                stack.callback(sys.modules.pop, name, None)
        return joblib.load(path)
