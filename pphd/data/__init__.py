from .rice import RICE
from .rrshid import RRSHID
from .satehaze1k import SateHaze1k

__all__ = ["RICE", "RRSHID", "SateHaze1k", "paired_dataset_class"]


def paired_dataset_class(kind):
    return {"rice": RICE, "rrshid": RRSHID}.get(kind.lower(), SateHaze1k)
