"""Xcalate: exact-string greedy decoding across GPUs by escalating
small-margin decisions to a CPU reference."""

from xcalate.controller import (
    XcalateController,
    install_xcalate,
    uninstall_xcalate,
)

__all__ = ["XcalateController", "install_xcalate", "uninstall_xcalate"]
