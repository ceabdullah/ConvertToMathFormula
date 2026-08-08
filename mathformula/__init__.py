"""Convert math — from an image or a plain-text description — into LaTeX."""

from .client import NvidiaClient, NvidiaError, AuthError, RateLimitError
from .convert import convert, OUTPUT_FORMATS

__version__ = "0.1.0"

__all__ = [
    "NvidiaClient",
    "NvidiaError",
    "AuthError",
    "RateLimitError",
    "convert",
    "OUTPUT_FORMATS",
    "__version__",
]
