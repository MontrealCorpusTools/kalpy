"""Access to the optional pynini dependency

Modules that build FSTs import pynini and pywrapfst from here, so that a missing
pynini raises an informative error::

    from kalpy.fstext._pynini import pynini, pywrapfst
"""

_ERROR_MESSAGE = """\
This part of kalpy requires pynini, an optional dependency.

pynini publishes wheels for Linux x86_64 only, so:

  * Linux x86_64:  pip install "kalpy-kaldi[fst]"
  * anything else: conda install -c conda-forge pynini

Everything in kalpy that does not build FSTs (features, CMVN, GMM alignment and
decoding from pre-built graphs) works without it.\
"""

try:
    import pynini
    import pywrapfst
except ImportError as e:
    raise ImportError(_ERROR_MESSAGE) from e

__all__ = ["pynini", "pywrapfst"]
