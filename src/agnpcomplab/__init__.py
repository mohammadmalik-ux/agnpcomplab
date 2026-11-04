"""AgNP-CompLab: quantitative analysis of routine nanoparticle characterization data.

Modules
-------
optics   : Ag permittivity (Johnson & Christy fit, Drude), Mie, CDA, Maxwell-Garnett, Bruggeman
sem      : resolution-independent SEM morphometry (assemblies, subunits, texture spacing)
zones    : inhibition-zone measurement with perspective correction and quality flags
synth    : synthetic images with ground truth for validation
pipeline : run a whole sample from a JSON configuration
"""
__version__ = "1.0.1"
from . import optics, sem, zones, synth, pipeline  # noqa: F401
