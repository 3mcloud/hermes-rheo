hermes-rheo
===========

`hermes-rheo <https://github.com/3mcloud/hermes-rheo>`_ is a unified,
open-source Python toolkit for linear viscoelastic characterization,
analysis and modeling, developed at
`3M <https://www.3m.com/3M/en_US/company-us/about-3m/research-development/>`_
and built on the data model of `piblin <https://github.com/3mcloud/piblin>`_.
Originally developed to quickly analyze Optimally Windowed Chirp (OWCh)
experiments (`Geri et al., 2018 <https://doi.org/10.1103/PhysRevX.8.041042>`_;
`Perego et al., 2025 <https://doi.org/10.1007/s00397-025-01511-0>`_),
`hermes-rheo` has since evolved into a general toolkit.
Established methods from the literature, including automated master curve
construction, relaxation spectrum inversion, fractional constitutive model
fitting and model-free frequency-to-time conversion, are integrated and
tested within the same framework.

.. note::

   This project is under active development.  See :doc:`quickstart` to
   get started or :doc:`transforms` for the full API.

Contents
--------

.. toctree::
   :maxdepth: 2
   :caption: Introduction

   background
   readers
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   file_readers
   transforms
   lve_models
   visualization
