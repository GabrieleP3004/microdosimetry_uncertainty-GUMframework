#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: gabrieleparisi

Model with microdosimetry main class
=====================================

This module implements the *measurement model* of experimental microdosimetry,
i.e. the set of equations that turn a raw count-yield histogram into the
microdosimetric distributions and their mean values.

It is deliberately kept free of any uncertainty machinery: both uncertainty
engines shipped with this repository build on top of it.

  * ``udos_gumuf.microdosimetryGUMUF``  -> GUM uncertainty framework (LPU)
  * ``udos_MCunc.microdosimetryMCU``    -> Numerical Propagation of Uncertainty
                                           (Monte Carlo, "NPU")

Both engines inherit from :class:`fmicrodosimetry`, so the *same* equations are
used to compute the best estimate and to propagate the uncertainties. This
guarantees that the two methods are compared on a strictly identical model,
which is a requirement for the validation of the GUM framework.

Formalism (manuscript, section 2.4.1)
-----------------------------------------------------------------
Given a lineal-energy histogram made of ``M`` bins, where the i-th bin is
centred on the lineal energy ``y_i``, has width ``dy_i`` and collected ``N_i``
counts:

    rho_i = N_i / dy_i                        (density distribution)
    f_i   = rho_i / sum_j(N_j)                (frequency distribution)
    yF    = sum_i(y_i * f_i * dy_i)           (frequency-mean lineal energy)
    d_i   = (y_i / yF) * f_i                  (dose distribution)
    yD    = sum_i(y_i * d_i * dy_i)           (dose-mean lineal energy)

Note that ``f_i`` is normalised so that ``sum_i(f_i * dy_i) = 1`` and, as a
consequence, ``sum_i(d_i * dy_i) = 1`` as well.

Units
-----
The class is unit agnostic: whatever unit is used for ``y`` (typically keV/um)
is inherited by ``yF``, ``yD`` and by the abscissa of the distributions.
``f`` and ``d`` come out in the reciprocal unit (typically um/keV).
"""

import numpy as np

class fmicrodosimetry:
    """Microdosimetric quantities computed from a count-yield histogram.

    Parameters
    ----------
    y : numpy.ndarray
        Lineal energy of each bin (bin centre), shape ``(M,)``.
    N : numpy.ndarray
        Count yield of each bin, shape ``(M,)``. These are *counts*, not a
        normalised distribution; the normalisation is performed internally.
    dy : numpy.ndarray
        Width of each bin, shape ``(M,)``. Same unit as ``y``. Bins do not
        need to be uniform (logarithmic binning is fully supported).

    Attributes
    ----------
    ay, aN, ady : numpy.ndarray
        Copies of the inputs ``y``, ``N`` and ``dy``. The leading ``a`` stands
        for "array" and is used throughout the package to distinguish
        bin-by-bin arrays from scalars.
    af : numpy.ndarray
        Frequency distribution ``f(y)``, shape ``(M,)``.
    ad : numpy.ndarray
        Dose distribution ``d(y)``, shape ``(M,)``.
    aydy : numpy.ndarray
        The product ``y * d(y)``, i.e. the ordinate of the classical
        semi-logarithmic microdosimetric representation ``y*d(y)`` vs ``log(y)``.
    yF : float
        Frequency-mean lineal energy.
    yD : float
        Dose-mean lineal energy.

    Notes
    -----
    All the attributes are computed once at construction time. The class is
    therefore cheap to instantiate but *immutable in practice*: changing
    ``ay``/``aN``/``ady`` after construction does not refresh the derived
    quantities. This is intentional, because the Monte Carlo engine
    (:mod:`udos_MCunc`) creates one instance per trial and relies on the whole
    computation happening in ``__init__``.
    """
    def __init__(self, y, N, dy):
        # ---- Store the inputs -------------------------------------------------
        self.ay = y
        self.aN = N
        self.ady = dy
        #####
        # ---- Frequency distribution f(y) -------------------
        # rho is the count density; dividing by the total number of counts
        # normalises it so that sum(f * dy) = 1.
        rho = N / dy
        # The guard on sum(N) avoids a division by zero for an empty histogram
        # (which happens, for instance, for an empty Monte Carlo trial). In that
        # degenerate case f is left equal to rho, i.e. all zeros.
        self.af = rho / np.sum(N) if np.sum(N) > 0 else rho
        # ---- Mean values and dose distribution -----------
        self.yF = self.fyF(self.af)
        self.ad = self.fd(self.af, self.yF)
        self.yD = self.fyD_d(self.ad)
        # y*d(y): ordinate of the conventional microdosimetric plot.
        self.aydy = y * self.ad
        #####

    # -------------------------------------------------------------------------
    # Measurement functions.
    # They are exposed as methods (rather than being inlined) so that the
    # uncertainty engines can refer to them, and so that they can be re-used
    # with perturbed inputs when checking sensitivity coefficients numerically.
    # -------------------------------------------------------------------------
    def fyF(self, f):
        """Frequency-mean lineal energy, ``yF = sum(y * f * dy)``."""
        return np.sum(self.ay * f * self.ady)

    def fd(self, f, yF):
        """Dose distribution, ``d(y) = (y / yF) * f(y)``."""
        return (self.ay / yF) * f

    def fyD_f(self, f, yF):
        """Dose-mean lineal energy computed from ``f(y)``: ``sum(y^2 f dy)/yF``.

        Mathematically equivalent to :meth:`fyD_d`.
        Kept for convenience/cross-check; :meth:`fyD_d` is the one used in
        ``__init__``.
        """
        return np.sum(self.ay**2 * f * self.ady) / yF

    def fyD_d(self, d):
        """Dose-mean lineal energy computed from ``d(y)``: ``sum(y * d * dy)``."""
        return np.sum(self.ay * d * self.ady)
