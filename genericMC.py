#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: gabrieleparisi

Generic Monte Carlo calculation class
=====================================

Low-level, problem-independent building block of the *Numerical Propagation of
Uncertainty* (NPU) implemented in this repository. It owns the pseudo-random
number generator and exposes one "generator" method per probability density
function (pdf) needed by the microdosimetric uncertainty budget.

This corresponds to stages 1 and 2 of the Monte Carlo method described in the
BIPM's GUM Supplement 1 (JCGM 101:2008, clause 7):

    1. assign a pdf to every input quantity X_i;
    2. draw M random values from each pdf (one *trial* is one value drawn from
       each of the input quantities);
    3. apply the measurement function to every trial  -> see :mod:`udos_MCunc`;
    4. take mean and standard deviation of the M results
       -> see :mod:`genericMCuncertainty`.

Nothing in this module knows about microdosimetry, so it can be reused for any
other measurement model.

Array shape convention
----------------------
Every generator returns:

  * shape ``(M,)``               if the distribution parameters are scalars;
  * shape ``(M, n)``             if the distribution parameters are arrays of
                                 length ``n`` (one independent quantity per
                                 element, e.g. one per histogram bin).

i.e. **trials run along the first axis (rows)**. :mod:`udos_MCunc` transposes
these arrays so that trials end up along the columns, which is the convention
used downstream.
"""
## imports ##
import numpy as np
##########
class MCcalculation:
    """Pseudo-random draw engine for a Monte Carlo uncertainty propagation.

    Parameters
    ----------
    number_of_trials : int or float
        Number of Monte Carlo trials ``M``. A float is accepted (so that
        ``1e6`` can be passed directly) and rounded to the nearest integer.
        GUM Supplement 1 suggests ``M > 1/(1-p)`` (and, in practice, at least
        1e4 times larger than that) for a coverage probability ``p``; e.g.
        ``M = 2e5`` for a 95 % coverage interval.
    seed : int or None, optional
        Seed of the random generator. Pass an integer to obtain reproducible
        runs (strongly recommended when validating the GUM framework against
        the NPU results). ``None`` (default) lets NumPy pick a fresh entropy
        source at every run.

    Attributes
    ----------
    M : int
        Number of trials actually used.
    rg : numpy.random.Generator
        The pseudo-random number generator (PCG64 by default).
    """
    def __init__(self, number_of_trials, seed=None):
        # Accept a float (e.g. 1e6) without forcing the caller to cast it.
        self.M = number_of_trials if isinstance(number_of_trials, int) else int(np.round(number_of_trials))
        # Construct a random number generator with seed
        # np.random.default_rng is the modern NumPy API; it is preferred over
        # the legacy np.random.* functions because each instance carries its own
        # independent state (no global seed side effects).
        self.rg = np.random.default_rng(seed)
    ## End of __init__ ##
    ##########
    ## Generators ##
    def xPoisson(self, mu):
        """Draw from a Poisson distribution of expectation ``mu``.

        Used for the count yields ``N_i``: radiation counting is a Poisson
        process, hence ``u(N_i) = sqrt(N_i)`` (manuscript, table 3).

        Parameters
        ----------
        mu : float or numpy.ndarray
            Expectation value(s). If an array of length ``n`` is given, ``n``
            independent Poisson variables are drawn per trial.

        Returns
        -------
        numpy.ndarray
            Shape ``(M,)`` for a scalar ``mu``, ``(M, n)`` for an array ``mu``.
        """
        return self.rg.poisson(lam=mu, size=(self.M, mu.shape[0])) if isinstance(mu, np.ndarray) else self.rg.poisson(lam=mu, size=self.M)

    def xGaussian(self, mu, sigma):
        """Draw from a Gaussian distribution ``N(mu, sigma)``.

        Used for the linearisation coefficients ``m``, ``q``, ``mB`` and for
        the edge-calibration coefficient ``k``, whose uncertainties come from a
        fit or from a calibration certificate and are therefore Gaussian
        (manuscript, table 3).

        Parameters
        ----------
        mu, sigma : float or numpy.ndarray
            Expectation value and standard uncertainty. Both must be scalars,
            or both arrays of the same length ``n``.

        Returns
        -------
        numpy.ndarray
            Shape ``(M,)`` for scalars, ``(M, n)`` for arrays.
        """
        return self.rg.normal(loc=mu, scale=sigma, size=(self.M, mu.shape[0])) if isinstance(mu, np.ndarray) and isinstance(sigma, np.ndarray) else self.rg.normal(loc=mu, scale=sigma, size=self.M)

    def xRectangular(self, a, b):
        """Draw from a rectangular (uniform) distribution over ``[a, b]``.

        Used for the measured pulse amplitude ``a_i``, whose uncertainty is
        dominated by the digital sampling sensitivity ``dss`` (or by the bin
        width of an already-histogrammed acquisition). The caller passes the
        interval endpoints, typically ``a - dss/2`` and ``a + dss/2``, so that
        the resulting standard deviation is ``dss/(2*sqrt(3))``
        (manuscript, table 3; JCGM 100:2008, 4.3.7).

        Parameters
        ----------
        a, b : float or numpy.ndarray
            Lower and upper endpoints of the interval. Both scalars, or both
            arrays of the same length ``n``.

        Returns
        -------
        numpy.ndarray
            Shape ``(M,)`` for scalars, ``(M, n)`` for arrays.
        """
        # rg.random() draws in [0, 1); the affine map below rescales it to [a, b).
        rdraw = self.rg.random(size=(self.M, a.shape[0])) if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) else self.rg.random(size=self.M)
        return (b-a) * rdraw + a

    # Not implemented: a generator for a user-supplied pdf, which is what a
    # triangular, U-shaped or trapezoidal input quantity would need
    # (JCGM 101:2008, 6.4).
#    def xUserFun(self, )
