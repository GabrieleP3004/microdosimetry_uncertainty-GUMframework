#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: gabrieleparisi

Generic Monte Carlo uncertainty analysis
========================================

Problem-independent *summary* stage of the Numerical Propagation of Uncertainty
(NPU). :class:`MCcalculation` (in :mod:`genericMC`) draws the trials; this class
takes the resulting sample of output values and turns it into:

  * the best estimate of the output quantity (sample mean);
  * its standard uncertainty (sample standard deviation, ``ddof=1``);
  * the discrete cumulative distribution ``G(y)``;
  * a coverage interval for a requested coverage probability, either
    probabilistically symmetric or shortest.

This implements stage 4 (and the optional coverage-interval stage) of the Monte
Carlo method of GUM Supplement 1, as described in the manuscript appendix A (eqs. 18-22).

As with :mod:`genericMC`, nothing here is microdosimetry-specific.
"""
## imports ##
import numpy as np
from genericMC import MCcalculation
##########
class MCuncertainty(MCcalculation):
    """Summary statistics and coverage intervals of a Monte Carlo sample.

    Parameters
    ----------
    number_of_trials : int or float
        Number of trials ``M``; forwarded to :class:`genericMC.MCcalculation`.
    seed : int or None, optional
        Seed of the pseudo-random generator; forwarded to
        :class:`genericMC.MCcalculation`.
    verbose : int, optional
        ``0`` (default) keeps the class silent, ``> 0`` prints a short trace of
        the computation being performed.
    """
    def __init__(self, number_of_trials, seed=None, verbose=0):
        MCcalculation.__init__(self, number_of_trials, seed=seed)
        self.verbose = verbose
    ## End of __init__ ##
    ##########
    def fFinalUnc(self, final_data_trials, is_distribution=False, are_trials_along_columns=True):
        """Best estimate and standard uncertainty of the output quantity.

        Stage 4 of the Monte Carlo method: the mean of the ``M`` trial results
        is the best estimate of ``Y``, their standard deviation is the combined
        standard uncertainty ``u(y)`` (JCGM 101:2008, 7.6).

        Parameters
        ----------
        final_data_trials : numpy.ndarray
            Trial results. Either a 1-D array of ``M`` values (a scalar output
            quantity such as ``yF``), or a 2-D array when the output quantity
            is a whole distribution (e.g. ``f(y)``, one row/column per bin).
        is_distribution : bool, optional
            ``True`` when ``final_data_trials`` is 2-D, i.e. when the output
            quantity is a distribution and the statistics must be computed
            bin-by-bin. ``False`` (default) for a scalar output quantity.
        are_trials_along_columns : bool, optional
            Only used when ``is_distribution`` is ``True``. ``True`` (default)
            means the array has shape ``(n_bins, M)``; ``False`` means
            ``(M, n_bins)``.

        Returns
        -------
        outMean : float or numpy.ndarray
            Best estimate(s) of the output quantity.
        outStd : float or numpy.ndarray
            Standard uncertainty(ies). ``ddof=1`` is used, i.e. the unbiased
            (Bessel-corrected) estimator ``u^2 = sum((y_r - y)^2)/(M-1)``.
        """
        if is_distribution:
            # Reduce along the axis that holds the trials, leaving one
            # mean/std per histogram bin.
            xAxis = 1 if are_trials_along_columns else 0
            outMean = np.mean(final_data_trials, axis=xAxis)
            outStd = np.std(final_data_trials, axis=xAxis, ddof=1)
        else:
            outMean = np.mean(final_data_trials)
            outStd = np.std(final_data_trials, ddof=1)
        return outMean, outStd
    ## Build cumulative distribution ##
    def fCDF(self, data_sample):
        """Discrete cumulative distribution ``G(y)`` of a Monte Carlo sample.

        The sample is sorted in strictly increasing order and each value is
        assigned the probability ``r/M`` where ``r`` is its rank (1-based).
        This is the discrete estimate of ``P(Y <= y_q) = q/M`` of appendix A eq. 18.

        Parameters
        ----------
        data_sample : numpy.ndarray
            1-D array of ``M`` trial results.

        Returns
        -------
        numpy.ndarray
            Shape ``(M, 2)``: column 0 the sample sorted in increasing order
            (the ``y`` axis of ``G``), column 1 the corresponding cumulative
            probabilities, from ``1/M`` to ``1``. One array rather than a tuple
            so that callers can cache and pass the whole CDF around as a single
            object.

        Notes
        -----
        ``data_sample`` must be an array (a 2-D input would be flattened by
        ``np.sort`` in an unintended way).
        """
        data_sorted = np.sort(data_sample)
        PP = (np.arange(1, len(data_sample) + 1, dtype=np.float64)) / len(data_sample)
        return np.c_[data_sorted, PP]

    ## Estimate coverage interval ##
    def fCoverageInterval(self, G, coverage_p, symmetric_interval=True):
        """Coverage interval of the output quantity for a coverage probability.

        Implements the manuscript's appendix A eqs. (21-22); JCGM 101:2008, 7.7. Two flavours are available:

        * **probabilistically symmetric** (``symmetric_interval=True``): the
          endpoints are the ``(1-p)/2`` and ``(1+p)/2`` quantiles of ``G(y)``,
          so that the probability of lying below the interval equals the
          probability of lying above it (appendix A eq. 22);
        * **shortest** (``symmetric_interval=False``): among all intervals
          containing a fraction ``p`` of the trials, the narrowest one is
          returned (appendix A eq. 21). This is usually the interval of interest for an
          asymmetric output pdf.

        Parameters
        ----------
        G : numpy.ndarray
            The discrete cumulative distribution of the sample, as returned by
            :meth:`fCDF`: shape ``(M, 2)``, column 0 the sorted values and
            column 1 their cumulative probabilities. NOT the raw sample -- the
            caller sorts once (see
            :meth:`udos_MCunc.microdosimetryMCU.calculateCumulatives`) and
            passes the result in, so that asking for several coverage
            probabilities does not re-sort the trials each time.
        coverage_p : float
            Coverage probability ``p`` in ``(0, 1)``, e.g. ``0.95``.
        symmetric_interval : bool, optional
            Selects the flavour described above. Default ``True``.

        Returns
        -------
        ylow, yhigh : float
            Lower and upper endpoint of the coverage interval.

        Notes
        -----
        Eqs. 21-22 are written in terms of the RANKS ``q`` and ``h`` of the
        sorted trials, which carry a factor ``M``. Every one of those factors
        cancels, because the ranks are only ever compared against ``G_p``, which
        is itself a rank divided by the sample length. The implementation below
        therefore works directly in probabilities: ``(1-p)/2`` and ``(1+p)/2``
        for the symmetric interval, ``G_p <= 1-p`` and ``G_p + p`` for the
        shortest one.

        This matters for more than tidiness. ``self.M`` is the number of trials
        the CLASS was constructed with, which is not always the length of the
        sample passed in: :meth:`udos_MCunc.microdosimetryMCU.getPartials` calls
        this on progressively longer prefixes, and
        :class:`udos_MCunc.microdosimetryMCU_long` calls it on the whole
        multi-cycle run while ``self.M`` holds one cycle. Working in
        probabilities makes the routine manifestly correct for any sample
        length, and removes a floating-point artefact: multiplying both sides of
        the comparisons by ``M`` and dividing again rounded three times instead
        of once, which made the shortest interval depend very slightly on a
        parameter it has no business depending on.
        """
        def find_closer_leq(xArray, xValue):
            """Largest element of ``xArray`` that is <= ``xValue``.

            ``xArray`` is the cumulative probability array ``G_p``; the value
            sought is the discrete probability closest to (but not above) the
            requested quantile, per the definition of ``y_q`` in appendix A eq. 18.
            """
            xdelta = xArray - xValue
            if xdelta[xdelta<=0].shape[0]==0:
                # No trial sits below the requested quantile: M is too small to
                # resolve the tail of the distribution at this coverage
                # probability (GUM S1 suggests M > 1/(1-p)).
                print(f"WARNING! {G.shape[0]} is not enough statistics for coverage probability {coverage_p}")
                return xArray[0]
            else:
                return xArray[xdelta==np.max(xdelta[xdelta<=0])][0] # NB np.max as the closer value saught is the value closer to 0, and if negative value only are considered, this is the maximum between them
        if symmetric_interval:
            if self.verbose > 0: print("Calculating -> Symmetric coverage interval ...")
            # Ranks of the two endpoints (eq. 22): q = ((1-p)/2)*M and
            # h = q + p*M = ((1+p)/2)*M. Dividing both by M to turn them back
            # into probabilities (see the note above) leaves (1-p)/2 and
            # (1+p)/2, which is what G_p is compared against.
            Pq = find_closer_leq(G[:, 1], (1 - coverage_p) / 2)
            Ph = find_closer_leq(G[:, 1], (1 + coverage_p) / 2)
            ylow = G[:, 0][G[:, 1]==Pq][0]
            yhigh = G[:, 0][G[:, 1]==Ph][0]
        else:
            # Shortest coverage interval
            if self.verbose > 0: print("Calculating -> Shortest coverage interval ...")
            # Scan every admissible lower endpoint y_q, compute the matching
            # upper endpoint y_(q + p*M), and keep the pair with the smallest
            # width (eq. 21).
            # Only consider valid lower endpoints: y_q can be a lower endpoint
            # only if there is room for p*M trials above it, i.e. q <= (1-p)*M,
            # i.e. G_p <= 1-p once the M's are cancelled (see the note above).
            valid_q = G[:, 1] <= 1 - coverage_p
            yl_it = G[:, 0][valid_q] # Since G_y are in increasing order, and so G_p, the candidates are the first n-th elements of G_p
            yh_it = np.zeros(yl_it.shape)
            # Upper endpoint of each candidate: the rank h = q + p*M, which in
            # probability terms is simply G_p + p.
            for i, p_h in enumerate(G[:, 1][valid_q] + coverage_p):
                Ph_it = find_closer_leq(G[:, 1], p_h)
                # NB the trailing [0]: the boolean mask returns a size-1 ARRAY,
                # and NumPy >= 2 refuses to assign it into a scalar slot. The
                # symmetric branch above takes [0] for the same reason.
                yh_it[i] = G[:, 0][G[:, 1]==Ph_it][0]
            itCovInt = yh_it - yl_it
            ylow = yl_it[itCovInt==np.min(itCovInt)][0]
            yhigh = yh_it[yl_it==ylow][0]
        return ylow, yhigh
