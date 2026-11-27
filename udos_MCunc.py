#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: gabrieleparisi

Model with microdosimetry Monte Carlo uncertainty calculation
=============================================================

Numerical Propagation of Uncertainty (NPU) for experimental and simulated
microdosimetry. This is the *reference* method against which the GUM
uncertainty framework of :mod:`udos_gumuf` is validated.

The acronym NPU (rather than "Monte Carlo") is used throughout, following the
manuscript, to avoid confusion with the Monte Carlo particle
transport simulations that produce some of the input spectra.

Method
------
For each of the ``M`` trials:

  1. draw one value per input quantity from its pdf
     (:mod:`genericMC`):

     ==========================  =====================  ====================
     Input quantity              pdf                    Standard uncertainty
     ==========================  =====================  ====================
     count yield ``N_i``         Poisson                ``sqrt(N_i)``
     pulse amplitude ``a_i``     Rectangular            ``dss/(2*sqrt(3))``
     linearisation ``m, q, mB``  Gaussian               fit uncertainty
     edge calibration ``k``      Gaussian               calibration uncertainty
     ==========================  =====================  ====================

  2. rebuild the lineal energy axis from the drawn calibration/linearisation
     coefficients, using the same measurement function as the GUM framework:

       single linearisation:  ``y_i = k * (m * a_i + q)``
       double linearisation:  ``y_i = k * (m  * a_i + q)``                  for ``a_i <= aT``
                              ``y_i = k * (mB * a_i + q + (m - mB) * aT)``  for ``a_i >  aT``

  3. apply the microdosimetric measurement model
     (:class:`udos.fmicrodosimetry`) to the drawn ``(y_i, N_i)`` histogram;

then take mean and standard deviation over the ``M`` trials
(:class:`genericMCuncertainty.MCuncertainty`).

For simulated spectra (``issim=True``) there is no digital sampling and no
calibration, so the lineal energy axis is kept fixed and only the counting
statistics is propagated.

Two classes are provided:

  * :class:`microdosimetryMCU`      - all trials held in memory at once;
  * :class:`microdosimetryMCU_long` - the same calculation split into cycles,
                                      for very large ``M``.

Choosing M
----------
GUM Supplement 1 suggests ``M`` at least ``1e4`` times larger than
``1/(1-p)``: e.g. ``M = 2e5`` for a 95 % coverage interval. Use
:meth:`microdosimetryMCU.getPartials` to check *a posteriori* that the result
has stabilised, i.e. to run the adaptive procedure by hand.
"""
import numpy as np
from genericMCuncertainty import MCuncertainty
from udos import fmicrodosimetry
import sys
import pickle
##########
class microdosimetryMCU(fmicrodosimetry, MCuncertainty):
    """NPU (Monte Carlo) uncertainty propagation for a microdosimetric spectrum.

    Inherits the measurement model from :class:`udos.fmicrodosimetry` and the
    random-draw / summary machinery from
    :class:`genericMCuncertainty.MCuncertainty`.

    Parameters
    ----------
    y : numpy.ndarray
        Lineal energy of each bin (bin centres), shape ``(M_bins,)``. For
        experimental data this is the *nominal* calibrated axis; it is
        recomputed at every trial from the drawn coefficients.
    N : numpy.ndarray
        Count yield of each bin, shape ``(M_bins,)``. Must be the raw
        (non-normalised) counts, since ``sqrt(N)`` is used as its uncertainty.
    dy : numpy.ndarray
        Bin widths, shape ``(M_bins,)``.
    issim : bool
        ``True`` for a simulated spectrum (only counting statistics is
        propagated, ``y`` is held fixed); ``False`` for experimental data
        (amplitude, linearisation and calibration uncertainties are propagated
        as well).
    number_of_trials : int or float
        Number of Monte Carlo trials ``M``.
    seed : int or None, optional
        Seed of the pseudo-random generator. Set it to obtain reproducible runs.
    lin_method : {'single', 'double', 'quadratic'}, optional
        Model mapping pulse amplitude to lineal energy, which selects the
        driver bound to :attr:`runMC`: ``'single'`` and ``'double'`` give
        :meth:`runMC_withLin`, ``'quadratic'`` gives :meth:`runMC_withQuad`.
        Anything else falls back to ``'single'`` with a printed warning. Only
        consulted when ``issim=False`` -- a simulated spectrum has no
        calibration, so leave it at the default (``'quadratic'`` would bind a
        driver whose arguments are all required and which has no ``issim``
        branch).

    Attributes set by :meth:`runMC_withLin` / :meth:`runMC_withQuad`
    ---------------------------------------------------------------
    af, uf : numpy.ndarray
        Mean and standard uncertainty of the frequency distribution ``f(y)``.
        NOTE: these *overwrite* the deterministic values computed by
        :class:`udos.fmicrodosimetry` at construction time.
    ad, ud : numpy.ndarray
        Mean and standard uncertainty of the dose distribution ``d(y)``.
    aydy, uydy : numpy.ndarray
        Mean and standard uncertainty of ``y*d(y)``.
    yF, uyF : float
        Mean and standard uncertainty of the frequency-mean lineal energy.
    yD, uyD : float
        Mean and standard uncertainty of the dose-mean lineal energy.
    yFD : numpy.ndarray
        Shape ``(M, 2)``; column 0 holds the ``M`` individual ``yF`` trial
        results, column 1 the ``yD`` ones. This is the numerical
        representation of the output pdf, and what :meth:`getCoverageInterval`
        and :meth:`getPartials` work on. One ``(M, 2)`` array rather than two
        ``(M,)`` ones so that nothing has to build a combined copy later.
    GyF, GyD : numpy.ndarray
        Shape ``(M, 2)`` each: the discrete cumulative distributions of the
        ``yF`` and ``yD`` samples, column 0 the sorted values and column 1
        their cumulative probabilities. Built on demand by
        :meth:`calculateCumulatives` and then reused, since the sort is the
        expensive part and the result does not depend on the coverage
        probability.

    Examples
    --------
    >>> mcu = microdosimetryMCU(y, N, dy, issim=False, number_of_trials=2e5,
    ...                         seed=12345, lin_method='single')
    >>> mcu.runMC(a=a, m=m, q=q, k=k, dss=dss, um=um, uq=uq, uk=uk)
    >>> mcu.yF, mcu.uyF
    >>> yFlow, yFhigh, yDlow, yDhigh = mcu.getCoverageInterval(0.95)
    """
    def __init__(self, y, N, dy, issim, number_of_trials, seed=None, lin_method='single'):
        fmicrodosimetry.__init__(self, y, N, dy)
        MCuncertainty.__init__(self, number_of_trials, seed=seed)
        # Logarithmically spaced checkpoints (10 per decade, from 100 trials up
        # to M) used by getPartials() to follow the convergence of the result
        # as a function of the number of trials.
        self.xpartials = np.floor(10**(np.arange(2, np.log10(number_of_trials), step=1/10)))
        self.xpartials = np.append(self.xpartials, number_of_trials)
        self.issim = issim
        ## uN MC calculation
        # Storing a bound method makes the object point at itself, so a
        # finished run is held until the cyclic collector gets to it; see the
        # README on the reference cycle. The same applies to
        # microdosimetryMCU_long below and to microdosimetryGUMUF.
        #
        # runMC is bound to the appropriate driver: runMC_withLin for the one-
        # and two-branch linearisations, runMC_withQuad for the quadratic
        # calibration. `issim` short-circuits the test because a simulated
        # spectrum has no calibration to propagate, and runMC_withLin is the
        # only driver with an issim branch (and with all-optional arguments).
        # The else branch makes the fallback to 'single' explicit.
        if issim or lin_method == 'single' or lin_method == 'double':
            self.runMC = self.runMC_withLin
            self.linMethod = lin_method
        elif lin_method == 'quadratic':
            self.runMC = self.runMC_withQuad
            self.linMethod = lin_method
        else:
            print(f"Error:Linearisation method '{lin_method}' has not been implemented yet. Conventional linearisation is used instead.")
            self.runMC = self.runMC_withLin
            self.linMethod = lin_method
        # Pre-allocated storage for the per-trial mean lineal energies.
        self.yFD = np.zeros((self.M, 2)) # Column 0 -> yF trials, column 1 -> yD trials
    ##########
    def runMC_withLin(self, a=None, m=None, q=None, k=None, mB=None, aT=None,
                                dss=None, um=None, uq=None, uk=None, umB=None,
                                mcl=None, umcl=None,
                                printProg=True):
        """Run the ``M`` Monte Carlo trials and summarise them.

        Parameters
        ----------
        a : numpy.ndarray
            Measured pulse amplitude of each bin (the abscissa *before*
            linearisation and calibration), shape ``(M_bins,)``. Ignored when
            ``issim=True``.
        m, q : float
            Linearisation coefficients (slope and intercept). With
            ``lin_method='double'``, ``m`` is the slope of the first branch
            (``m_A`` in the manuscript).
        k : float
            Edge-calibration coefficient (converts the linearised amplitude
            into lineal energy).
        mB : float, optional
            Slope of the second branch of the double linearisation (``m2`` in
            the manuscript). Required only when ``lin_method='double'``.
        aT : float, optional
            Transition amplitude between the two branches of the double
            linearisation (``a_T`` in the manuscript). Required only when
            ``lin_method='double'``.
        dss : float
            Digital sampling sensitivity: full width of the rectangular pdf of
            ``a``. The trials are drawn uniformly in ``[a - dss/2, a + dss/2]``,
            i.e. ``u(a) = dss/(2*sqrt(3))``.
        um, uq, uk, umB : float
            Standard uncertainties of ``m``, ``q``, ``k`` and ``mB``
            (Gaussian pdfs).
        mcl, umcl : float, optional
            Mean chord/path length (``lbar`` in the manuscript) and its
            standard uncertainty. **Both** must be given for the quantity to
            enter the model; the trials are then drawn from a RECTANGULAR pdf
            of half-width ``umcl*sqrt(3)`` centred on ``mcl``, so that its
            standard deviation is ``umcl``, and the measurement function is
            divided by the draw.

            Pass them only when the calibration was carried out in DEPOSITED
            ENERGY, so that the conversion ``y = eps/lbar`` is still to be made
            here. When the detector was calibrated directly in LINEAL ENERGY --
            the more common case -- ``u(lbar)`` is already folded into ``u(k)``
            and passing it again would count it twice: leave both at ``None``
            (the default). With both unset, the measurement function and every
            result are exactly what they were before this quantity existed.

            Note that this is one more place where the NPU is strictly more
            general than the GUM framework: the division by a sampled ``mcl``
            is non-linear in that quantity, so the two agree only to first
            order in ``umcl/mcl``.
        printProg : bool, optional
            ``True`` (default) draws a progress bar on stdout. Set to ``False``
            when this method is called in a loop (as
            :class:`microdosimetryMCU_long` does).

        Returns
        -------
        None
            Results are stored as attributes (see the class docstring).
        """
        ## Draw M trials for each quantity - Trials along columns
        # Counting statistics: one Poisson draw per bin per trial. The
        # generator returns (M, M_bins); transposing puts trials along columns,
        # which is the convention used from here on.
        Nr = self.xPoisson(self.aN).transpose()
        if self.issim:
            # Simulated spectra need no digital sampling and no calibration, so
            # the lineal energy axis carries no uncertainty and stays fixed.
            yr = self.ay
        else:
            # Pulse amplitude: rectangular pdf of full width dss around a.
            ar = self.xRectangular(a-dss/2, a+dss/2).transpose()
            # Linearisation and calibration coefficients: Gaussian pdfs. These
            # are scalars, so one value per trial is drawn (shape (M,)) and
            # NumPy broadcasting applies it to every bin -- which is exactly
            # what is wanted, since all bins share the same coefficients (this
            # is the correlation that forbids treating the y_i as independent
            # input quantities; see the manuscript, section 2.4.2).
            mr = self.xGaussian(m, um)
            qr = self.xGaussian(q,uq)
            kr = self.xGaussian(k,uk)
            if mcl is not None and umcl is not None:
                # Mean chord/path length (lbar): rectangular pdf whose STANDARD
                # DEVIATION is umcl. A rectangle of half-width h has sd
                # h/sqrt(3), so the half-width that gives sd = umcl is
                # h = umcl*sqrt(3) -- the inverse of the dss convention used
                # for `a` above, where the FULL WIDTH is the input.
                # Both mcl and umcl are required: with either missing the
                # quantity is left out of the model entirely, which is the
                # case where u(lbar) is already inside u(k). See the docstring.
                halfwidth = umcl * np.sqrt(3)
                mclr = self.xRectangular(mcl - halfwidth, mcl + halfwidth)
            else:
                mclr = None
            if self.linMethod == 'double':
                mBr = self.xGaussian(mB, umB)
                # Double-linearisation measurement function (manuscript, table 6).
                # The second branch is written so that the two branches join
                # continuously at a = aT.
                # NB: the branch is selected on the *drawn* amplitude ar, so a
                # bin sitting close to the transition can switch branch from
                # trial to trial -- this is precisely the kind of non-linearity
                # that the NPU handles and the LPU cannot.
                # Dividing by 1.0 when mclr is None leaves the trials
                # bit-for-bit as they were before mcl existed.
                yr = kr * ((mr * ar +qr) * (ar <= aT) +
                                (mBr * ar + qr + (mr - mBr) * aT) * (ar > aT)) \
                                / (1.0 if mclr is None else mclr)
            else:
                # Single-linearisation measurement function (manuscript,
                # table 5).
                # Dividing by 1.0 when mclr is None leaves the trials
                # bit-for-bit as they were before mcl existed.
                yr = kr * (mr * ar + qr) / (1.0 if mclr is None else mclr)
        # Per-trial output distributions; trials along columns.
        fr = np.zeros((self.ay.shape[0], self.M)) # Trials along columns
        dr = np.zeros((self.ay.shape[0], self.M)) # Trials along columns
        ydyr = np.zeros((self.ay.shape[0], self.M)) # Trials along columns
        lbar = 50   # progress bar width, in characters
        hbar = -1   # state of the trailing "half" character of the bar
        for im in range(self.M):
            if printProg:
                # Create a loading bar
                p = im/self.M
                pbar = int(np.ceil(p * lbar))
                new_hbar = 0 if pbar - p*lbar < 0.5 else 1
                if new_hbar != hbar:
                    # Only redraw when the bar actually changes, otherwise the
                    # I/O dominates the run time.
                    hbar = new_hbar
                    sys.stdout.write("MC Uncertainty calculation | running trial %i/%i [%s%s%s]\r" % (im, self.M, "="*(pbar-hbar), "-"*hbar, " "*(lbar-pbar)))
                    sys.stdout.flush()
                #
            # Lineal energy axis of this trial (constant for simulations).
            yim = yr[:,im] if len(yr.shape)==2 else yr
            # Apply the microdosimetric measurement model to this trial. Note
            # that dy is NOT perturbed: bin widths are defined by the analysis,
            # not measured, so they are not input quantities (manuscript, section 2.4.2).
            mdim = fmicrodosimetry(yim, Nr[:,im], self.ady)
            fr[:,im] = mdim.af
            dr[:,im] = mdim.ad
            ydyr[:,im] = mdim.aydy
            self.yFD[im, 0] = mdim.yF
            self.yFD[im, 1] = mdim.yD
        if printProg:
            sys.stdout.write("\033[K")   # clear the progress-bar line
            print("MC Uncertainty calculation completed!")
        # Stage 4: mean and standard deviation over the trials. This overwrites
        # the deterministic af/ad/aydy/yF/yD inherited from fmicrodosimetry with
        # the Monte Carlo best estimates.
        self.af, self.uf = self.fFinalUnc(fr, is_distribution=True, are_trials_along_columns=True)
        self.ad, self.ud = self.fFinalUnc(dr, is_distribution=True, are_trials_along_columns=True)
        self.aydy, self.uydy = self.fFinalUnc(ydyr, is_distribution=True, are_trials_along_columns=True)
        self.yF, self.uyF = self.fFinalUnc(self.yFD[:, 0], is_distribution=False)
        self.yD, self.uyD = self.fFinalUnc(self.yFD[:, 1], is_distribution=False)
        return

    def runMC_withQuad(self, a, k0, k1, k2,
                                dss, uk0, uk1, uk2,
                                printProg=True):
        """Run the ``M`` trials for a **quadratic calibration**, and summarise them.

        Measurement function ``y_i = k0 + k1*a_i + k2*a_i**2``: a single
        second-order polynomial maps amplitude to lineal energy, in place of a
        linearisation followed by the edge calibration ``k``. Bound to
        :attr:`runMC` when the class is built with ``lin_method='quadratic'``.

        Unlike :meth:`runMC_withLin` this driver has no ``issim`` branch -- a
        simulated spectrum has no calibration to propagate, so the combination
        ``issim=True, lin_method='quadratic'`` is not meaningful and every
        argument below is required.

        Parameters
        ----------
        a : numpy.ndarray
            Measured pulse amplitude of each bin (the abscissa *before*
            calibration), shape ``(M_bins,)``.
        k0, k1, k2 : float
            Calibration coefficients (quadratic calibration: ``y = k0 + k1*a + k2*a^2``).
        dss : float
            Digital sampling sensitivity: full width of the rectangular pdf of
            ``a``. The trials are drawn uniformly in ``[a - dss/2, a + dss/2]``,
            i.e. ``u(a) = dss/(2*sqrt(3))``.
        uk0, uk1, uk2 : float
            Standard uncertainties of ``k0``, ``k1``, ``k2``
            (Gaussian pdfs).
        printProg : bool, optional
            ``True`` (default) draws a progress bar on stdout. Set to ``False``
            when this method is called in a loop (as
            :class:`microdosimetryMCU_long` does).

        Returns
        -------
        None
            Results are stored as attributes (see the class docstring).
        """
        ## Draw M trials for each quantity - Trials along columns
        # Counting statistics: one Poisson draw per bin per trial. The
        # generator returns (M, M_bins); transposing puts trials along columns,
        # which is the convention used from here on.
        Nr = self.xPoisson(self.aN).transpose()
        # Nr = np.zeros((self.aN.shape[0], self.M))
        # for i in range(self.aN.shape[0]):
        #     Nr[i,:] = self.xPoisson(self.aN[i])
        # Pulse amplitude: rectangular pdf of full width dss around a.
        ar = self.xRectangular(a-dss/2, a+dss/2).transpose()
        # Calibration coefficients: Gaussian pdfs. These
        # are scalars, so one value per trial is drawn (shape (M,)) and
        # NumPy broadcasting applies it to every bin -- which is exactly
        # what is wanted, since all bins share the same coefficients (this
        # is the correlation that forbids treating the y_i as independent
        # input quantities; see the manuscript, section 2.4.2).
        k0r = self.xGaussian(k0, uk0)
        k1r = self.xGaussian(k1, uk1)
        k2r = self.xGaussian(k2, uk2)
        yr = k0r + k1r * ar + k2r * np.power(ar, 2)
        # Per-trial output distributions; trials along columns.
        fr = np.zeros((self.ay.shape[0], self.M)) # Trials along columns
        dr = np.zeros((self.ay.shape[0], self.M)) # Trials along columns
        ydyr = np.zeros((self.ay.shape[0], self.M)) # Trials along columns
        lbar = 50   # progress bar width, in characters
        hbar = -1   # state of the trailing "half" character of the bar
        for im in range(self.M):
            if printProg:
                # Create a loading bar
                p = im/self.M
                pbar = int(np.ceil(p * lbar))
                new_hbar = 0 if pbar - p*lbar < 0.5 else 1
                if new_hbar != hbar:
                    # Only redraw when the bar actually changes, otherwise the
                    # I/O dominates the run time.
                    hbar = new_hbar
                    sys.stdout.write("MC Uncertainty calculation | running trial %i/%i [%s%s%s]\r" % (im, self.M, "="*(pbar-hbar), "-"*hbar, " "*(lbar-pbar)))
                    sys.stdout.flush()
                #
            # Lineal energy axis of this trial (constant for simulations).
            yim = yr[:,im] if len(yr.shape)==2 else yr
            # Apply the microdosimetric measurement model to this trial. Note
            # that dy is NOT perturbed: bin widths are defined by the analysis,
            # not measured, so they are not input quantities (manuscript, section 2.4.2).
            mdim = fmicrodosimetry(yim, Nr[:,im], self.ady)
            fr[:,im] = mdim.af
            dr[:,im] = mdim.ad
            ydyr[:,im] = mdim.aydy
            self.yFD[im, 0] = mdim.yF
            self.yFD[im, 1] = mdim.yD
        if printProg:
            sys.stdout.write("\033[K")   # clear the progress-bar line
            print("MC Uncertainty calculation completed!")
        # Stage 4: mean and standard deviation over the trials. This overwrites
        # the deterministic af/ad/aydy/yF/yD inherited from fmicrodosimetry with
        # the Monte Carlo best estimates.
        self.af, self.uf = self.fFinalUnc(fr, is_distribution=True, are_trials_along_columns=True)
        self.ad, self.ud = self.fFinalUnc(dr, is_distribution=True, are_trials_along_columns=True)
        self.aydy, self.uydy = self.fFinalUnc(ydyr, is_distribution=True, are_trials_along_columns=True)
        self.yF, self.uyF = self.fFinalUnc(self.yFD[:, 0], is_distribution=False)
        self.yD, self.uyD = self.fFinalUnc(self.yFD[:, 1], is_distribution=False)
        return

    def calculateCumulatives(self):
        """Build and cache the discrete cumulative distributions of yF and yD.

        Sorting the trials is the expensive part of a coverage interval, and
        the result does not depend on the coverage probability. Computing both
        CDFs once and keeping them means a ``p='all'`` validation sorts each
        sample once instead of six times -- 2 sorts per data set rather than
        12, which at ``M = 2e8`` is the difference between 3 and 18 GiB of
        sorting.

        Returns
        -------
        None
            Sets :attr:`GyF` and :attr:`GyD`, each ``(M, 2)``: column 0 the
            sorted values, column 1 their cumulative probabilities.

        Notes
        -----
        Call it again after changing ``yFD``; the cache is not invalidated
        automatically. :meth:`getCoverageInterval` builds it on first use.
        """
        self.GyF  = self.fCDF(self.yFD[:,0])
        self.GyD  = self.fCDF(self.yFD[:,1])
        return

    def getCoverageInterval(self, coverage_p, symmetric_interval=True):
        """Coverage interval of ``yF`` and ``yD`` for a coverage probability.

        These endpoints are what the GUM framework has to be validated against:
        the framework is validated when ``|y - U_p(y) - y_low|`` and
        ``|y + U_p(y) - y_high|`` are both smaller than the numerical tolerance
        (manuscript, section 2.3; JCGM 101:2008, 8).

        Parameters
        ----------
        coverage_p : float
            Coverage probability ``p``, e.g. ``0.95``.
        symmetric_interval : bool, optional
            ``True`` (default) returns the probabilistically symmetric
            interval, ``False`` the shortest one. Forwarded to
            :meth:`genericMCuncertainty.MCuncertainty.fCoverageInterval`; see
            manuscript for the difference (manuscript, appendix A). The shortest
            interval is the one to use for a visibly asymmetric output pdf.

        Returns
        -------
        yFlow, yFhigh, yDlow, yDhigh : float
            Endpoints of the coverage intervals of ``yF`` and ``yD``. All zeros
            are returned (with a message) if :meth:`runMC` has not been called
            yet.
        """
        if np.sum(self.yFD[:,0]) == 0 or np.sum(self.yFD[:,1]) == 0:
            print("Error: the MC analysis has not been carried out yet. Coverage Interval cannot be calculated.")
            return 0, 0, 0, 0
        # The CDFs are sample properties, not functions of the coverage
        # probability, so they are built once here and reused by every later
        # call -- which is what makes a p='all' validation sort each sample
        # once rather than six times. NB they must be PER QUANTITY: a single
        # shared cache would hand the yF distribution back for yD.
        if not hasattr(self, 'GyF') or not hasattr(self, 'GyD'):
            self.calculateCumulatives()
        yFlow, yFhigh = self.fCoverageInterval(self.GyF, coverage_p,
                                               symmetric_interval=symmetric_interval)
        yDlow, yDhigh = self.fCoverageInterval(self.GyD, coverage_p,
                                               symmetric_interval=symmetric_interval)
        return yFlow, yFhigh, yDlow, yDhigh

    def getPartials(self, coverage_p, symmetric_interval=True):
        """Convergence study: result vs. number of trials (adaptive MC by hand).

        Recomputes best estimate, standard uncertainty and coverage interval of
        ``yF`` and ``yD`` using only the first ``xp`` trials, for each ``xp`` in
        :attr:`xpartials` (10 logarithmically spaced checkpoints per decade).
        Plotting the outputs against :attr:`xpartials` shows whether ``M`` was
        large enough for the result to have stabilised.

        Parameters
        ----------
        coverage_p : float
            Coverage probability used for the partial coverage intervals.
        symmetric_interval : bool, optional
            Forwarded to :meth:`getCoverageInterval`; ``True`` (default) for the
            probabilistically symmetric interval, ``False`` for the shortest.

            NB a checkpoint can only resolve a coverage probability ``p`` once
            it holds at least ``1/((1-p)/2)`` trials for the symmetric interval
            (``1/(1-p)`` for the shortest one) -- 667 trials at ``p = 0.997``,
            for instance. Below that, ``fCoverageInterval`` prints a warning and
            falls back to the extreme sorted value, so the first checkpoints are
            placeholders rather than estimates. Filter them out before plotting
            a convergence curve.

        Returns
        -------
        par_yf, par_uyf, par_yfL, par_yfH : numpy.ndarray
            Best estimate, standard uncertainty and coverage-interval endpoints
            of ``yF`` at each checkpoint.
        par_yd, par_uyd, par_ydL, par_ydH : numpy.ndarray
            Same for ``yD``.

        Notes
        -----
        The trials are used in the order in which they were drawn, so the
        partial samples are nested and genuinely represent "the same run,
        stopped earlier".
        """
        if np.sum(self.yFD[:,0]) == 0 or np.sum(self.yFD[:,1]) == 0:
            print("Error: the MC analysis has not been carried out yet. Coverage Interval cannot be calculated.")
            return 0, 0, 0, 0
        par_yf = np.zeros(self.xpartials.shape[0])
        par_uyf = np.zeros(self.xpartials.shape[0])
        par_yfL = np.zeros(self.xpartials.shape[0])
        par_yfH = np.zeros(self.xpartials.shape[0])
        par_yd = np.zeros(self.xpartials.shape[0])
        par_uyd = np.zeros(self.xpartials.shape[0])
        par_ydL = np.zeros(self.xpartials.shape[0])
        par_ydH = np.zeros(self.xpartials.shape[0])
        for ip, xp in enumerate(self.xpartials):
            par_yf[ip], par_uyf[ip] = self.fFinalUnc(self.yFD[:int(xp),0], is_distribution=False)
            par_yd[ip], par_uyd[ip] = self.fFinalUnc(self.yFD[:int(xp),1], is_distribution=False)
            # A checkpoint can only resolve a coverage interval once it holds
            # enough trials for the requested quantile to exist in the sorted
            # sample. The threshold differs between the two flavours:
            #   symmetric -> the lower endpoint is the (1-p)/2 quantile, so the
            #                smallest available probability 1/M must satisfy
            #                1/M <= (1-p)/2, i.e. M >= 2/(1-p)  (741 at p=0.9973);
            #   shortest  -> only needs one admissible lower endpoint, i.e.
            #                1/M <= 1-p, i.e. M >= 1/(1-p)      (371 at p=0.9973).
            # Below the threshold fCoverageInterval warns and falls back to the
            # extreme sorted value, so those points would be placeholders rather
            # than estimates. NaN marks them as missing: it suppresses the warning
            # and leaves a gap in the convergence plot instead of a spurious value.
            n_min = (2.0 if symmetric_interval else 1.0) / (1 - coverage_p)
            if xp < n_min:
                for x_par in (par_yfL, par_yfH, par_ydL, par_ydH):
                    x_par[ip] = np.nan
            else:
                # fCoverageInterval works in probabilities, not in ranks, so it
                # takes its sample length from the array it is handed. These partial
                # coverage intervals are therefore exact for their own prefix, not
                # merely indicative.
                # Each checkpoint needs its OWN cumulative distribution: it is
                # a different prefix of the sample, so the cached GyF/GyD built
                # by calculateCumulatives (which describe the whole run) do not
                # apply. That makes this loop inherently O(n log n) per
                # checkpoint -- the cost of the convergence study, and the
                # reason it is a separate call rather than part of
                # getCoverageInterval.
                par_GyF = self.fCDF(self.yFD[:int(xp),0])
                par_GyD = self.fCDF(self.yFD[:int(xp),1])
                par_yfL[ip], par_yfH[ip] = self.fCoverageInterval(par_GyF, coverage_p,
                                                                symmetric_interval=symmetric_interval)
                par_ydL[ip], par_ydH[ip] = self.fCoverageInterval(par_GyD, coverage_p,
                                                                symmetric_interval=symmetric_interval)
        return par_yf, par_uyf, par_yfL, par_yfH, par_yd, par_uyd, par_ydL, par_ydH
    ## TO BE IMPLEMENTED flag function
    def TBI(self, tt):
        """Placeholder marker: prints that feature ``tt`` is not implemented."""
        print("%s - TO BE IMPLEMENTED" % tt)
        return
    ##########
    ## Define save and load methods
    def saveMCU(self, path, save_csv=False):
        """Save the run to disk, so it can be validated and re-analysed later.

        The NPU is the expensive half of the GUM/NPU comparison, so a converged
        run is worth keeping: reloading it lets the tolerance, the coverage
        probability and the plots be revisited without redrawing the trials,
        and keeps every published number referring to one fixed sample.

        Parameters
        ----------
        path : str
            Destination path **without** extension; ``.pkl`` or ``.csv`` is
            appended according to ``save_csv``.
        save_csv : bool, optional
            ``False`` (default) pickles the whole object, which preserves the
            inputs, the distributions and every attribute, and is what
            :meth:`loadMCU_class` reads back. ``True`` writes only the ``yF``
            and ``yD`` trial samples as a two-column CSV, which is portable and
            much smaller but keeps nothing else; :meth:`loadMCU_run` reads it.

        Returns
        -------
        None

        Notes
        -----
        A pickle is only loadable by a compatible version of this package, and
        unpickling executes code -- do not load one from an untrusted source.
        Prefer ``save_csv=True`` for archiving or sharing.
        """
        if save_csv:
            np.savetxt(path + ".csv", self.yFD, delimiter=",", header=f"number of trials={self.yFD.shape[0]}\nyF,yD")
            return
        with open(path + ".pkl", "wb") as f:
            pickle.dump(self, f)
        return
    def loadMCU_run(self, path):
        """Read back the ``yF``/``yD`` trial samples of a CSV saved with ``save_csv=True``.

        Populates ``yFD`` (column 0 = ``yF``, column 1 = ``yD``) and
        ``ntrials_total`` on the existing instance, which is enough for
        :meth:`getCoverageInterval` and :meth:`getPartials`. The inputs and the
        per-bin distributions are **not** restored -- use
        :meth:`loadMCU_class` if those are needed.

        Parameters
        ----------
        path : str
            Path of the saved run, without the ``.csv`` extension.

        Returns
        -------
        None
        """
        with open(path + ".csv", "r") as f:
            self.ntrials_total = int(f.readline().split("=")[1])
        self.yFD = np.loadtxt(path + ".csv", delimiter=",")
        return
    @classmethod
    def loadMCU_class(cls, path):
        """Rebuild a complete instance from a pickle saved with ``save_csv=False``.

        Returns the object exactly as it was after ``runMC``, so the reloaded
        run is bit-for-bit the one that was saved.

        Parameters
        ----------
        path : str
            Path of the saved run, without the ``.pkl`` extension.

        Returns
        -------
        microdosimetryMCU
            The restored instance.

        Raises
        ------
        TypeError
            If the pickle does not hold an instance of this class.

        Notes
        -----
        Unpickling executes code: only load files you produced yourself.
        """
        with open(path + ".pkl", "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"{path}.pkl does not contain an microdosimetryMCU class object")
        return obj

class microdosimetryMCU_long(microdosimetryMCU):
    """NPU for a very large number of trials, run in cycles.

    :class:`microdosimetryMCU` allocates arrays of shape ``(M_bins, M)``, which
    becomes prohibitive for ``M`` of the order of 1e7. This subclass splits the
    run into ``ceil(M / ntrials_cycle)`` cycles of ``ntrials_cycle`` trials
    each, so that only one cycle is in memory at a time. Only the per-trial
    ``yF`` and ``yD`` are retained across cycles; the trial-by-trial
    distributions ``f(y)`` and ``d(y)`` are *not* accumulated.

    Parameters
    ----------
    y, N, dy, issim, seed, lin_method
        As in :class:`microdosimetryMCU`.
    number_of_trials : int or float
        Total number of trials over all cycles. Rounded UP to a whole number of
        cycles: the run actually delivers ``ncycles * ntrials_cycle`` trials,
        available as :attr:`ntrials_total`.
    ntrials_cycle : int or float, optional
        Trials per cycle. Default ``1e5``.

    Attributes
    ----------
    ncycles : int
        Number of cycles.
    ntrials_total : int
        Trials actually run, ``ncycles * ntrials_cycle`` (>= ``number_of_trials``).
    yFD : numpy.ndarray
        Shape ``(ntrials_total, 2)`` once the run has finished: the trials of
        the WHOLE run, column 0 for ``yF`` and column 1 for ``yD``. DURING the
        run it is the parent's per-cycle buffer of length ``ntrials_cycle``,
        refilled and zeroed by each cycle; :meth:`runMC_long` copies each cycle
        into ``yFDcum`` and, at the end, rebinds ``yFD`` to the accumulated
        result. So a completed ``_long`` run looks exactly like a completed
        :class:`microdosimetryMCU` run and the same accessors apply.
    yFDcum : numpy.ndarray
        The accumulator, shape ``(ntrials_total, 2)``. Exists only while the
        run is in progress -- :meth:`runMC_long` deletes it once ``yFD`` holds
        the result.

    Warnings
    --------
    ``af``, ``ad``, ``uf`` and ``ud`` are deleted at the end of the run,
    because the parent's per-cycle driver overwrites them on every cycle and
    they would refer to the last cycle alone.
    """
    def __init__(self, y, N, dy, issim, number_of_trials, ntrials_cycle=1e5, seed=None, lin_method='single'):
        self.ncycles = int(np.ceil(number_of_trials / ntrials_cycle))
        # The parent is initialised with the *cycle* size: every internal array
        # (yFD, fr, dr and the local Nr/yr of the per-cycle driver) is therefore
        # sized for one cycle only.
        microdosimetryMCU.__init__(self, y, N, dy, issim, number_of_trials = ntrials_cycle, seed=seed, lin_method=lin_method)
        self.ntrials_cycle = int(ntrials_cycle)
        # Every cycle runs a FULL ntrials_cycle batch, so the run delivers
        # ncycles * ntrials_cycle trials: that is number_of_trials rounded UP to
        # a whole number of cycles. yFD must be sized on that total, not on the
        # requested number_of_trials, otherwise the last cycle cannot be stored
        # (ValueError on the slice assignment) -- and a partially filled yFD
        # would be worse still, because the leftover zeros would corrupt the
        # cumulative distribution that getCoverageInterval builds from it.
        self.ntrials_total = self.ncycles * self.ntrials_cycle
        self.yFDcum = np.zeros((self.ntrials_total, 2))
        # Rebuild the convergence checkpoints on the *total* number of trials
        # (the parent sized them on the cycle length).
        self.xpartials = np.floor(10**(np.arange(2, np.log10(self.ntrials_total), step=1/10)))
        self.xpartials = np.append(self.xpartials, self.ntrials_total)

        # Same self-reference as in microdosimetryMCU.__init__.
        self.runMC = self.runMC_long
    #####
    def runMC_long(self, a=None, m=None, q=None, k=None, mB=None, aT=None,
                                dss=None, um=None, uq=None, uk=None, umB=None,
                                k0=None, k1=None, k2=None, uk0=None, uk1=None, uk2=None,
                                mcl=None, umcl=None):
        """Run the cycles, keeping every ``yF``/``yD`` trial result.

        Accepts the union of the arguments of both per-cycle drivers and passes
        on whichever set the model needs: ``a, m, q, k, mB, aT, dss, um, uq,
        uk, umB`` (plus the optional ``mcl, umcl``) for
        :meth:`microdosimetryMCU.runMC_withLin` (also the simulated case, which
        uses none of them), or ``a, k0, k1, k2, dss, uk0, uk1, uk2`` for
        :meth:`microdosimetryMCU.runMC_withQuad` when the class was built with
        ``lin_method='quadratic'`` and ``issim=False``. Only the relevant ones
        have to be supplied; the rest stay ``None``.

        ``mcl``/``umcl`` are forwarded to the linearisation driver only -- the
        quadratic calibration maps amplitude straight to lineal energy, so the
        mean chord/path length does not appear in that model.

        Returns
        -------
        None
            :attr:`yF`, :attr:`uyF`, :attr:`yD`, :attr:`uyD` and :attr:`yFD`
            are set. Coverage intervals can then be obtained from
            :meth:`microdosimetryMCU.getCoverageInterval`.

        Notes
        -----
        Because the parent's ``runMC_withLin`` overwrites ``af``/``ad`` at every
        cycle, the distribution-level uncertainties left in ``self.uf`` and
        ``self.ud`` after this call refer to the **last cycle only**, not to the
        full run. Only ``yF``/``yD`` and their uncertainties are aggregated over
        all cycles. self.af, .ad, .ud, .uf are removed for safety.

        Each cycle fills the parent's per-cycle ``yFD`` buffer, which is copied
        into the ``yFDcum`` accumulator and then zeroed. At the end ``yFD`` is
        rebound to the accumulated result and ``yFDcum`` is deleted, so on
        return ``yFD`` holds every trial of the whole run and a finished
        ``_long`` object is indistinguishable from a finished
        :class:`microdosimetryMCU` one.

        NOTE (memory): that last step is currently
        ``self.yFD = self.yFDcum.copy(); del self.yFDcum``. The copy is not
        needed -- a plain rebinding would do -- and it doubles the peak, which
        is ``2 x ntrials_total x 8`` bytes, i.e. about 3 GiB of avoidable peak
        at ``ntrials_total = 2e8``.
        """
        ii_yFDcum = 0   # write cursor into yFDcum
        lbar = 50
        hbar = -1
        for ic in range(self.ncycles):
            # Create a loading bar
            p = ic/self.ncycles
            pbar = int(np.ceil(p * lbar))
            new_hbar = 0 if pbar - p*lbar < 0.5 else 1
            if new_hbar != hbar:
                hbar = new_hbar
                sys.stdout.write("MC Uncertainty calculation | running cycle %i/%i [%s%s%s] %.1f%s\r" % (ic, self.ncycles, "="*(pbar-hbar), "-"*hbar, " "*(lbar-pbar), 100*p, "%"))
                sys.stdout.flush()
            #
            # One cycle = a full runMC_withLin over ntrials_cycle trials. The
            # generator state is NOT reset between cycles, so the cycles are
            # statistically independent.
            if (not self.issim) and self.linMethod == 'quadratic':
                self.runMC_withQuad(a=a, k0=k0, k1=k1, k2=k2,
                                    dss=dss, uk0=uk0, uk1=uk1, uk2=uk2, printProg=False)
            else:
                self.runMC_withLin(a=a, m=m, q=q, k=k, mB=mB, aT=aT,
                                    dss=dss, um=um, uq=uq, uk=uk, umB=umB,
                                    mcl=mcl, umcl=umcl, printProg=False)
            self.yFDcum[ii_yFDcum:ii_yFDcum+self.ntrials_cycle,0] = self.yFD[:,0]
            self.yFDcum[ii_yFDcum:ii_yFDcum+self.ntrials_cycle,1] = self.yFD[:,1]
            ii_yFDcum += self.ntrials_cycle
            # Clear the per-cycle buffers before the next cycle refills them.
            self.yFD *= 0
        sys.stdout.write("\033[K")
        print("MC Uncertainty calculation completed!")
        # Aggregate over ALL trials of ALL cycles.
        self.yFD = self.yFDcum.copy()
        del self.yFDcum
        self.yF, self.uyF = self.fFinalUnc(self.yFD[:,0], is_distribution=False)
        self.yD, self.uyD = self.fFinalUnc(self.yFD[:,1], is_distribution=False)
        # Safety removal of un-representative self.af, .ad, .uf and .ud
        del self.af, self.ad, self.uf, self.ud
        return
