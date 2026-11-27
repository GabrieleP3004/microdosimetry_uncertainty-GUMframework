#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: gabrieleparisi

Model with microdosimetry GUM uncertainty framework
===================================================

Implementation of the **GUM uncertainty framework** (GUM-UF) for experimental
and simulated microdosimetry, i.e. of the Law of Propagation of Uncertainty
(LPU) applied analytically to the microdosimetric measurement model.

The whole point of the framework is that every sensitivity coefficient is
obtained *mathematically*, by differentiating the measurement function with
respect to each input quantity, rather than numerically.

Reference
---------
The framework implemented here is presented in

    G. Parisi and G. Schettino, "Analytical uncertainty propagation in
    microdosimetry: a GUM-based approach", submitted to Measurement, the
    Journal of the International Measurement Confederation.

That paper also validates the framework against the numerical (Monte Carlo)
propagation of uncertainty -- the NPU of :mod:`udos_MCunc` -- which is the
reference the analytical result is checked against. Refer to it for the
derivations, the validation procedure and the results; this module is its
implementation.

Which coefficients are implemented
----------------------------------
The coefficients implemented here are those of the **manuscript** tables:

  * table 4     -> simulated spectra (counting statistics only);
  * table 5     -> single linearisation;
  * table 6     -> double linearisation;
  * quadratic calibration -> NOT tabulated in the paper. The coefficients are
    derived here with the paper's method; they are covered by the same
    numerical-Jacobian test as every other branch.

Table 3 of the manuscript lists the input quantities and the pdf assigned to
each; it is reproduced under "Input quantities and their pdfs" below.

The expressions below are instead differentiated all the way down to the
statistically independent input quantities (``N_i``, ``a_i``, and whichever of
``m``, ``q``, ``mB``, ``k`` / ``k0``, ``k1``, ``k2`` the chosen model uses), so
the independent-inputs form of the LPU applies exactly and
no covariance term is needed.

Every coefficient is covered by ``tests/test_gum_coefficients.py``, which
compares it against a central-difference Jacobian of the measurement model.

Method in one line
------------------
For an output quantity ``Y = f(X_1, ..., X_N)`` with independent input
quantities (manuscript, eq. (9); JCGM 100:2008, 5.1.2):

    u_c(y)^2 = sum_i ( c_i * u(x_i) )^2 ,   with   c_i = df/dx_i

Input quantities and their pdfs
-------------------------------
====================================  ============  =========================
Input quantity                        pdf           Standard uncertainty
====================================  ============  =========================
count yield ``N_i``                   Poisson       ``sqrt(N_i)``
pulse amplitude ``a_i``               Rectangular   ``dss/(2*sqrt(3))``
linearisation coefficients ``m, q``   Gaussian      fit uncertainty
2nd-branch slope ``mB`` (double lin.) Gaussian      fit uncertainty
edge calibration ``k``                Gaussian      calibration uncertainty
calibration coefficients              Gaussian      calibration uncertainty
``k0, k1, k2`` (quadratic calib.)
mean chord/path length ``mcl``        Rectangular   ``umcl``  (OPTIONAL --
                                                    see the next section)
====================================  ============  =========================

(manuscript, table 3). The ``k0, k1, k2`` row is specific to
the quadratic calibration, where a single polynomial maps amplitude to lineal
energy and there is no separate linearisation step -- so ``m``, ``q``, ``mB``
and ``k`` do not appear in that model at all.

The mean chord/path length ``mcl`` -- ``lbar`` in the manuscript -- is a
**conditional** input quantity: see below.

The mean chord/path length: when to pass it, and when NOT to
------------------------------------------------------------
Lineal energy is ``y = eps / lbar``, deposited energy over mean chord/path
length, so ``lbar`` enters the measurement function directly. It is a property
of the detector (the thickness of a solid-state device, the internal dimension
and gas pressure of a TEPC) and is a type B quantity, normally with a
rectangular pdf.

Whether its uncertainty has to be propagated here depends entirely on **how the
calibration was carried out**, and getting this wrong double-counts it:

* **Calibration in DEPOSITED ENERGY.** The calibration coefficient maps pulse
  amplitude to ``eps``, and the conversion to lineal energy divides by
  ``lbar`` afterwards. ``u(lbar)`` is then a separate, un-accounted source and
  **must** be propagated: pass ``mcl`` and ``umcl``.

* **Calibration directly in LINEAL ENERGY.** This is the more common case. The
  calibration already delivers ``y``, so ``lbar`` was folded into the
  calibration procedure and ``u(lbar)`` is **already inside** ``u(k)`` (or
  inside ``u(k0)``, ``u(k1)``, ``u(k2)``). Propagating it again here would
  count it twice. **Leave ``mcl`` and ``umcl`` at ``None``** -- which is what
  the manuscript means by the footnote to tables 3, 5 and 6, "``lbar`` must not
  be considered (i.e. ``c_lbar = 0``) if its uncertainty is already included in
  the calibration coefficient's".

Both are unset by default, so the second case -- the common one -- needs
nothing done. When they are left unset every result is bit-for-bit what it was
before the quantity existed: the coefficient is not formed and no term is added.


Both branches are covered by ``tests/test_gum_coefficients.py``, which runs the
single and the double linearisation twice -- once with ``mcl`` unset and once
with it given -- against a central-difference Jacobian of the matching
measurement function, and asserts separately that leaving it unset changes
nothing.

Note that ``d_i`` is **invariant** to ``lbar`` (and to ``k``): both scale the
lineal-energy axis, and ``d_i`` is normalised by that same axis, so the factor
cancels. ``c_lbar = 0`` in the ``d_i`` block of tables 5 and 6, and the code
sets it to 0 there whether or not ``mcl`` is given.

Note that the lineal energies ``y_i`` are *not* treated as independent input
quantities: all of them are built from the same calibration coefficients, so
the propagation is carried out on ``a_i``, ``N_i`` and those coefficients,
which are mutually independent.

Measurement functions
---------------------
Single linearisation (manuscript, table 5)::

    y_i = k * (m * a_i + q) / mcl

Double linearisation (manuscript, table 6), continuous at the
transition ``aT``::

    y_i = k * (m  * a_i + q)                 / mcl   for a_i <= aT  (subset A)
    y_i = k * (mB * a_i + q + (m - mB) * aT) / mcl   for a_i >  aT  (subset B)

``mcl`` appears only when it is passed; with ``mcl=None`` the division is not
performed and these reduce to the ``k * (m * a_i + q)`` form, in which the
calibration coefficient ``k`` already maps amplitude straight to lineal energy.

Quadratic calibration (not tabulated in the paper)::

    y_i = k0 + k1 * a_i + k2 * a_i**2

Here the amplitude-to-lineal-energy map is a single second-order polynomial,
fitted once, rather than a linearisation followed by an edge calibration.

.. warning::
   **This branch has not been validated against the NPU.** Its coefficients
   are verified against a numerical Jacobian like every other branch, but the
   GUM-vs-NPU comparison of :mod:`gum_validation` has been carried out for the
   two linearisations only. Fitted quadratic coefficients often carry a large
   relative uncertainty on ``k2`` (~70 % in the one dataset tried), at which
   point many Monte Carlo trials draw ``k2 < 0``, make ``y(a)`` non-monotonic
   and can send bins to negative lineal energy -- none of which the
   first-order LPU can see. Run the NPU alongside and check ``n_dig`` before
   quoting an uncertainty from this branch. Note
that its local slope ``dy/da = k1 + 2*k2*a`` is **amplitude-dependent**, which
is what distinguishes its sensitivity coefficients from the linear ones: any
coefficient involving ``dy_k/da_k`` has to be evaluated at bin ``k``, whereas
in the linear branches ``dy/da = k*m`` is the same in every bin.

Simulations (``issim=True``) carry no digital sampling and no calibration, so
only the counting statistics contributes.

Naming conventions used throughout the class
--------------------------------------------
``a`` prefix   1-D array, one element per histogram bin (e.g. ``acNi``)
``m`` prefix   2-D matrix, bin x bin (e.g. ``mcfk``)
``c`` prefix   sensitivity coefficient (e.g. ``cm`` = dY/dm)
``u`` prefix   standard uncertainty (e.g. ``uyF`` = u(yF))
``i`` suffix   coefficient with respect to the quantity of the *same* bin
``k`` suffix   coefficient with respect to the quantity of the *other* bins
               (index ``k != i``)

Usage
-----
>>> gum = microdosimetryGUMUF(y, N, dy, issim=False, lin_method='single')
>>> gum.calculate(a=a, m=m, q=q, k=k, dss=dss, um=um, uq=uq, uk=uk)
>>> gum.uyF, gum.uyD, gum.uf, gum.ud
>>> budget = gum.getContributions()        # uncertainty budget, no arguments

Validation
----------
Because the LPU is a first-order (linear) approximation and assumes a Gaussian
or t-distributed output quantity, its results must be validated against the
Numerical Propagation of Uncertainty implemented in :mod:`udos_MCunc`, using
the tolerance criterion of the manuscript.
"""

import numpy as np
import pandas as pd
from udos import fmicrodosimetry
class microdosimetryGUMUF(fmicrodosimetry):
    """
    Class containing the function to calculate sensitivity coefficients and calculate uncertainty

    Parameters
    ----------
    y : numpy.ndarray
        Lineal energy of each bin (bin centres), shape ``(M,)``.
    N : numpy.ndarray
        Raw (non-normalised) count yield of each bin, shape ``(M,)``.
        ``sqrt(N)`` is used as its standard uncertainty, so a rescaled
        histogram would give a wrong counting-statistics contribution.
    dy : numpy.ndarray
        Bin widths, shape ``(M,)``. Not an input quantity: bin widths are
        defined by the analysis, not measured (manuscript, section 2.4.2).
    issim : bool
        ``True`` for simulated data (only counting statistics propagated),
        ``False`` for experimental data.
    lin_method : {'single', 'double', 'quadratic'}, optional
        Model mapping pulse amplitude to lineal energy. Only consulted when
        ``issim=False``; leave it at the default for a simulated spectrum.
        ``'single'`` and ``'double'`` are the one- and two-branch
        linearisations followed by the edge calibration ``k``; ``'quadratic'``
        is the second-order calibration polynomial ``k0 + k1*a + k2*a**2``,
        which takes ``k0, k1, k2, uk0, uk1, uk2`` instead of
        ``m, q, k, um, uq, uk``.
    verbose : int, optional
        ``0`` (default) silent; ``> 0`` prints a trace of each step.

    Attributes
    ----------
    calculate : callable
        Bound at construction time to the builder matching ``issim`` and
        ``lin_method``. **This is the method to call** to run the propagation;
        its signature depends on the branch selected (see the ``build_*``
        methods).
    lin_method : str
        The model in use. Note that a simulation overrides whatever was passed
        and reports ``'NA/simulation'``, since no amplitude-to-lineal-energy
        map applies; the plotting routines key off this value.
    wasCalculated : bool
        ``False`` until a builder has run, ``True`` afterwards. Guards every
        consumer of the results, so calling for a budget or a figure too early
        gives a message rather than a confusing traceback.
    the_contributions : pandas.DataFrame
        The uncertainty budget, assembled by the builder at the end of
        ``calculate()`` and cached here. Read it through
        :meth:`getContributions`, not directly.
    ii : numpy.ndarray
        ``arange(M)``: the bin indices, used all over the class.
    uN : numpy.ndarray
        Standard uncertainty of the count yields, ``sqrt(N)``.
    uf, ud : numpy.ndarray
        Standard uncertainty of ``f(y)`` and ``d(y)``, bin by bin.
    uyF, uyD : float
        Combined standard uncertainty of ``yF`` and ``yD``.
    nuyF, nuyD : int
        Placeholders for the Welch-Satterthwaite effective degrees of freedom
        of ``u(yF)`` and ``u(yD)``, both always ``0``. **The calculation is
        under development** and has been lifted out of the code; the
        derivation, the code as it stood and the open questions are kept in
        ``dev-docs/degrees_of_freedom_development_notes.md``. The attributes
        remain so that the plumbing does not have to be rebuilt later. Do not
        quote them, and do not use them to pick a coverage factor.
    uydy : None
        Placeholder: the uncertainty of ``y*d(y)`` is not implemented yet
        (:meth:`TBI` prints a message and returns ``None``).

    Notes
    -----
    The best estimates (``af``, ``ad``, ``yF``, ``yD``, ...) come from the
    parent :class:`udos.fmicrodosimetry` and are computed at construction time;
    this class only adds their uncertainties.
    """
    def __init__(self, y, N, dy, issim, lin_method='single', verbose=0):
        # Initialise class variables
        # The measurement model (f, d, yF, yD) is computed by the parent.
        fmicrodosimetry.__init__(self, y, N, dy)
        self.ii = np.arange(len(N))
        self.verbose = verbose
        # Dispatch: bind `calculate` to the builder that matches the
        # acquisition model, once, so the hot paths carry no if/else chains.
        # Storing a bound method makes the object reference itself; see the
        # README on the reference cycle that creates.
        if issim:
            self.calculate = self.build_sim
            lin_method = 'NA/simulation'
        elif lin_method == 'single':
            self.calculate = self.build_sl
        elif lin_method == 'double':
            self.calculate = self.build_dl
        elif lin_method == 'quadratic':
            self.calculate = self.build_qc
        else:
            print(f"***** ERROR:Linearisation method '{lin_method}' has not been implemented yet. Return 0")
            return 0
        self.lin_method = lin_method
        self.wasCalculated = False
    ##########
    ##### Builders #####
    # One builder per acquisition model. Each of them fills uN, uf, ud, uyF,
    # uyD (and uydy, still to be implemented). They are reached through
    # self.calculate, so the caller never picks one explicitly.
    def build_sim(self):
        """Uncertainty propagation for a **simulated** spectrum.

        Simulated data need no digital sampling and no calibration, so the
        lineal energy axis carries no uncertainty (``u(y_i) ~ 0``) and counting
        statistics is the only source propagated (manuscript, section 2.4.2).

        Takes no argument. Sets ``uN``, ``uf``, ``ud``, ``uyF``, ``uyD``.

        Notes
        -----
        The uncertainty of the physics models the simulation is built on is
        *not* accounted for here; it is usually estimated separately, as the
        accuracy of the code when validated against experimental data.
        """
        self.uN = np.sqrt(self.aN) # According to Poissonian distribution
        self.uf = self.fuf()
        self.ud = self.fud_sim()
        self.uydy = self.TBI("u(yd(y)) for simulation")
        self.uyF, self.nuyF = self.fuyFD_sim('yF')
        self.uyD, self.nuyD = self.fuyFD_sim('yD')
        # Store contributions
        self.the_contributions = self.cc_sim()

        self.wasCalculated = True
        return

    def build_sl(self, a, m, q, k, dss, um, uq, uk, mcl=None, umcl=None):
        """Uncertainty propagation for a **single-linearisation** experiment.

        Measurement function ``y_i = K_l * (m * a_i + q)`` (manuscript, table 5),
        with ``K_l = k`` or ``k/mcl`` -- see below.

        Parameters
        ----------
        a : numpy.ndarray
            Measured pulse amplitude of each bin (abscissa before linearisation
            and calibration), shape ``(M,)``.
        m, q : float
            Linearisation coefficients (slope, intercept).
        k : float
            Edge-calibration coefficient.
        dss : float
            Digital sampling sensitivity, i.e. the full width of the
            rectangular pdf of ``a``. The standard uncertainty is derived
            internally as ``u(a) = dss/(2*sqrt(3))`` (see :meth:`fua`). If the
            acquisition already delivers a histogram, pass its bin width
            instead.
        um, uq, uk : float
            Standard uncertainties of ``m``, ``q`` and ``k`` (Gaussian).
        mcl, umcl : float, optional
            Mean chord/path length (``lbar`` in the manuscript) and its
            standard uncertainty, which has a rectangular pdf. **Pass them only
            when the calibration was carried out in DEPOSITED ENERGY**, so that
            the conversion ``y = eps/lbar`` is still to be made here and
            ``u(lbar)`` is not accounted for anywhere else. When the detector
            was calibrated directly in LINEAL ENERGY -- the more common case --
            ``u(lbar)`` is already folded into ``u(k)``, and passing it here
            would count it twice: leave both at ``None`` (the default), which
            is the manuscript's ``c_lbar = 0``. With both unset, every result
            is exactly what it was before this quantity existed.

        Returns
        -------
        None
            Sets ``uN``, ``uf``, ``ud``, ``uyF``, ``uyD``.
        """
        self.uN = np.sqrt(self.aN) # According to Poissonian distribution
        ua = self.fua(dss)
        self.uf = self.fuf()
        self.ud = self.fud_singleLin(a=a, m=m, q=q, k=k, ua=ua, um=um, uq=uq, uk=uk, mcl=mcl, umcl=umcl)
        self.uydy = self.TBI("u(yd(y)) single linearisation")
        self.uyF, self.nuyF = self.fuyFD_singleLin('yF', a=a, m=m, q=q, k=k, ua=ua, um=um, uq=uq, uk=uk, mcl=mcl, umcl=umcl)
        self.uyD, self.nuyD = self.fuyFD_singleLin('yD', a=a, m=m, q=q, k=k, ua=ua, um=um, uq=uq, uk=uk, mcl=mcl, umcl=umcl)
        # Store contributions
        self.the_contributions = self.cc_lin(a=a, m=m, q=q, k=k, dss=dss,
                                             um=um, uq=uq, uk=uk, mcl=mcl, umcl=umcl)
        self.wasCalculated = True
        return


    def build_dl(self, a, m, q, mB, aT, k, dss, um, uq, umB, uk, mcl=None, umcl=None):
        """Uncertainty propagation for a **double-linearisation** experiment.

        Measurement function (manuscript, table 6)::

            y_i = k * (m  * a_i + q)                   for a_i <= aT  (subset A)
            y_i = k * (mB * a_i + q + (m - mB) * aT)   for a_i >  aT  (subset B)

        Parameters
        ----------
        a : numpy.ndarray
            Measured pulse amplitude of each bin, shape ``(M,)``.
        m : float
            Slope of the first branch (``m_A`` in the manuscript).
        q : float
            Common intercept.
        mB : float
            Slope of the second branch (``m_B`` in the manuscript).
        aT : float
            Transition amplitude between the two branches (``a_T`` in the
            manuscript). Bins are assigned to subset A or B by comparing ``a``
            against ``aT``.
        k : float
            Edge-calibration coefficient.
        dss : float
            Digital sampling sensitivity (full width of the rectangular pdf
            of ``a``).
        um, uq, umB, uk : float
            Standard uncertainties of ``m``, ``q``, ``mB`` and ``k``.
        mcl, umcl : float, optional
            Mean chord/path length (``lbar`` in the manuscript) and its
            standard uncertainty, which has a rectangular pdf. **Pass them only
            when the calibration was carried out in DEPOSITED ENERGY**, so that
            the conversion ``y = eps/lbar`` is still to be made here and
            ``u(lbar)`` is not accounted for anywhere else. When the detector
            was calibrated directly in LINEAL ENERGY -- the more common case --
            ``u(lbar)`` is already folded into ``u(k)``, and passing it here
            would count it twice: leave both at ``None`` (the default), which
            is the manuscript's ``c_lbar = 0``. With both unset, every result
            is exactly what it was before this quantity existed.

        Returns
        -------
        None
            Sets ``uN``, ``uf``, ``ud``, ``uyF``, ``uyD``.
        """
        self.uN = np.sqrt(self.aN) # According to Poissonian distribution
        ua = self.fua(dss)
        self.uf = self.fuf()
        self.ud = self.fud_doubleLin(a=a, m=m, q=q, mB=mB, aT=aT, k=k, ua=ua, um=um, uq=uq, umB=umB, uk=uk, mcl=mcl, umcl=umcl)
        self.uydy = self.TBI("u(yd(y)) double linearisation")
        self.uyF, self.nuyF = self.fuyFD_doubleLin('yF', a=a, m=m, q=q, mB=mB, aT=aT, k=k, ua=ua, um=um, uq=uq, umB=umB, uk=uk, mcl=mcl, umcl=umcl)
        self.uyD, self.nuyD = self.fuyFD_doubleLin('yD', a=a, m=m, q=q, mB=mB, aT=aT, k=k, ua=ua, um=um, uq=uq, umB=umB, uk=uk, mcl=mcl, umcl=umcl)
        # Store contributions
        self.the_contributions = self.cc_lin(a=a, m=m, q=q, k=k, mB=mB, aT=aT, dss=dss,
                                             um=um, uq=uq, uk=uk, umB=umB,
                                             mcl=mcl, umcl=umcl)
        self.wasCalculated = True
        return

    def build_qc(self, a, k0, k1, k2, dss, uk0, uk1, uk2):
        """Uncertainty propagation for a **quadratic calibration** experiment.

        Measurement function ``y_i = k0 + k1 * a_i + k2 * a_i**2``.

        Parameters
        ----------
        a : numpy.ndarray
            Measured pulse amplitude of each bin (abscissa before linearisation
            and calibration), shape ``(M,)``.
        k0, k1, k2 : float
            Quadratic calibration coefficients.
        dss : float
            Digital sampling sensitivity, i.e. the full width of the
            rectangular pdf of ``a``. The standard uncertainty is derived
            internally as ``u(a) = dss/(2*sqrt(3))`` (see :meth:`fua`). If the
            acquisition already delivers a histogram, pass its bin width
            instead.
        uk0, uk1, uk2 : float
            Standard uncertainties of ``k0``, ``k1`` and ``k2`` (Gaussian).

        Returns
        -------
        None
            Sets ``uN``, ``uf``, ``ud``, ``uyF``, ``uyD``.
        """
        self.uN = np.sqrt(self.aN) # According to Poissonian distribution
        ua = self.fua(dss)
        self.uf = self.fuf()
        self.ud = self.fud_quadCalib(a=a, k0=k0, k1=k1, k2=k2, ua=ua, uk0=uk0, uk1=uk1, uk2=uk2)
        self.uydy = self.TBI("u(yd(y)) quadratic calibration")
        self.uyF, self.nuyF = self.fuyFD_quadCalib('yF', a=a, k0=k0, k1=k1, k2=k2, ua=ua, uk0=uk0, uk1=uk1, uk2=uk2)
        self.uyD, self.nuyD = self.fuyFD_quadCalib('yD', a=a, k0=k0, k1=k1, k2=k2, ua=ua, uk0=uk0, uk1=uk1, uk2=uk2)# Store contributions
        self.the_contributions = self.cc_qc(a=a, k0=k0, k1=k1, k2=k2, dss=dss, uk0=uk0, uk1=uk1, uk2=uk2)
        self.wasCalculated = True
        return
    ##
    ##### Uncertainty budget #####
    # cc_* ("get contributions") assemble the uncertainty budget: for every
    # input quantity, the sensitivity coefficient c_i and the relative
    # contribution (c_i*u(x_i))^2 / u_c(y)^2 to the combined variance of yF and
    # yD.
    #
    # Because the bin-wise input quantities (f_i, a_i, N_i, N_k) are M-element
    # arrays, they cannot be listed one by one in a readable budget: the table
    # reports their average / minimum / maximum instead, plus an 'all_*' row
    # holding the *summed* contribution of the whole group (its coefficient
    # column is set to -1, which is a "not applicable" marker, not a value).
    def getContributions(self):
        """Return the uncertainty budget assembled by ``calculate()``.

        Takes no arguments: the budget is built by the builder, at the end of
        ``calculate()``, from the calibration inputs that call already had, and
        cached on the object. That is why this is a plain method rather than
        something bound per branch -- the dispatch happened once, when the
        builder ran.

        Returns
        -------
        pandas.DataFrame
            Columns ``['uyF_c', 'uyF_contribution', 'uyD_c',
            'uyD_contribution', 'Xi']`` -- see :meth:`cc_sim`, :meth:`cc_lin`
            and :meth:`cc_qc` for what the rows mean in each branch.

            The SAME object is returned on every call, not a copy: mutate it
            and every later caller sees the change. Take a ``.copy()`` before
            modifying.
        int
            ``0``, with a message, if ``calculate()`` has not been run. The
            caller is expected to check ``wasCalculated`` (as the plotting
            routines do) rather than rely on this.
        """
        if self.wasCalculated:
            return self.the_contributions
        else:
            print("*** ERROR: getContributions was called before calculate(). Returning 0. ***")
            return 0
    def cc_sim(self):
        """Uncertainty budget for a simulated spectrum.

        Takes no argument (there are no calibration inputs to pass). Called by
        :meth:`build_sim` at the end of the propagation, once ``uyF`` and
        ``uyD`` exist, because the budget is normalised to them. Reach the
        result through :meth:`getContributions`, which returns what this
        produced; there is no need to call this yourself.

        Returns
        -------
        pandas.DataFrame
            Columns ``['uyF_c', 'uyF_contribution', 'uyD_c',
            'uyD_contribution', 'Xi']``. The count yields are the only input
            quantity of a simulated spectrum, and there is one of them per bin,
            so they cannot be listed one row each: they are summarised as
            ``av_Ni``, ``min_Ni`` and ``max_Ni``, plus ``all_Ni`` holding their
            **summed** contribution. For a simulation that sum is the whole
            budget, so ``all_Ni`` must come out as 1 -- it is a free check that
            the coefficients and ``u(yF)``/``u(yD)`` are mutually consistent.

        Notes
        -----
        ``all_Ni`` carries no single sensitivity coefficient, so its ``*_c``
        entries are set to ``-1`` as a not-applicable marker, not as a value.

        The four numeric columns are built with ``np.c_`` and the label column
        ``Xi`` is attached afterwards, so they keep their ``float64`` dtype and
        need no cast. ``Xi`` is therefore the LAST column, not the first: select
        by name (``budget['uyF_c']``), never by position.

        ``av_*``, ``min_*`` and ``max_*`` summarise the ABSOLUTE value of the
        bin-wise coefficients, so ``min <= av <= max`` always holds even where
        the signed coefficients change sign across the spectrum.
        """
        x_n = []        # input quantity label
        yf_c = []       # sensitivity coefficient for yF
        yf_contr = []   # relative contribution to u(yF)^2
        yd_c = []       # sensitivity coefficient for yD
        yd_contr = []   # relative contribution to u(yD)^2
        # Contributions of the count yields.
        acNiyf = self.cyF_sim()
        acNiyd = self.cyD_sim()
        acontrNiyf = (self.uN * acNiyf)**2 / self.uyF**2
        acontrNiyd = (self.uN * acNiyd)**2 / self.uyD**2
        x_n.append('av_Ni')
        yf_c.append(np.mean(np.absolute(acNiyf)))
        yf_contr.append(np.mean(acontrNiyf))
        yd_c.append(np.mean(np.absolute(acNiyd)))
        yd_contr.append(np.mean(acontrNiyd))
        x_n.append('min_Ni')
        yf_c.append(np.min(np.absolute(acNiyf)))
        yf_contr.append(np.min(acontrNiyf))
        yd_c.append(np.min(np.absolute(acNiyd)))
        yd_contr.append(np.min(acontrNiyd))
        x_n.append('max_Ni')
        yf_c.append(np.max(np.absolute(acNiyf)))
        yf_contr.append(np.max(acontrNiyf))
        yd_c.append(np.max(np.absolute(acNiyd)))
        yd_contr.append(np.max(acontrNiyd))
        # Summed contribution of the whole group. For a simulation the counts
        # are the ONLY input quantity, so this row is the entire budget and
        # must equal 1; keeping it mirrors the 'all_' rows of cc_lin and gives
        # a one-line consistency check of the coefficients.
        x_n.append('all_Ni')
        yf_c.append(-1)             # -1 = "no single coefficient applies"
        yf_contr.append(np.sum(acontrNiyf))
        yd_c.append(-1)
        yd_contr.append(np.sum(acontrNiyd))
        ##
        # `Xi` holds strings. Passing it through np.c_ with the numbers would
        # upcast the WHOLE array to a string dtype and silently turn the budget
        # into text, so the numeric columns are built on their own and the label
        # column is attached afterwards. Side effect: `Xi` is the last column.
        pdout = pd.DataFrame(np.c_[yf_c, yf_contr, yd_c, yd_contr],
                             columns=['uyF_c', 'uyF_contribution', 'uyD_c', 'uyD_contribution'])
        pdout["Xi"] = x_n
        return pdout

    def cc_lin(self, a, m, q, k, dss, um, uq, uk, mB=None, umB=None, aT=None, mcl=None, umcl=None):
        """Uncertainty budget for an experimental spectrum (single or double lin.).

        Called by the corresponding ``build_*`` at the end of the propagation,
        once ``uyF`` and ``uyD`` exist, because the contributions are
        normalised to them. Reach the result through
        :meth:`getContributions`; there is no need to call this yourself.

        Parameters
        ----------
        a, m, q, k, dss, um, uq, uk : see :meth:`build_sl`
        mB, umB, aT : optional
            Second-branch slope, its uncertainty, and the transition amplitude.
            Required when ``lin_method='double'``, ignored otherwise.
        mcl, umcl : float, optional
            Mean chord/path length (``lbar`` in the manuscript) and its
            standard uncertainty, which has a rectangular pdf. **Pass them only
            when the calibration was carried out in DEPOSITED ENERGY**, so that
            the conversion ``y = eps/lbar`` is still to be made here and
            ``u(lbar)`` is not accounted for anywhere else. When the detector
            was calibrated directly in LINEAL ENERGY -- the more common case --
            ``u(lbar)`` is already folded into ``u(k)``, and passing it here
            would count it twice: leave both at ``None`` (the default), which
            is the manuscript's ``c_lbar = 0``. With both unset, every result
            is exactly what it was before this quantity existed.

        Returns
        -------
        pandas.DataFrame
            Columns ``['uyF_c', 'uyF_contribution', 'uyD_c',
            'uyD_contribution', 'Xi']``, one row per input quantity: the bin-wise
            groups ``Ni`` (count yields) and ``a`` (pulse amplitudes) are
            summarised as ``av/min/max/all_*``, while ``m``, ``q``, ``k`` (and
            ``mB`` for the double linearisation) get one row each. Returns
            ``0, 0, 0, 0, 0`` if the linearisation method is unknown.

        Notes
        -----
        ``all_Ni + all_a + m + q + k`` (``+ mB``) is the complete budget and
        must come out as 1 -- a free check that the coefficients and
        ``u(yF)``/``u(yD)`` are mutually consistent. The ``av/min/max`` rows
        are descriptive only and must NOT be added to it.

        ``all_*`` carries no single sensitivity coefficient, so its ``*_c``
        entries are ``-1``, a not-applicable marker rather than a value.

        As in :meth:`cc_sim` the four numeric columns keep their ``float64``
        dtype -- ``Xi`` is attached after ``np.c_`` and so comes LAST. Select by
        column name, never by position, and do not cast.

        ``av_*``, ``min_*`` and ``max_*`` summarise the ABSOLUTE value of the
        bin-wise coefficients, so ``min <= av <= max`` always holds. The
        scalar rows (``m``, ``q``, ``k``, ``mB``, ``k0``, ``k1``, ``k2``) keep
        their SIGN, which is genuinely negative for some of them -- take the
        absolute value before plotting them on a shared axis.
        """
        x_n = []
        yf_c = []
        yf_contr = []
        yd_c = []
        yd_contr = []
        ##
        ua = self.fua(dss)
        # ---- yF -------------------------------------------------------------
        if self.lin_method == 'single':
            acNi, acai, cm, cq, ck, cmcl = self.cyF_singleLin(a,m,q,k, mcl=mcl)
        elif self.lin_method == 'double':
            acNi, acai, cm, cq, cmB, ck, cmcl = self.cyF_doubleLin(a, m, q, mB, k, aT, mcl=mcl)
        else:
            print(f"ERROR: linearisation method '{self.lin_method}' has not been implemented yet.")
            return 0,0,0,0,0
        # Relative contribution of each source to the combined variance u(yF)^2.
        acontrNi = (self.uN * acNi)**2 / self.uyF**2
        acontrai = (ua * acai)**2 / self.uyF**2
        contrm = (um * cm)**2 / self.uyF**2
        contrq = (uq * cq)**2 / self.uyF**2
        contrk = (uk * ck)**2 / self.uyF**2

        x_n.append('av_Ni')
        yf_c.append(np.mean(np.absolute(acNi)))
        yf_contr.append(np.mean(acontrNi))
        x_n.append('min_Ni')
        yf_c.append(np.min(np.absolute(acNi)))
        yf_contr.append(np.min(acontrNi))
        x_n.append('max_Ni')
        yf_c.append(np.max(np.absolute(acNi)))
        yf_contr.append(np.max(acontrNi))
        x_n.append('all_Ni')
        yf_c.append(-1)
        yf_contr.append(np.sum(acontrNi))
        x_n.append('av_a')
        yf_c.append(np.mean(np.absolute(acai)))
        yf_contr.append(np.mean(acontrai))
        x_n.append('min_a')
        yf_c.append(np.min(np.absolute(acai)))
        yf_contr.append(np.min(acontrai))
        x_n.append('max_a')
        yf_c.append(np.max(np.absolute(acai)))
        yf_contr.append(np.max(acontrai))
        x_n.append('all_a')
        yf_c.append(-1)
        yf_contr.append(np.sum(acontrai))
        x_n.append('m')
        yf_c.append(cm)
        yf_contr.append(contrm)
        x_n.append('q')
        yf_c.append(cq)
        yf_contr.append(contrq)
        x_n.append('k')
        yf_c.append(ck)
        yf_contr.append(contrk)
        if self.lin_method == 'double':
            contrmB = (umB * cmB)**2 / self.uyF**2
            x_n.append('mB')
            yf_c.append(cmB)
            yf_contr.append(contrmB)
        if umcl is not None:
            contrmcl = (umcl * cmcl)**2 / self.uyF**2
            x_n.append('mcl')
            yf_c.append(cmcl)
            yf_contr.append(contrmcl)


        # ---- yD -------------------------------------------------------------
        # Same rows, same order: only the values are pushed, the labels in x_n
        # are reused.
        if self.lin_method == 'single':
            acNi, acai, cm, cq, ck, cmcl = self.cyD_singleLin(a,m,q,k, mcl=mcl)
        elif self.lin_method == 'double':
            acNi, acai, cm, cq, cmB, ck, cmcl = self.cyD_doubleLin(a, m, q, mB, k, aT, mcl=mcl)
        else:
            print(f"ERROR: linearisation method '{self.lin_method}' has not been implemented yet.")
            return 0,0,0,0,0
        acontrNi = (self.uN * acNi)**2 / self.uyD**2
        acontrai = (ua * acai)**2 / self.uyD**2
        contrm = (um * cm)**2 / self.uyD**2
        contrq = (uq * cq)**2 / self.uyD**2
        contrk = (uk * ck)**2 / self.uyD**2

        yd_c.append(np.mean(np.absolute(acNi)))
        yd_contr.append(np.mean(acontrNi))
        yd_c.append(np.min(np.absolute(acNi)))
        yd_contr.append(np.min(acontrNi))
        yd_c.append(np.max(np.absolute(acNi)))
        yd_contr.append(np.max(acontrNi))
        yd_c.append(-1)
        yd_contr.append(np.sum(acontrNi))
        yd_c.append(np.mean(np.absolute(acai)))
        yd_contr.append(np.mean(acontrai))
        yd_c.append(np.min(np.absolute(acai)))
        yd_contr.append(np.min(acontrai))
        yd_c.append(np.max(np.absolute(acai)))
        yd_contr.append(np.max(acontrai))
        yd_c.append(-1)
        yd_contr.append(np.sum(acontrai))
        yd_c.append(cm)
        yd_contr.append(contrm)
        yd_c.append(cq)
        yd_contr.append(contrq)
        yd_c.append(ck)
        yd_contr.append(contrk)
        if self.lin_method == 'double':
            contrmB = (umB * cmB)**2 / self.uyD**2
            yd_c.append(cmB)
            yd_contr.append(contrmB)
        if umcl is not None:
            contrmcl = (umcl * cmcl)**2 / self.uyD**2
            yd_c.append(cmcl)
            yd_contr.append(contrmcl)
        ##
        # `Xi` holds strings. Passing it through np.c_ with the numbers would
        # upcast the WHOLE array to a string dtype and silently turn the budget
        # into text, so the numeric columns are built on their own and the label
        # column is attached afterwards. Side effect: `Xi` is the last column.
        pdout = pd.DataFrame(np.c_[yf_c, yf_contr, yd_c, yd_contr],
                                     columns=['uyF_c', 'uyF_contribution', 'uyD_c', 'uyD_contribution'])
        pdout["Xi"] = x_n
        return pdout
    
    def cc_qc(self, a, k0, k1, k2, dss, uk0, uk1, uk2):
        """Uncertainty budget for an experimental spectrum (quadratic calibration).

        Called by the corresponding ``build_*`` at the end of the propagation,
        once ``uyF`` and ``uyD`` exist, because the contributions are
        normalised to them. Reach the result through
        :meth:`getContributions`; there is no need to call this yourself.

        Parameters
        ----------
        a, k0, k1, k2, dss, uk0, uk1, uk2 : see :meth:`build_qc`

        Returns
        -------
        pandas.DataFrame
            Columns ``['uyF_c', 'uyF_contribution', 'uyD_c',
            'uyD_contribution', 'Xi']``, one row per input quantity: the bin-wise
            groups ``Ni`` (count yields) and ``a`` (pulse amplitudes) are
            summarised as ``av/min/max/all_*``, while ``k0``, ``k1`` and
            ``k2`` get one row each.

        Notes
        -----
        ``all_Ni + all_a + k0 + k1 + k2`` is the complete budget and
        must come out as 1 -- a free check that the coefficients and
        ``u(yF)``/``u(yD)`` are mutually consistent. The ``av/min/max`` rows
        are descriptive only and must NOT be added to it.

        ``all_*`` carries no single sensitivity coefficient, so its ``*_c``
        entries are ``-1``, a not-applicable marker rather than a value.

        As in :meth:`cc_sim` the four numeric columns keep their ``float64``
        dtype -- ``Xi`` is attached after ``np.c_`` and so comes LAST. Select by
        column name, never by position, and do not cast.

        ``av_*``, ``min_*`` and ``max_*`` summarise the ABSOLUTE value of the
        bin-wise coefficients, so ``min <= av <= max`` always holds. The
        scalar rows (``m``, ``q``, ``k``, ``mB``, ``k0``, ``k1``, ``k2``) keep
        their SIGN, which is genuinely negative for some of them -- take the
        absolute value before plotting them on a shared axis.
        """
        x_n = []
        yf_c = []
        yf_contr = []
        yd_c = []
        yd_contr = []
        ##
        ua = self.fua(dss)
        # ---- yF -------------------------------------------------------------
        acNi, acai, ck0, ck1, ck2 = self.cyF_quadCalib(a, k0, k1, k2)
        # Relative contribution of each source to the combined variance u(yF)^2.
        acontrNi = (self.uN * acNi)**2 / self.uyF**2
        acontrai = (ua * acai)**2 / self.uyF**2
        contrk0 = (uk0 * ck0)**2 / self.uyF**2
        contrk1 = (uk1 * ck1)**2 / self.uyF**2
        contrk2 = (uk2 * ck2)**2 / self.uyF**2

        x_n.append('av_Ni')
        yf_c.append(np.mean(np.absolute(acNi)))
        yf_contr.append(np.mean(acontrNi))
        x_n.append('min_Ni')
        yf_c.append(np.min(np.absolute(acNi)))
        yf_contr.append(np.min(acontrNi))
        x_n.append('max_Ni')
        yf_c.append(np.max(np.absolute(acNi)))
        yf_contr.append(np.max(acontrNi))
        x_n.append('all_Ni')
        yf_c.append(-1)
        yf_contr.append(np.sum(acontrNi))
        x_n.append('av_a')
        yf_c.append(np.mean(np.absolute(acai)))
        yf_contr.append(np.mean(acontrai))
        x_n.append('min_a')
        yf_c.append(np.min(np.absolute(acai)))
        yf_contr.append(np.min(acontrai))
        x_n.append('max_a')
        yf_c.append(np.max(np.absolute(acai)))
        yf_contr.append(np.max(acontrai))
        x_n.append('all_a')
        yf_c.append(-1)
        yf_contr.append(np.sum(acontrai))
        x_n.append('k0')
        yf_c.append(ck0)
        yf_contr.append(contrk0)
        x_n.append('k1')
        yf_c.append(ck1)
        yf_contr.append(contrk1)
        x_n.append('k2')
        yf_c.append(ck2)
        yf_contr.append(contrk2)

        # ---- yD -------------------------------------------------------------
        # Same rows, same order: only the values are pushed, the labels in x_n
        # are reused.
        acNi, acai, ck0, ck1, ck2 = self.cyD_quadCalib(a, k0, k1, k2)
        acontrNi = (self.uN * acNi)**2 / self.uyD**2
        acontrai = (ua * acai)**2 / self.uyD**2
        contrk0 = (uk0 * ck0)**2 / self.uyD**2
        contrk1 = (uk1 * ck1)**2 / self.uyD**2
        contrk2 = (uk2 * ck2)**2 / self.uyD**2

        yd_c.append(np.mean(np.absolute(acNi)))
        yd_contr.append(np.mean(acontrNi))
        yd_c.append(np.min(np.absolute(acNi)))
        yd_contr.append(np.min(acontrNi))
        yd_c.append(np.max(np.absolute(acNi)))
        yd_contr.append(np.max(acontrNi))
        yd_c.append(-1)
        yd_contr.append(np.sum(acontrNi))
        yd_c.append(np.mean(np.absolute(acai)))
        yd_contr.append(np.mean(acontrai))
        yd_c.append(np.min(np.absolute(acai)))
        yd_contr.append(np.min(acontrai))
        yd_c.append(np.max(np.absolute(acai)))
        yd_contr.append(np.max(acontrai))
        yd_c.append(-1)
        yd_contr.append(np.sum(acontrai))
        yd_c.append(ck0)
        yd_contr.append(contrk0)
        yd_c.append(ck1)
        yd_contr.append(contrk1)
        yd_c.append(ck2)
        yd_contr.append(contrk2)
        ##
        # `Xi` holds strings. Passing it through np.c_ with the numbers would
        # upcast the WHOLE array to a string dtype and silently turn the budget
        # into text, so the numeric columns are built on their own and the label
        # column is attached afterwards. Side effect: `Xi` is the last column.
        pdout = pd.DataFrame(np.c_[yf_c, yf_contr, yd_c, yd_contr],
                            columns=['uyF_c', 'uyF_contribution', 'uyD_c', 'uyD_contribution'])
        pdout["Xi"] = x_n
        return pdout
    ##
    ##### Functions #####
    def noi(self, i):
        """Boolean mask selecting every bin **except** ``i`` ("not of index i").

        Used everywhere the LPU distinguishes the coefficient with respect to
        the quantity of the bin under study from the coefficients with respect
        to the quantities of all the other bins.
        """
        return self.ii!=i
    ## Sensitivity coefficients & Uncertanity calculation ##
    def cf(self):
        """Sensitivity coefficients of ``f_i`` w.r.t. the count yields.

        From ``f_i = (N_i/dy_i) / sum_j(N_j)`` (manuscript, table 4):

            c_Ni = ( sum_{k!=i} N_k ) / ( dy_i * (sum_j N_j)^2 )
            c_Nk = -    N_i           / ( dy_i * (sum_j N_j)^2 )

        Note that ``c_Nk`` depends on ``i`` only (not on ``k``): adding one
        count to *any* other bin dilutes ``f_i`` by the same amount, which is
        why a single value per ``i`` is enough.

        Returns
        -------
        acNi : numpy.ndarray
            ``df_i/dN_i``, shape ``(M,)``.
        acNk : numpy.ndarray
            ``df_i/dN_k`` for any ``k != i``, shape ``(M,)``.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for u(f(y))")
        def cNi(i): return (np.sum(self.aN[self.noi(i)])) / (self.ady[i] * (np.sum(self.aN))**2)
        def cNk(i): return (-self.aN[i]) / (self.ady[i] * (np.sum(self.aN))**2)
        acNi = np.zeros(self.ii.shape[0])
        acNk = np.zeros(self.ii.shape[0])
        for i in self.ii:
            acNi[i] = cNi(i)
            acNk[i] = cNk(i)
        return acNi, acNk

    def fua(self, dss):
        """Standard uncertainty of the pulse amplitude from a rectangular pdf.

        ``u(a) = dss / (2*sqrt(3))``, where ``dss`` is the *full width* of the
        interval (digital sampling sensitivity, or the acquisition bin width);
        the half-width is ``dss/2`` and the standard deviation of a rectangular
        distribution is half-width/sqrt(3) (manuscript, table 3; JCGM 100:2008, 4.3.7).
        """
        return dss / (2 * np.sqrt(3)) # According to Rectangular distribution

    def fuf(self):
        """Standard uncertainty of the frequency distribution ``f(y)``.

        Combines the counting-statistics contribution of the bin itself with
        those of all the other bins (they all enter through the normalisation
        ``sum_j N_j``)::

            u(f_i)^2 = (u(N_i) * c_Ni)^2 + sum_{k!=i} (u(N_k) * c_Nk)^2

        Returns
        -------
        numpy.ndarray
            ``u(f_i)``, shape ``(M,)``.
        """
        if self.verbose > 0: print("Calculating -> u(f(y))")
        cNi, cNk = self.cf()
        auNi = (self.uN * cNi)**2
        uf = np.zeros(self.af.shape)
        for i in self.ii:
            # cNk[i] is a scalar here: as noted in cf(), the coefficient w.r.t.
            # the other bins does not depend on which other bin it is.
            uf[i] = np.sqrt(auNi[i] + np.sum((self.uN[self.noi(i)] * cNk[i])**2))
        return uf
    ## Simulations ##
    def cyF_sim(self):
        """Sensitivity coefficients of ``yF`` for a simulated spectrum (manuscript, table 4)."""
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for yF")
        acNi = (self.ay * np.sum(self.aN) - np.sum(self.ay * self.aN)) / ((np.sum(self.aN))**2)
        return acNi

    def cd_sim(self):
        """Sensitivity coefficients of ``d_i`` (simulation).

        Returns
        -------
        acNi : numpy.ndarray
            Same-bin coefficients, shape ``(M,)``.
        mcNk : numpy.ndarray
            Other-bin coefficients, shape ``(M, M)``; row ``i`` holds
            ``dd_i/dN_k`` for every ``k``, and is zeroed at ``k = i`` by the
            ``noi(i)`` mask.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for u(d(y))")
        def cNi(i): return (self.ay[i] * np.sum(self.ay[self.noi(i)] * self.aN[self.noi(i)])) / (self.ady[i] * ((np.sum(self.ay * self.aN))**2))
        def cNk(i): return - (self.ay * self.ay[i] * self.aN[i]) / (self.ady[i] * ((np.sum(self.ay * self.aN))**2))
        acNi = np.zeros(self.ii.shape)
        mcNk = np.zeros((self.ii.shape[0], self.ii.shape[0]))
        for i in self.ii:
            acNi[i] = cNi(i)
            mcNk[i,:] = cNk(i)
        return acNi, mcNk

    def cyD_sim(self):
        """Sensitivity coefficients of ``yD`` for a simulated spectrum (manuscript, table 4)."""
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for yD")
        acNi = ((self.ay**2) - self.ay * self.yD) / (np.sum(self.ay * self.aN))
        return acNi
    ##
    def fuyFD_sim(self, yType):
        """Combined standard uncertainty of ``yF`` or ``yD`` for a simulation.

        Parameters
        ----------
        yType : {'yF', 'yD'}
            Which mean lineal energy to compute. Anything other than ``'yD'``
            is treated as ``'yF'``.

        Returns
        -------
        uyFD : float
            ``u(yF)`` or ``u(yD)``, with counting statistics as the only source.
        nueff : int
            Always ``0``. **The degree of freedom calculation is under
            development** and has been lifted out of the code; see
            ``dev-docs/degrees_of_freedom_development_notes.md``. ``0`` is not
            a plausible value for any real budget, so code that tries to use
            it fails loudly rather than quoting a wrong coverage factor.
        """
        if self.verbose > 0: print(f"Calculating -> u({yType}) (Simulation)")
        cfun = self.cyD_sim if yType == 'yD' else self.cyF_sim
        cNi = cfun()
        uyFD = np.sqrt(np.sum((self.uN * cNi)**2))
        # Degree of freedom calculation under development.
        # The Welch-Satterthwaite nu_eff is not computed: it is reported as 0,
        # which is not a plausible result for any real budget, so anything that
        # tries to use it fails loudly instead of quoting a wrong coverage
        # factor. The derivation, the code as it stood and the open questions
        # are kept in dev-docs/degrees_of_freedom_development_notes.md.
        nueff = 0
        return uyFD, nueff

    def fud_sim(self):
        """Standard uncertainty of the dose distribution ``d(y)`` (simulation).

        Combines the same-bin and all the other-bin contributions of
        :meth:`cd_sim`. Bins with ``d_i = 0`` (empty bins) are assigned a null
        uncertainty rather than a spurious value.

        Returns
        -------
        numpy.ndarray
            ``u(d_i)``, shape ``(M,)``.
        """
        if self.verbose > 0: print("Calculating -> u(d(y)) (Simulation)")
        # Tile u(N) into an (M, M) matrix so that it can be multiplied
        # element-wise with the (M, M) matrix of the other-bin coefficients.
        muN_row = np.zeros((1,self.uN.shape[0]))
        muN_row[0,:] = self.uN
        muN = np.repeat(muN_row, self.uN.shape[0], axis=0)
        ud = np.zeros(self.ad.shape)
        cNi, mcNk = self.cd_sim()
        auNi = (self.uN * cNi)**2
        muNk = (muN * mcNk)**2
        for i in self.ii:
            ud[i] = np.sqrt(auNi[i] +
                            np.sum(muNk[i,self.noi(i)])) if self.ad[i] > 0 else 0
        return ud
    ## Single Linearisation ##
    # Measurement function: y_i = k * (m * a_i + q) / mcl
    #   (manuscript, table 5).
    # The mean chord/path length mcl is OPTIONAL: it belongs in the model only
    # when the calibration was done in deposited energy. With mcl=None the
    # division is not made and the coefficients are those of the plain
    # y_i = k * (m * a_i + q) -- see "The mean chord/path length" in the module
    # docstring.
    # Coefficients below are exactly those of the manuscript, table 5.
    def cyF_singleLin(self, a, m, q, k, mcl=None):
        """Sensitivity coefficients of ``yF``, single linearisation (manuscript, table 5).

        Returns
        -------
        acNi : numpy.ndarray
            ``dyF/dN_i``.
        acai : numpy.ndarray
            ``dyF/da_i``.
        cm : float
            ``dyF/dm``.
        cq : float
            ``dyF/dq``.
        ck : float
            ``dyF/dk``.
        cmcl : float
            Coefficient w.r.t. the mean chord/path length ``mcl`` (``lbar``);
            ``0`` when ``mcl`` is not given, which is the manuscript's
            ``c_lbar = 0`` -- the case where ``u(lbar)`` is already inside
            ``u(k)``. See "The mean chord/path length" in the module docstring.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for yF")
        Kl = k if mcl is None else k / mcl
        acNi = self.cyF_sim()
        acai = Kl * m * self.aN / np.sum(self.aN)
        cm = Kl * np.sum(a * self.aN) / np.sum(self.aN)
        cq = Kl
        ck = self.yF / k
        cmcl = 0.0 if mcl is None else - self.yF / mcl
        return acNi, acai, cm, cq, ck, cmcl

    def cd_singleLin(self, a, m, q, k, mcl=None):
        """Sensitivity coefficients of ``d_i``, single linearisation (manuscript, table 5).

        Note that ``dd_i/dk = 0`` and ``dd_i/dmcl = 0``: both the calibration
        coefficient and the mean chord/path length cancel out of
        ``d_i = (y_i/yF) f_i``, because each multiplies ``y_i`` and ``yF``
        alike. ``ck`` and ``cmcl`` are nevertheless returned (as the scalar
        ``0``) to keep the signature uniform with the other branches.

        Parameters
        ----------
        a : numpy.ndarray
            Pulse amplitudes, shape ``(M,)``.
        m, q, k : float or numpy.ndarray
            Coefficients. Arrays are accepted (one value per bin) as well as
            scalars, which are broadcast to arrays internally.
        mcl : float, optional
            Mean chord/path length. It still enters the OTHER coefficients
            through ``K_l = k/mcl``, even though its own coefficient is 0.
            ``None`` (default) gives ``K_l = k``. See "The mean chord/path
            length" in the module docstring.

        Returns
        -------
        acNi, mcNk : numpy.ndarray
            Same-bin and other-bin coefficients w.r.t. ``N``.
        acai, mcak : numpy.ndarray
            Same-bin and other-bin coefficients w.r.t. ``a``.
        acm, acq : numpy.ndarray
            Coefficients w.r.t. ``m`` and ``q``, one per bin.
        ck, cmcl : int
            Always ``0`` (see above).
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for u(d(y))")
        ## cNi and cNk are the same as for simulations
        acNi, mcNk = self.cd_sim()
        # Accept m, q, k either as scalars or already as per-bin arrays.
        if not isinstance(m, np.ndarray): m = np.zeros(a.shape) + m
        if not isinstance(q, np.ndarray): q = np.zeros(a.shape) + q
        if not isinstance(k, np.ndarray): k = np.zeros(a.shape) + k
        Kl = k if mcl is None else k / mcl
        def cai(i): return self.ad[i] * Kl[i] * m[i] * (1 / self.ay[i] - self.aN[i] / np.sum(self.ay * self.aN))
        # NB in cak the coefficients are indexed with i, not k. For a
        # single-gain acquisition m and k are the same for every bin, so this
        # is exact; for a model with a per-bin slope it would have to be
        # indexed on k instead.
        def cak(i): return - self.ad[i] * Kl[i] * m[i] * self.aN / np.sum(self.ay * self.aN) # k-elements kept in array form.
        def cm(i): return self.ad[i] * Kl[i] * (a[i] / self.ay[i] - np.sum(a * self.aN) / np.sum(self.ay * self.aN))
        def cq(i): return self.ad[i] * Kl[i] * (1 / self.ay[i] - 1 / self.yF)
        # Both the calibration coefficient and the mean chord/path length
        # scale the whole lineal-energy axis, and d_i is normalised by that
        # same axis, so both cancel exactly: c_k = c_lbar = 0 for d_i,
        # whether or not mcl was supplied (manuscript, table 5, d_i block).
        ck = 0
        cmcl = 0
        acai = np.zeros(self.ii.shape)
        acm = np.zeros(self.ii.shape)
        acq = np.zeros(self.ii.shape)
        mcak = np.zeros((self.ii.shape[0], self.ii.shape[0]))
        for i in self.ii:
            acai[i] = cai(i)
            acm[i] = cm(i)
            acq[i] = cq(i)
            mcak[i,:] = cak(i)
        return acNi, mcNk, acai, mcak, acm, acq, ck, cmcl

    def cyD_singleLin(self, a, m, q, k, mcl=None):
        """Sensitivity coefficients of ``yD``, single linearisation (manuscript, table 5).

        Returns
        -------
        acNi : numpy.ndarray
            ``dyD/dN_i``.
        acai : numpy.ndarray
            ``dyD/da_i``.
        cm : float
            ``dyD/dm``.
        cq : float
            ``dyD/dq``.
        ck : float
            ``dyD/dk``.
        cmcl : float
            Coefficient w.r.t. the mean chord/path length ``mcl`` (``lbar``);
            ``0`` when ``mcl`` is not given, which is the manuscript's
            ``c_lbar = 0`` -- the case where ``u(lbar)`` is already inside
            ``u(k)``. See "The mean chord/path length" in the module docstring.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for yD")
        Kl = k if mcl is None else k / mcl
        ## cNi are the same as for simulations
        acNi = self.cyD_sim()
        acai = Kl * m * self.aN * (2*self.ay - self.yD) / np.sum(self.ay * self.aN)
        cm = Kl * np.sum((2*self.ay - self.yD) * a * self.aN) / np.sum(self.ay * self.aN)
        cq = Kl * (2 - self.yD / self.yF)
        ck = self.yD / k
        cmcl = 0.0 if mcl is None else - self.yD / mcl
        return acNi, acai, cm, cq, ck, cmcl
    ##
    def fuyFD_singleLin(self, yType, a, m, q, k,
                            ua, um, uq, uk,
                            mcl=None, umcl=None):
        """Combined standard uncertainty of ``yF`` or ``yD``, single linearisation.

        Applies the LPU (manuscript, eq. (9); JCGM 100:2008, 5.1.2) by summing in
        quadrature the
        contributions of ``N``, ``a``, ``m``, ``q`` and ``k``.

        Parameters
        ----------
        yType : {'yF', 'yD'}
            Which mean lineal energy. Anything other than ``'yD'`` gives ``yF``.
        a, m, q, k : see :meth:`build_sl`
        ua, um, uq, uk : float
            Standard uncertainties of ``a``, ``m``, ``q``, ``k``. ``ua`` is the
            value already converted from ``dss`` by :meth:`fua`.
        mcl, umcl : float, optional
            Mean chord/path length (``lbar`` in the manuscript) and its
            standard uncertainty, which has a rectangular pdf. **Pass them only
            when the calibration was carried out in DEPOSITED ENERGY**, so that
            the conversion ``y = eps/lbar`` is still to be made here and
            ``u(lbar)`` is not accounted for anywhere else. When the detector
            was calibrated directly in LINEAL ENERGY -- the more common case --
            ``u(lbar)`` is already folded into ``u(k)``, and passing it here
            would count it twice: leave both at ``None`` (the default), which
            is the manuscript's ``c_lbar = 0``. With both unset, every result
            is exactly what it was before this quantity existed.

        Returns
        -------
        uyFD : float
            ``u(yF)`` or ``u(yD)``.
        nueff : int
            Always ``0``. **The degree of freedom calculation is under
            development** and has been lifted out of the code; see
            ``dev-docs/degrees_of_freedom_development_notes.md``. ``0`` is not
            a plausible value for any real budget, so code that tries to use
            it fails loudly rather than quoting a wrong coverage factor.
        """
        if self.verbose > 0: print(f"Calculating -> u({yType}) (Single linearisation)")
        cfun = self.cyD_singleLin if yType == 'yD' else self.cyF_singleLin
        cNi, cai, cm, cq, ck, cmcl = cfun(a=a, m=m, q=q, k=k, mcl=mcl)
        if umcl is None: umcl = 0.0
        uyFD = np.sqrt(np.sum((self.uN * cNi)**2) +
                        np.sum((ua * cai)**2) +
                        (um * cm)**2 +
                        (uq * cq)**2 +
                        (uk * ck)**2 + 
                        (umcl * cmcl)**2)
        # Degree of freedom calculation under development.
        # The Welch-Satterthwaite nu_eff is not computed: it is reported as 0,
        # which is not a plausible result for any real budget, so anything that
        # tries to use it fails loudly instead of quoting a wrong coverage
        # factor. The derivation, the code as it stood and the open questions
        # are kept in dev-docs/degrees_of_freedom_development_notes.md.
        nueff = 0
        return uyFD, nueff

    def fud_singleLin(self, a, m, q, k,
                            ua, um, uq, uk,
                            mcl=None, umcl=None):
        """Standard uncertainty of ``d(y)``, single linearisation.

        Per bin, combines in quadrature: the same-bin and other-bin
        contributions of ``f`` and ``a``, plus ``m``, ``q`` and ``k``. The
        ``k`` term is identically zero (``ck = 0``, see :meth:`cd_singleLin`).
        Empty bins (``d_i = 0``) are assigned a null uncertainty.

        Parameters
        ----------
        a, m, q, k : see :meth:`build_sl`
        ua : float or numpy.ndarray
            Standard uncertainty of the pulse amplitude. A scalar is broadcast
            to one value per bin.
        um, uq, uk : float
            Standard uncertainties of ``m``, ``q`` and ``k``.
        mcl, umcl : float, optional
            Mean chord/path length (``lbar`` in the manuscript) and its
            standard uncertainty, which has a rectangular pdf. **Pass them only
            when the calibration was carried out in DEPOSITED ENERGY**, so that
            the conversion ``y = eps/lbar`` is still to be made here and
            ``u(lbar)`` is not accounted for anywhere else. When the detector
            was calibrated directly in LINEAL ENERGY -- the more common case --
            ``u(lbar)`` is already folded into ``u(k)``, and passing it here
            would count it twice: leave both at ``None`` (the default), which
            is the manuscript's ``c_lbar = 0``. With both unset, every result
            is exactly what it was before this quantity existed.

        Returns
        -------
        numpy.ndarray
            ``u(d_i)``, shape ``(M,)``.
        """
        if self.verbose > 0: print("Calculating -> u(d(y)) (Single linearisation)")
        # Tile u(N) and u(a) into (M, M) matrices, to be multiplied
        # element-wise with the other-bin coefficient matrices.
        muN_row = np.zeros((1,self.uN.shape[0]))
        muN_row[0,:] = self.uN
        muN = np.repeat(muN_row, self.uN.shape[0], axis=0)
        ud = np.zeros(self.ad.shape)
        if not isinstance(ua, np.ndarray):
            ua = np.repeat(ua, self.uN.shape[0])
        mua_row = np.zeros((1, ua.shape[0]))
        mua_row[0,:] = ua
        mua = np.repeat(mua_row, ua.shape[0], axis=0)
        cNi, mcNk, cai, mcak, cmi, cqi, ck, cmcl = self.cd_singleLin(a=a, m=m, q=q, k=k, mcl=mcl)
        auNi = (self.uN * cNi)**2
        muNk = (muN * mcNk)**2
        auai = (ua * cai)**2
        muak = (mua * mcak)**2
        aumi = (um * cmi)**2
        auqi = (uq * cqi)**2
        if umcl is None: umcl = 0.0
        for i in self.ii:
            ud[i] = np.sqrt(auNi[i] +
                            np.sum(muNk[i,self.noi(i)]) +
                            auai[i] +
                            np.sum(muak[i,self.noi(i)]) +
                            aumi[i] +
                            auqi[i] +
                            (uk * ck)**2 +
                            (umcl * cmcl)**2) if self.ad[i] > 0 else 0
        return ud
    ## Double Linearisation ##
    # Measurement function (manuscript, table 6): two straight lines joined
    # continuously at the transition amplitude aT. Bins with a <= aT belong to
    # subset A (slope m), bins with a > aT to subset B (slope mB). The boolean
    # masks (a <= aT) / (a > aT) act as the indicator functions of the two
    # subsets, so each term automatically vanishes outside its own subset.
    # As for the single linearisation, the mean chord/path length mcl divides
    # the whole measurement function and is OPTIONAL; with mcl=None nothing
    # changes.
    # Coefficients below are exactly those of the manuscript, table 6.
    def cyF_doubleLin(self, a, m, q, mB, k, aT, mcl=None):
        """Sensitivity coefficients of ``yF``, double linearisation (manuscript, table 6).

        Returns
        -------
        acNi : numpy.ndarray
            ``dyF/dN_i`` (unchanged by the linearisation model).
        acai : numpy.ndarray
            ``dyF/da_i``
        cm : float
            ``dyF/dm``. Bins in B still depend on ``m`` through the continuity
            term ``(m - mB) * aT``, hence the ``aT`` contribution.
        cq : float
            ``dyF/dq``.
        cmB : float
            ``dyF/dmB``.
        ck : float
            ``dyF/dk``.
        cmcl : float
            Coefficient w.r.t. the mean chord/path length ``mcl`` (``lbar``);
            ``0`` when ``mcl`` is not given, which is the manuscript's
            ``c_lbar = 0`` -- the case where ``u(lbar)`` is already inside
            ``u(k)``. See "The mean chord/path length" in the module docstring.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for yF")
        Kl = k if mcl is None else k / mcl
        acNi = self.cyF_sim()
        acai = Kl * self.aN / np.sum(self.aN) * (m * (a <= aT) + mB * (a > aT))
        cm = Kl  / np.sum(self.aN) * np.sum((a * (a <= aT) + aT * (a > aT)) * self.aN)
        cmB = Kl  / np.sum(self.aN) * np.sum((a - aT) * self.aN * (a > aT))
        cq = Kl
        ck = self.yF / k
        cmcl = 0.0 if mcl is None else - self.yF / mcl
        return acNi, acai, cm, cq, cmB, ck, cmcl

    def cd_doubleLin(self, a, m, q, mB, k, aT, mcl=None):
        """Sensitivity coefficients of ``d_i``, double linearisation (manuscript, table 6).

        Same structure as :meth:`cd_singleLin`, with the slope selected per bin
        and with the extra ``mB`` coefficient. As in the single-linearisation
        case ``dd_i/dk = 0`` and ``dd_i/dmcl = 0``.

        Parameters
        ----------
        a, m, q, mB, k, aT : see :meth:`build_dl`
        mcl : float, optional
            Mean chord/path length. It still enters the other coefficients
            through ``K_l = k/mcl``, even though its own coefficient is 0.
            ``None`` (default) gives ``K_l = k``.

        Returns
        -------
        acNi, mcNk : numpy.ndarray
            Same-bin and other-bin coefficients w.r.t. ``N``.
        acai, mcak : numpy.ndarray
            Same-bin and other-bin coefficients w.r.t. ``a``.
        acm, acq, acmB : numpy.ndarray
            Coefficients w.r.t. ``m``, ``q`` and ``mB``, one per bin.
        ck : int
            Always ``0``.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for u(d(y))")
        Kl = k if mcl is None else k / mcl
        ## cNi and cNk are the same as for simulations
        acNi, mcNk = self.cd_sim()
        def cai(i): return Kl * self.ad[i] * (1 / self.ay[i] - self.aN[i] / np.sum(self.ay * self.aN)) * (m * (a[i] <= aT) + mB * (a[i] > aT))
        def cak(i): return - Kl * self.ad[i] * self.aN / np.sum(self.ay * self.aN) * (m * (a <= aT) + mB * (a > aT)) # k-elements kept in array form.
        def cm(i): return Kl * self.ad[i] * ((a[i] * (a[i] <= aT) + aT * (a[i] > aT)) / self.ay[i] - np.sum((a * (a <= aT) + aT * (a > aT)) * self.aN) / np.sum(self.ay * self.aN))
        def cmB(i): return Kl * self.ad[i] * (((a[i] - aT) * (a[i] > aT)) / self.ay[i] - np.sum((a - aT) * (a > aT) * self.aN) / np.sum(self.ay * self.aN))
        def cq(i): return Kl * self.ad[i] * (1 / self.ay[i] - 1 / self.yF)
        # c_k = c_lbar = 0 for d_i: both scale the lineal-energy axis that
        # d_i is normalised by, so both cancel (manuscript, table 6, d_i
        # block). True whether or not mcl was supplied.
        ck = 0
        cmcl = 0
        acai = np.zeros(self.ii.shape)
        acm = np.zeros(self.ii.shape)
        acmB = np.zeros(self.ii.shape)
        acq = np.zeros(self.ii.shape)
        mcak = np.zeros((self.ii.shape[0], self.ii.shape[0]))
        for i in self.ii:
            acai[i] = cai(i)
            acm[i] = cm(i)
            acmB[i] = cmB(i)
            acq[i] = cq(i)
            mcak[i,:] = cak(i)
        return acNi, mcNk, acai, mcak, acm, acq, acmB, ck, cmcl

    def cyD_doubleLin(self, a, m, q, mB, k, aT, mcl=None):
        """Sensitivity coefficients of ``yD``, double linearisation (manuscript, table 6).

        Returns
        -------
        acNi, acai : numpy.ndarray
            Coefficients w.r.t. ``N_i`` and ``a_i``.
        cm, cq, cmB, ck : float
            Coefficients w.r.t. ``m``, ``q``, ``mB`` and ``k``.
        cmcl : float
            Coefficient w.r.t. the mean chord/path length ``mcl`` (``lbar``);
            ``0`` when ``mcl`` is not given, which is the manuscript's
            ``c_lbar = 0`` -- the case where ``u(lbar)`` is already inside
            ``u(k)``. See "The mean chord/path length" in the module docstring.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for yD")
        Kl = k if mcl is None else k / mcl
        acNi = self.cyD_sim()
        acai = Kl / np.sum(self.ay * self.aN) * (2 * self.ay - self.yD) * self.aN * (m * (a <= aT) + mB * (a > aT))
        cm = Kl / np.sum(self.ay * self.aN) * np.sum((2 * self.ay - self.yD) * self.aN * (a * (a <= aT) + aT * (a > aT)))
        cmB = Kl / np.sum(self.ay * self.aN) * np.sum((2 * self.ay - self.yD) * self.aN * ((a - aT) * (a > aT)))
        cq = Kl * (2 - self.yD / self.yF)
        ck = self.yD / k
        cmcl = 0.0 if mcl is None else - self.yD / mcl
        return acNi, acai, cm, cq, cmB, ck, cmcl
    ##
    def fuyFD_doubleLin(self, yType, a, m, q, mB, aT, k,
                            ua, um, uq, umB, uk,
                            mcl=None, umcl=None):
        """Combined standard uncertainty of ``yF`` or ``yD``, double linearisation.

        Same as :meth:`fuyFD_singleLin` with the additional ``mB`` term.

        Parameters
        ----------
        yType : {'yF', 'yD'}
            Which mean lineal energy. Anything other than ``'yD'`` gives ``yF``.
        a, m, q, mB, aT, k : see :meth:`build_dl`
        ua, um, uq, umB, uk : float
            Standard uncertainties of the corresponding input quantities.
        mcl, umcl : float, optional
            Mean chord/path length (``lbar`` in the manuscript) and its
            standard uncertainty, which has a rectangular pdf. **Pass them only
            when the calibration was carried out in DEPOSITED ENERGY**, so that
            the conversion ``y = eps/lbar`` is still to be made here and
            ``u(lbar)`` is not accounted for anywhere else. When the detector
            was calibrated directly in LINEAL ENERGY -- the more common case --
            ``u(lbar)`` is already folded into ``u(k)``, and passing it here
            would count it twice: leave both at ``None`` (the default), which
            is the manuscript's ``c_lbar = 0``. With both unset, every result
            is exactly what it was before this quantity existed.

        Returns
        -------
        uyFD : float
            ``u(yF)`` or ``u(yD)``.
        nueff : int
            Always ``0``. **The degree of freedom calculation is under
            development** and has been lifted out of the code; see
            ``dev-docs/degrees_of_freedom_development_notes.md``. ``0`` is not
            a plausible value for any real budget, so code that tries to use
            it fails loudly rather than quoting a wrong coverage factor.
        """
        if self.verbose > 0: print(f"Calculating -> u({yType}) (Double linearisation)")
        cfun = self.cyD_doubleLin if yType == 'yD' else self.cyF_doubleLin
        cNi, cai, cm, cq, cmB, ck, cmcl = cfun(a=a, m=m, q=q, mB=mB, k=k, aT=aT, mcl=mcl)
        if umcl is None: umcl = 0.0
        uyFD = np.sqrt(np.sum((self.uN * cNi)**2) +
                        np.sum((ua * cai)**2) +
                        (um * cm)**2 +
                        (umB * cmB)**2 +
                        (uq * cq)**2 +
                        (uk * ck)**2 +
                        (umcl * cmcl)**2)
        # Degree of freedom calculation under development.
        # The Welch-Satterthwaite nu_eff is not computed: it is reported as 0,
        # which is not a plausible result for any real budget, so anything that
        # tries to use it fails loudly instead of quoting a wrong coverage
        # factor. The derivation, the code as it stood and the open questions
        # are kept in dev-docs/degrees_of_freedom_development_notes.md.
        nueff = 0
        return uyFD, nueff

    def fud_doubleLin(self, a, m, q, mB, k, aT,
                            ua, um, uq, umB, uk,
                            mcl=None, umcl=None):
        """Standard uncertainty of ``d(y)``, double linearisation.

        Same as :meth:`fud_singleLin` with the additional ``mB`` term. Empty
        bins (``d_i = 0``) are assigned a null uncertainty.

        Parameters
        ----------
        a, m, q, mB, k, aT : see :meth:`build_dl`
        ua : float or numpy.ndarray
            Standard uncertainty of the pulse amplitude (scalar is broadcast).
        um, uq, umB, uk : float
            Standard uncertainties of ``m``, ``q``, ``mB`` and ``k``.
        mcl, umcl : float, optional
            Mean chord/path length (``lbar`` in the manuscript) and its
            standard uncertainty, which has a rectangular pdf. **Pass them only
            when the calibration was carried out in DEPOSITED ENERGY**, so that
            the conversion ``y = eps/lbar`` is still to be made here and
            ``u(lbar)`` is not accounted for anywhere else. When the detector
            was calibrated directly in LINEAL ENERGY -- the more common case --
            ``u(lbar)`` is already folded into ``u(k)``, and passing it here
            would count it twice: leave both at ``None`` (the default), which
            is the manuscript's ``c_lbar = 0``. With both unset, every result
            is exactly what it was before this quantity existed.

        Returns
        -------
        numpy.ndarray
            ``u(d_i)``, shape ``(M,)``.
        """
        if self.verbose > 0: print("Calculating -> u(d(y)) (Double linearisation)")
        muN_row = np.zeros((1,self.uN.shape[0]))
        muN_row[0,:] = self.uN
        muN = np.repeat(muN_row, self.uN.shape[0], axis=0)
        ud = np.zeros(self.ad.shape)
        if not isinstance(ua, np.ndarray):
            ua = np.repeat(ua, self.uN.shape[0])
        mua_row = np.zeros((1, ua.shape[0]))
        mua_row[0,:] = ua
        mua = np.repeat(mua_row, ua.shape[0], axis=0)
        cNi, mcNk, cai, mcak, cmi, cqi, cmBi, ck, cmcl = self.cd_doubleLin(a=a, m=m, q=q, mB=mB, k=k, aT=aT, mcl=mcl)
        auNi = (self.uN * cNi)**2
        muNk = (muN * mcNk)**2
        auai = (ua * cai)**2
        muak = (mua * mcak)**2
        aumi = (um * cmi)**2
        auqi = (uq * cqi)**2
        aumBi = (umB * cmBi)**2
        if umcl is None: umcl = 0.0
        for i in self.ii:
            ud[i] = np.sqrt(auNi[i] +
                            np.sum(muNk[i,self.noi(i)]) +
                            auai[i] +
                            np.sum(muak[i,self.noi(i)]) +
                            aumi[i] +
                            auqi[i] +
                            aumBi[i] +
                            (uk * ck)**2 +
                            (umcl * cmcl)**2) if self.ad[i] > 0 else 0
        return ud
    ## Quadratic Calibration ##
    # Measurement function: y_i = k0 + k1 * a_i + k2 * a_i**2 .
    # These coefficients are NOT tabulated in the paper: they are derived with
    # the paper's method and verified against a numerical Jacobian in
    # tests/test_gum_coefficients.py, which is what stands in for a table here.
    def cyF_quadCalib(self, a, k0, k1, k2):
        """Sensitivity coefficients of ``yF``, quadratic calibration.

        not tabulated in the paper; derived with its method.

        Parameters
        ----------
        a : numpy.ndarray
            Pulse amplitudes, shape ``(M,)``.
        k0, k1, k2 : float
            Calibration coefficients of ``y_i = k0 + k1*a_i + k2*a_i**2``.

        Returns
        -------
        acNi : numpy.ndarray
            ``dyF/dN_i``. Identical to the simulated case: ``yF`` depends on the
            counts only through their own normalisation, whatever maps ``a`` to
            ``y``, so :meth:`cyF_sim` is reused.
        acai : numpy.ndarray
            ``dyF/da_i``. Carries the local slope ``dy/da = k1 + 2*k2*a_i``,
            which -- unlike the linear branches -- varies from bin to bin.
        ck0 : float
            ``dyF/dk0``. Exactly 1: shifting every ``y_i`` by the same amount
            shifts their count-weighted mean by that amount.
        ck1 : float
            ``dyF/dk1``.
        ck2 : float
            ``dyF/dk2``.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for yF")
        acNi = self.cyF_sim()
        acai = (2 * k2 * a + k1) * self.aN / np.sum(self.aN)
        ck0 = 1
        ck1 = np.sum(a * self.aN) / np.sum(self.aN)
        ck2 = np.sum(a**2 * self.aN) / np.sum(self.aN)
        return acNi, acai, ck0, ck1, ck2

    def cd_quadCalib(self, a, k0, k1, k2):
        """Sensitivity coefficients of ``d_i``, quadratic calibration.

        not tabulated in the paper; derived with its method.

        Parameters
        ----------
        a : numpy.ndarray
            Pulse amplitudes, shape ``(M,)``.
        k0, k1, k2 : float or numpy.ndarray
            Coefficients. Arrays are accepted (one value per bin) as well as
            scalars, which are broadcast to arrays internally.

        Returns
        -------
        acNi, mcNk : numpy.ndarray
            Same-bin and other-bin coefficients w.r.t. ``N``.
        acai, mcak : numpy.ndarray
            Same-bin and other-bin coefficients w.r.t. ``a``.
        ack0, ack1, ack2 : numpy.ndarray
            Coefficients w.r.t. ``k0``, ``k1``, and ``k2``, one per bin.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for u(d(y))")
        ## cNi and cNk are the same as for simulations
        acNi, mcNk = self.cd_sim()
        # Accept k0, k1, k2 either as scalars or already as per-bin arrays.
        if not isinstance(k0, np.ndarray): k0 = np.zeros(a.shape) + k0
        if not isinstance(k1, np.ndarray): k1 = np.zeros(a.shape) + k1
        if not isinstance(k2, np.ndarray): k2 = np.zeros(a.shape) + k2
        # Functions indexed on the 'i' of d_i for which the coefficients are being calculated.
        def cai(i): return self.ad[i] * (2 * k2[i] * a[i] + k1[i]) * (1 / self.ay[i] - self.aN[i] / np.sum(self.ay * self.aN))
        # NB cak carries the slope of the PERTURBED bin k, not of bin i: the
        # factor (2*k2*a + k1) is kept as a FULL ARRAY, so element k holds
        # dy_k/da_k. This differs from the linear branches, where dy/da = k*m is
        # identical in every bin and indexing on i or k makes no difference. In
        # this model
        #     dy_k/da_k = k1 + 2*k2*a_k
        # depends on the amplitude, so it varies from bin to bin even when k0,
        # k1 and k2 are single-gain scalars.
        def cak(i): return - self.ad[i] * (2 * k2 * a + k1) * self.aN / np.sum(self.ay * self.aN) # k-elements kept in array form.
        def ck2(i): return self.ad[i] * (a[i]**2 / self.ay[i] - np.sum((a**2) * self.aN) / np.sum(self.ay * self.aN))
        def ck1(i): return self.ad[i] * (a[i] / self.ay[i] - np.sum(a * self.aN) / np.sum(self.ay * self.aN))
        def ck0(i): return self.ad[i] * (1 / self.ay[i] - 1 / self.yF)
        acai = np.zeros(self.ii.shape)
        ack0 = np.zeros(self.ii.shape)
        ack1 = np.zeros(self.ii.shape)
        ack2 = np.zeros(self.ii.shape)
        mcak = np.zeros((self.ii.shape[0], self.ii.shape[0]))
        for i in self.ii:
            acai[i] = cai(i)
            ack0[i] = ck0(i)
            ack1[i] = ck1(i)
            ack2[i] = ck2(i)
            mcak[i,:] = cak(i)
        return acNi, mcNk, acai, mcak, ack0, ack1, ack2

    def cyD_quadCalib(self, a, k0, k1, k2):
        """Sensitivity coefficients of ``yD``, quadratic calibration.

        not tabulated in the paper; derived with its method.

        Parameters
        ----------
        a : numpy.ndarray
            Pulse amplitudes, shape ``(M,)``.
        k0, k1, k2 : float
            Calibration coefficients of ``y_i = k0 + k1*a_i + k2*a_i**2``.

        Returns
        -------
        acNi : numpy.ndarray
            ``dyD/dN_i``. Reuses :meth:`cyD_sim`, for the same reason as in
            :meth:`cyF_quadCalib`.
        acai : numpy.ndarray
            ``dyD/da_i``, carrying the local slope ``k1 + 2*k2*a_i``.
        ack0 : float
            ``dyD/dk0``, equal to ``2 - yD/yF``. Not 1, unlike ``dyF/dk0``: a
            uniform shift of the ``y`` axis changes ``yD`` by a different
            amount, because ``yD`` weights each bin by ``y_i`` as well.
        ack1 : float
            ``dyD/dk1``.
        ack2 : float
            ``dyD/dk2``.
        """
        if self.verbose > 0: print("Calculating -> Sensitivity coefficients for yD")
        ## cNi are the same as for simulations
        acNi = self.cyD_sim()
        acai = (2 * k2 * a + k1) * self.aN * (2*self.ay - self.yD) / np.sum(self.ay * self.aN)
        ack0 = 2 - self.yD / self.yF
        ack1 = np.sum((2*self.ay - self.yD) * a * self.aN) / np.sum(self.ay * self.aN)
        ack2 = np.sum((2*self.ay - self.yD) * (a**2) * self.aN) / np.sum(self.ay * self.aN)
        return acNi, acai, ack0, ack1, ack2
    ##
    def fuyFD_quadCalib(self, yType, a, k0, k1, k2,
                            ua, uk0, uk1, uk2):
        """Combined standard uncertainty of ``yF`` or ``yD``, quadratic calibration.

        Applies the LPU by summing in quadrature the
        contributions of ``N``, ``a``, ``k0``, ``k1`` and ``k2``.

        Parameters
        ----------
        yType : {'yF', 'yD'}
            Which mean lineal energy. Anything other than ``'yD'`` gives ``yF``.
        a, k0, k1, k2 : see :meth:`build_qc`
        ua, uk0, uk1, uk2 : float
            Standard uncertainties of ``a``, ``k0``, ``k1``, ``k2``. ``ua`` is the
            value already converted from ``dss`` by :meth:`fua`.

        Returns
        -------
        uyFD : float
            ``u(yF)`` or ``u(yD)``.
        nueff : int
            Always ``0``. **The degree of freedom calculation is under
            development** and has been lifted out of the code; see
            ``dev-docs/degrees_of_freedom_development_notes.md``. ``0`` is not
            a plausible value for any real budget, so code that tries to use
            it fails loudly rather than quoting a wrong coverage factor.
        """
        if self.verbose > 0: print(f"Calculating -> u({yType}) (Quadratic Calibration)")
        cfun = self.cyD_quadCalib if yType == 'yD' else self.cyF_quadCalib
        cNi, cai, ck0, ck1, ck2 = cfun(a=a, k0=k0, k1=k1, k2=k2)
        uyFD = np.sqrt(np.sum((self.uN * cNi)**2) +
                        np.sum((ua * cai)**2) +
                        (uk0 * ck0)**2 +
                        (uk1 * ck1)**2 +
                        (uk2 * ck2)**2)
        # Degree of freedom calculation under development.
        # The Welch-Satterthwaite nu_eff is not computed: it is reported as 0,
        # which is not a plausible result for any real budget, so anything that
        # tries to use it fails loudly instead of quoting a wrong coverage
        # factor. The derivation, the code as it stood and the open questions
        # are kept in dev-docs/degrees_of_freedom_development_notes.md.
        nueff = 0
        return uyFD, nueff

    def fud_quadCalib(self, a, k0, k1, k2,
                            ua, uk0, uk1, uk2):
        """Standard uncertainty of ``d(y)``, quadratic calibration.

        Per bin, combines in quadrature the same-bin and other-bin
        contributions of ``N`` and ``a``, plus ``k0``, ``k1`` and ``k2``.
        Empty bins (``d_i = 0``) are assigned a null uncertainty.

        Unlike the linear branches there is no overall scale factor ``k`` here,
        so no term vanishes: ``dd_i/dk0``, ``dd_i/dk1`` and ``dd_i/dk2`` are all
        non-zero, because ``k0``, ``k1`` and ``k2`` each change the shape of the
        ``y`` axis and therefore the normalisation ``sum_j y_j N_j``. (In the
        single linearisation ``dd_i/dk = 0``, since a pure rescaling of ``y``
        leaves ``d_i`` invariant.)

        Parameters
        ----------
        a, k0, k1, k2 : see :meth:`build_qc`
        ua : float or numpy.ndarray
            Standard uncertainty of the pulse amplitude. A scalar is broadcast
            to one value per bin.
        uk0, uk1, uk2 : float
            Standard uncertainties of ``k0``, ``k1`` and ``k2``.

        Returns
        -------
        numpy.ndarray
            ``u(d_i)``, shape ``(M,)``.
        """
        if self.verbose > 0: print("Calculating -> u(d(y)) (Quadratic Calibration)")
        # Tile u(N) and u(a) into (M, M) matrices, to be multiplied
        # element-wise with the other-bin coefficient matrices.
        muN_row = np.zeros((1,self.uN.shape[0]))
        muN_row[0,:] = self.uN
        muN = np.repeat(muN_row, self.uN.shape[0], axis=0)
        ud = np.zeros(self.ad.shape)
        if not isinstance(ua, np.ndarray):
            ua = np.repeat(ua, self.uN.shape[0])
        mua_row = np.zeros((1, ua.shape[0]))
        mua_row[0,:] = ua
        mua = np.repeat(mua_row, ua.shape[0], axis=0)
        cNi, mcNk, cai, mcak, ck0i, ck1i, ck2i = self.cd_quadCalib(a=a, k0=k0, k1=k1, k2=k2)
        auNi = (self.uN * cNi)**2
        muNk = (muN * mcNk)**2
        auai = (ua * cai)**2
        muak = (mua * mcak)**2
        auk0i = (uk0 * ck0i)**2
        auk1i = (uk1 * ck1i)**2
        auk2i = (uk2 * ck2i)**2
        for i in self.ii:
            ud[i] = np.sqrt(auNi[i] +
                            np.sum(muNk[i,self.noi(i)]) +
                            auai[i] +
                            np.sum(muak[i,self.noi(i)]) +
                            auk0i[i] +
                            auk1i[i] +
                            auk2i[i]) if self.ad[i] > 0 else 0
        return ud
    ## TO BE IMPLEMENTED flag function
    def TBI(self, tt):
        """Placeholder marker: prints that feature ``tt`` is not implemented.

        Returns ``None``, which is what ends up in the attribute the caller
        assigns it to (e.g. ``self.uydy``).
        """
        print("%s - TO BE IMPLEMENTED" % tt)
        return
