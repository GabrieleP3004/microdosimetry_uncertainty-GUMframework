#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: gabrieleparisi

Validation of the microdosimetry GUM uncertainty framework
==========================================================

Validation *stage only*: this module compares a GUM-UF result against an NPU
(Monte Carlo) result that have both already been computed elsewhere. It runs
neither engine, which is what makes it cheap to call repeatedly -- the Monte
Carlo is the expensive part, so it is run once, saved with
:meth:`udos_MCunc.microdosimetryMCU.saveMCU`, and reloaded here for as many
coverage probabilities and tolerances as wanted. See :mod:`do_validation` for
the driver that does the running and the saving.

Reference
---------
This validation is the one reported in

    G. Parisi and G. Schettino, "Analytical uncertainty propagation in
    microdosimetry: a GUM-based approach", submitted to Measurement, the
    Journal of the International Measurement Confederation.

That paper presents the GUM uncertainty framework of :mod:`udos_gumuf` and
validates it against the numerical (Monte Carlo) propagation of uncertainty of
:mod:`udos_MCunc`, which is exactly what this module measures. Refer to it for
the procedure and the results.

The criterion (Parisi & Schettino, section 2.3; JCGM 101:2008, 8.2)
-----------------------------------------------------------------
The GUM-UF interval is built as ``y +- k_p u(y)``, assuming a normally
distributed output quantity; the NPU interval is the probabilistically
symmetric coverage interval of the Monte Carlo sample at the same coverage
probability ``p``. Their endpoints are compared::

    d_low  = | (y_gum - k_p u_gum) - y_npu_low  |
    d_high = | (y_gum + k_p u_gum) - y_npu_high |

and the framework is validated for that quantity when **both** are smaller than
the numerical tolerance ``delta``.

Rather than fix ``delta`` up front and return pass/fail, this module INVERTS
the comparison and reports the largest number of significant digits of ``u(y)``
at which the framework still validates. That way one run answers the question
for every tolerance at once, instead of being re-run per candidate ``delta``.

``delta`` follows JCGM 101:2008, 3.20 and 7.9.2: write the standard uncertainty
as ``u(y) = U x 10^m``, with ``U`` an ``n_dig``-digit integer; then
``delta = 10^m / 2``. Inverting that definition,

    delta > d_max           with d_max = max(d_low, d_high)
    10^m / 2 > d_max   ->   m > log10(2 d_max)

so the smallest admissible exponent is ``m = ceil(log10(2 d_max))``, and the
number of significant digits of ``u(y)`` that it leaves is

    n_dig = floor(log10(u(y))) - m + 1

clamped at 0, which is the "not validated at any significant digit" case. The
digits are counted on ``u(y)``, not on ``y``: JCGM 101 clause 8.2 defines the
tolerance against the standard uncertainty, and counting on ``y`` instead would
flatter simulations (small ``u/y``) relative to experiments by ``log10(y/u(y))``
digits, making the two incomparable in one table.

The exponent form above is used in place of counting the characters of a
rounded integer, because ``len(str(round(u/10**m)))`` gains a spurious digit
whenever the leading mantissa of ``u`` exceeds 9.5 and ``round`` carries it
across a power of ten (about 0.5 % of cases, always one digit too many).

Why ``p`` is restricted to a fixed list
---------------------------------------
``k_p`` must be the normal quantile of the *same* ``p`` the NPU interval is
evaluated at. A mismatch ``dk`` shifts both ``d_low`` and ``d_high`` by
``|dk| u(y)``, and since ``delta`` is normally much smaller than ``u(y)``, the
tolerance on ``k_p`` is only about ``delta/u(y)`` -- three decimal places or so.
The habitual ``k = 2`` for "95 %" is really the 95.45 % factor and is enough to
fail the test on its own.

This module removes that failure mode by construction: ``p`` and ``k_p`` are
read off the same row of the GUM Annex G table, so they cannot be mismatched,
and any ``p`` not in that table is refused rather than silently paired with the
wrong factor. The tabulated pairs agree with the exact normal quantiles to
better than ``2e-4``, far inside the tolerance above.

Reading a low ``n_dig``
----------------------
A low ``n_dig`` does not necessarily mean a wrong sensitivity coefficient.
There are two quite different reasons the digits can run out.

1. **Monte Carlo noise.** The NPU endpoints are themselves estimated from a
   finite sample, with a standard error that scales with ``u(y)``, so the
   number of trials needed to resolve them to within ``delta`` grows as
   ``(u(y)/delta)^2`` -- and faster at high ``p``, where the endpoints sit
   further into the tails. This puts a CEILING on ``n_dig`` that no amount of
   agreement between the two methods can beat. The ceiling is this same
   formula evaluated at ``d_max := 2s``, where ``s`` is the standard deviation
   associated with the endpoint over independent sequences of trials -- which
   is exactly the stabilisation test of JCGM 101:2008, 7.9 ("a numerical
   result is deemed to have stabilized if twice the standard deviation
   associated with it is less than the numerical tolerance"). The trials of a
   finished run are i.i.d., so the sequences need no re-running: for
   :class:`udos_MCunc.microdosimetryMCU_long` the stored ``yFD`` is filled
   cycle by cycle and ``yFD.reshape(ncycles, ntrials_cycle, 2)`` IS clause
   7.9's set of sequences. This check is not implemented here yet; what
   :mod:`plot_functions` provides is the weaker nested-prefix diagnostic.


2. **A real GUM-UF/NPU discrepancy.** Above the noise ceiling the digits are
   limited by the normality assumption behind ``y +- k_p u(y)``. The leading
   correction to a quantile of a slightly skewed distribution is the
   Cornish-Fisher term, so the endpoint gap grows as

       d ~ (|gamma|/6) |k_p^2 - 1| u(y)

   with ``gamma`` the skewness of the output quantity. Note that this VANISHES
   at ``k_p = 1``, i.e. exactly at ``p = 0.6827``, and then grows as ``k_p^2``.
   A quantity that validates at ``p = 0.6827`` and loses a digit at every
   higher ``p`` is showing skewness, not a coefficient error. ``yD`` is the
   usual culprit: it is dominated by a handful of sparse high-``y`` bins whose
   low Poisson counts are themselves strongly skewed.

   ``gamma`` can be had without any Monte Carlo, from the coefficients this
   package already computes: for independent Poisson counts the third central
   moment is ``lambda``, so
   ``gamma = sum_i(c_i^3 N_i) / sum_i(c_i^2 N_i)^(3/2)``.
"""

import pandas as pd
import numpy as np
def validate_main(mca, gum, p = 'all', refName='', saveFlag=False):
    """Validate a GUM-UF result against an NPU result, per the module criterion.

    Both objects must already hold their results: call ``gum.calculate(...)``
    and ``mca.runMC(...)`` (or load a saved run with
    :meth:`udos_MCunc.microdosimetryMCU.loadMCU_class`) beforehand.

    Follows BIPM's GUM and its Supplement 1. The framework, this validation
    procedure and its results are presented in G. Parisi and G. Schettino,
    "Analytical uncertainty propagation in microdosimetry: a GUM-based
    approach", submitted to Measurement, the Journal of the International
    Measurement Confederation.

    Parameters
    ----------
    mca : udos_MCunc.microdosimetryMCU
        The NPU run, used as the reference.
    gum : udos_gumuf.microdosimetryGUMUF
        The GUM-UF result under test.
    p : {'all'} or float, optional
        Coverage probability. ``'all'`` (default) loops over every row of the
        Annex G table; a single value must be one of those rows, or the call
        is refused -- see "Why ``p`` is restricted" in the module docstring.
    refName : str, optional
        Label of the dataset. Used in the printout and as the prefix of the
        saved CSV.
    saveFlag : bool, optional
        ``True`` also writes ``<refName>_ValidationResults.csv``, one row per
        coverage probability. The per-probability report is printed either way.
        Default ``False``.

    Returns
    -------
    pandas.DataFrame
        Columns ``['CoverageProbability', 'n_dig_yF', 'n_dig_yD']``, one row
        per coverage probability: the largest number of significant digits of
        ``u(yF)`` / ``u(yD)`` at which the GUM framework still validates
        against the NPU. ``0`` means it does not validate at any significant
        digit. The counts are stored as floats because the frame is assembled
        with ``np.c_`` alongside the float ``p`` column.

    Notes
    -----
    There is no tolerance argument: the function reports the largest ``n_dig``
    that validates, which answers the question for every ``delta`` at once.
    See the module docstring for the arithmetic and for how to read a low
    ``n_dig``.

    Three edge cases are currently UNGUARDED, all of them degenerate rather
    than likely:

    * ``d_max == 0`` (the two intervals agree to the last bit) makes
      ``log10(0) = -inf`` and the ``int()`` cast raises ``OverflowError``.
    * ``u(y) == 0`` (a spectrum with a single non-empty bin) does the same.
    * A freak coincidence that drives ``d_max`` to, say, ``1e-12`` reports
      ``n_dig = 11``, i.e. eleven significant digits, with no cap.

    This function prints no figures. The convergence diagnostics live in
    :func:`plot_functions.plotConvergence`, which takes the same two
    objects and is worth looking at before reading much into a low ``n_dig``.
    """
    # Coverage factors for normal distribution from GUM's Annex G
    p_gumAnnexG = np.array([0.6827, 0.90, 0.95, 0.9545, 0.99, 0.9973])
    kp_gumAnnexG = np.array([1.0, 1.645, 1.960, 2.0, 2.576, 3.0])
    if (not isinstance(p, str)) and p not in p_gumAnnexG:
        print(f"Error: p must be 'all', or one of the following {p_gumAnnexG}.")
        return
    p = p_gumAnnexG if isinstance(p, str) else np.array([p])
    # Numerical tolerance delta, as defined in Parisi & Schettino (see the
    # module docstring) following JCGM 101:2008 clauses 3.20 and 7.9.2: half
    # the place value of the last significant digit of u(y), i.e. delta =
    # 10^m / 2 where u(y) = U x 10^m with U an n_dig-digit integer.
    n_dig_yf = np.zeros(p.shape)
    n_dig_yd = np.zeros(p.shape)
    print('*' * 50)
    print(f"***** {refName} *****")
    for i, pp in enumerate(p):
        # Index the FULL Annex-G table with a mask built from the FULL table.
        # `p` has been rebound above to the list of probabilities actually
        # requested, so `p == pp` is the wrong length whenever that is a subset
        # (it raises IndexError for a single probability). [0] makes kpp a
        # scalar, so Up_* and the deltas stay scalars too.
        kpp = kp_gumAnnexG[p_gumAnnexG == pp][0]
        Up_yF = kpp * gum.uyF
        Up_yD = kpp * gum.uyD
        yF_l, yF_h, yD_l, yD_h = mca.getCoverageInterval(pp, symmetric_interval=True)
        yf_delta_low = np.absolute(gum.yF - Up_yF - yF_l)
        yf_delta_high = np.absolute(gum.yF + Up_yF - yF_h)
        yd_delta_low = np.absolute(gum.yD - Up_yD - yD_l)
        yd_delta_high = np.absolute(gum.yD + Up_yD - yD_h)
        # Largest number of significant digits (n_dig) of u(y) at which the GUM
        # uncertainty framework still validates.
        #
        # Validation condition: delta_low < delta AND delta_high < delta, with
        # delta = 10^m / 2 the numerical tolerance (JCGM 101, 3.20 and 7.9.2)
        # and m the exponent that writes the uncertainty as u(y) = U * 10^m,
        # with U an integer of n_dig digits.
        #
        # Take the stricter of the two deviations, d_max = max(delta_low,
        # delta_high), and invert the definition of delta:
        #     delta > d_max  ->  10^m / 2 > d_max  ->  m > log10(2 d_max)
        # so the smallest admissible exponent is the next integer up,
        # m = ceil(log10(2 d_max)), and the digits it leaves in u(y) are
        #     n_dig = floor(log10(u(y))) - m + 1
        # clamped at 0 ("not validated at any significant digit").
        #
        # Counted on u(y), not on y: clause 8.2 ties the tolerance to the
        # standard uncertainty, and counting on y would flatter simulations
        # (small u/y) by log10(y/u) digits relative to experiments.
        #
        # Done with exponents rather than len(str(round(u / 10**m))), because
        # that form gains a spurious digit whenever the leading mantissa of u
        # exceeds 9.5 and round() carries it across a power of ten.
        #
        # NOT GUARDED: d_max == 0 or u(y) == 0 make log10 infinite and the
        # int() cast raise OverflowError; and a freakishly small d_max is
        # reported as-is (1e-12 -> n_dig = 11) with no cap.
        m_yf = np.ceil(np.log10(2 * np.max([yf_delta_low, yf_delta_high])))
        m_yd = np.ceil(np.log10(2 * np.max([yd_delta_low, yd_delta_high])))

        n_dig_yf[i] = max(int(np.floor(np.log10(gum.uyF)) - m_yf) + 1, 0)
        n_dig_yd[i] = max(int(np.floor(np.log10(gum.uyD)) - m_yd) + 1, 0)

        print('*' * 50)
        print(str("Probability p = %.2f %s" % (pp*100, "%")))
        print('*** yF ***')
        print('GUM -> %.3f +- %.3f keV/um' % (gum.yF, gum.uyF))
        print('MC  -> %.3f +- %.3f keV/um' % (mca.yF, mca.uyF))
        print('delta_low = ' + str('%.2e' % yf_delta_low))
        print('delta_high = ' + str('%.2e' % yf_delta_high))
        print(str("---> GUM uncertainty framework for yF validated at %i significant digits." % (n_dig_yf[i])))
        if n_dig_yf[i] == 0:
            print("---> WARNING: GUM uncertainty framework for yF is NOT validated at any significant digit.")
        print('*** yD ***')
        print('GUM -> %.3f +- %.3f keV/um' % (gum.yD, gum.uyD))
        print('MC  -> %.3f +- %.3f keV/um' % (mca.yD, mca.uyD))
        print('delta_low = ' + str('%.2e' % yd_delta_low))
        print('delta_high = ' + str('%.2e' % yd_delta_high))
        print(str("---> GUM uncertainty framework for yD validated at %i significant digits." % (n_dig_yd[i])))
        if n_dig_yd[i] == 0:
            print("---> WARNING: GUM uncertainty framework for yD is NOT validated at any significant digit.")
    validation_results = pd.DataFrame(np.c_[p, n_dig_yf, n_dig_yd],
                                      columns=['CoverageProbability', 'n_dig_yF', 'n_dig_yD'])
    if saveFlag:
        validation_results.to_csv(refName + "_ValidationResults.csv", sep=',', index=False, header=True)
        print('***** Validation results saved *****')
    print('*' * 50)
    return validation_results