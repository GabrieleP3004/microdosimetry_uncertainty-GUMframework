#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: gabrieleparisi

Figures
=======

Every plotting routine of the package, gathered here so that the engines
(:mod:`udos_gumuf`, :mod:`udos_MCunc`) and the validation stage
(:mod:`gum_validation`) stay free of ``matplotlib`` and produce numbers only.
Nothing here runs an engine: each function takes objects that already hold
their results.

========================================  ====================================
Function                                  Shows
========================================  ====================================
:func:`plotConvergence`                   whether the Monte Carlo ran long
                                          enough
:func:`plotContribPies`                   where the uncertainty of one dataset
                                          comes from
:func:`plotSensitivityCoeffHist`          how the sensitivity coefficients
                                          compare across datasets
========================================  ====================================

The two budget routines take **a list of finished GUM-UF objects and a
matching list of labels**, and read the budget straight off each object with
``gum.getContributions()``. A single object and a single string are accepted
too and are wrapped internally, so both of these work::

    plotContribPies(gum, "entrance", "yD")
    plotContribPies([gumA, gumB], ["entrance", "Bragg peak"], "yD")

Both refuse to draw and print a warning rather than raise if an object has not
had ``calculate()`` run on it, or -- since neither figure is meaningful when
counting statistics is the only input quantity -- if it is a simulation
(``lin_method == 'NA/simulation'``).

None of the three calls ``plt.show()`` except :func:`plotConvergence`; build
the figures you want and show them yourself.

Convergence diagnostics
-----------------------
:func:`plotConvergence` is the plotting counterpart of :mod:`gum_validation`,
which holds the validation criterion and prints no figures. Both take the same
two already-computed objects, so they are cheap to call repeatedly on one
archived run.

Everything comes from :meth:`udos_MCunc.microdosimetryMCU.getPartials`, which
re-evaluates the NPU result on growing prefixes of the stored trials;
``mca.xpartials`` holds the checkpoint sizes (ten logarithmically spaced per
decade).

``<refName>_deltaConvergence``
    One shared figure. The deviations ``d_low`` and ``d_high`` between the
    GUM-UF and NPU interval endpoints -- the quantities the validation
    criterion is built on -- against the number of trials. If these are still
    drifting at the largest checkpoint, the Monte Carlo needs more trials and
    a low ``n_dig`` says nothing about the GUM framework.

``<refName>_yfConvergence_<p>`` / ``<refName>_ydConvergence_<p>``
    One pair per coverage probability. The relative increment
    ``|x_r - x_{r-1}| / x_r`` between consecutive checkpoints, for ``y``,
    ``u(y)`` and the two interval endpoints.

So ``p='all'`` produces 13 figures: the shared ``_deltaConvergence`` plus two
per probability of the Annex G table.

Reading ``_deltaConvergence``
-----------------------------
That figure encodes two variables at once, and only one of them is in the
legend:

* **line style** says which deviation -- solid ``yF`` low, dashed ``yF`` high,
  dotted ``yD`` low, dash-dotted ``yD`` high. These four are the legend;
* **colour** says which coverage probability, in the order of the Annex G
  table. Only the first probability's curves are labelled, so with ``p='all'``
  the figure carries 24 curves against 4 legend entries. There is currently no
  key mapping colour to ``p``; the order is the one printed by the error
  message when an unknown ``p`` is passed.

Both axes are logarithmic. A deviation of exactly zero -- the two intervals
agreeing to the last bit at some checkpoint -- is therefore dropped silently
rather than drawn, which on these plots reads as a gap in the curve.

Checkpoints too short to resolve the requested quantile come back as NaN from
``getPartials``, so the curves simply start at the first checkpoint that
carries enough trials (``2/(1-p)``, i.e. 741 at ``p = 0.9973``) rather than at
a placeholder.

What this is not
----------------
A per-checkpoint increment is a convergence DIAGNOSTIC, not the stabilisation
test of JCGM 101:2008, 7.9. That one compares twice the standard deviation of a
result across INDEPENDENT sequences of trials against the numerical tolerance,
whereas consecutive checkpoints here are nested prefixes of one sample and so
are strongly correlated. See "Reading a low ``n_dig``" in :mod:`gum_validation`
for how to get those independent sequences out of a finished run for free.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
def plotConvergence(mca, gum, p = 'all', refName=''):
    """Plot the convergence of an NPU run against the number of trials.

    Both objects must already hold their results: call ``gum.calculate(...)``
    and ``mca.runMC(...)`` (or load a saved run with
    :meth:`udos_MCunc.microdosimetryMCU.loadMCU_class`) beforehand. Runs
    neither engine, and validates nothing -- the criterion itself is in
    :func:`gum_validation.validate_main`.

    Parameters
    ----------
    mca : udos_MCunc.microdosimetryMCU
        The NPU run whose convergence is plotted.
    gum : udos_gumuf.microdosimetryGUMUF
        The GUM-UF result, needed only for the endpoints that ``d_low`` and
        ``d_high`` are measured against.
    p : {'all'} or float, optional
        Coverage probability. ``'all'`` (default) loops over every row of the
        GUM Annex G table; a single value must be one of those rows, or the
        call prints the admissible list and returns without plotting. ``k_p``
        is read off the same row as ``p``, so the two cannot be mismatched --
        see "Why ``p`` is restricted" in :mod:`gum_validation`.
    refName : str, optional
        Label of the dataset; prefixes every figure name.

    Returns
    -------
    None
        Creates the figures and calls ``plt.show()`` itself, which blocks until
        they are closed. With ``p='all'`` that is 13 figures at once.

    Notes
    -----
    See the module docstring for what each figure shows, for the line-style and
    colour convention of ``_deltaConvergence`` (only four of its curves are in
    the legend), and for why none of this is the JCGM 101 clause 7.9
    stabilisation test.
    """
    # Coverage factors for normal distribution from GUM's Annex G
    p_gumAnnexG = np.array([0.6827, 0.90, 0.95, 0.9545, 0.99, 0.9973])
    kp_gumAnnexG = np.array([1.0, 1.645, 1.960, 2.0, 2.576, 3.0])
    if (not isinstance(p, str)) and p not in p_gumAnnexG:
        print(f"Error: p must be 'all', or one of the following {p_gumAnnexG}.")
        return
    p = p_gumAnnexG if isinstance(p, str) else np.array([p])
    # Line style carries WHICH deviation, colour carries WHICH coverage
    # probability (matplotlib's default cycle, advanced once per iteration of
    # the loop below). Only the first probability's curves get labels, so the
    # legend shows the four styles rather than all 4 x len(p) curves.
    lstyle = ['solid', 'dashed', 'dotted', 'dashdot']
    print('*' * 50)
    print(f"***** {refName} *****")
    for i, pp in enumerate(p):
        # [0] makes kpp a scalar, so Up_* and the deltas stay scalars too.
        kpp = kp_gumAnnexG[p_gumAnnexG == pp][0]
        Up_yF = kpp * gum.uyF
        Up_yD = kpp * gum.uyD
        # Re-evaluate the NPU result on growing prefixes of the stored trials.
        # Checkpoints too short to resolve this quantile come back as NaN, so
        # the curves start where the estimates become meaningful.
        partials_yF, partials_uyF, partials_yFlow, partials_yFhigh, \
            partials_yD, partials_uyD, partials_yDlow, partials_yDhigh = mca.getPartials(pp)
        par_yf_delta_low = np.absolute(gum.yF - Up_yF - partials_yFlow)
        par_yf_delta_high = np.absolute(gum.yF + Up_yF - partials_yFhigh)
        par_yd_delta_low = np.absolute(gum.yD - Up_yD - partials_yDlow)
        par_yd_delta_high = np.absolute(gum.yD + Up_yD - partials_yDhigh)
        # One SHARED figure for every probability: plt.figure() with a name
        # re-selects the existing one on later iterations, so the curves
        # accumulate. Both axes are logarithmic, so a deviation of exactly
        # zero is dropped rather than drawn and shows up as a gap.
        plt.figure(refName+'_deltaConvergence')
        if pp == p[0]:
            xp, = plt.loglog(mca.xpartials, par_yf_delta_low, linestyle=lstyle[0], linewidth=2, label=str(r'p=%f - $y_F$ $\delta_{low}$' % pp))
            plt.loglog(mca.xpartials, par_yf_delta_high, color=xp.get_color(), linestyle=lstyle[1], linewidth=2, label=r'$y_F$ $\delta_{high}$')
            plt.loglog(mca.xpartials, par_yd_delta_low, color=xp.get_color(), linestyle=lstyle[2], linewidth=2, label=r'$y_D$ $\delta_{low}$')
            plt.loglog(mca.xpartials, par_yd_delta_high, color=xp.get_color(), linestyle=lstyle[3], linewidth=2, label=r'$y_D$ $\delta_{high}$')
        else:
            xp, = plt.loglog(mca.xpartials, par_yf_delta_low, linestyle=lstyle[0], linewidth=2, label=str(f'p={pp}'))
            plt.loglog(mca.xpartials, par_yf_delta_high, color=xp.get_color(), linestyle=lstyle[1], linewidth=2)
            plt.loglog(mca.xpartials, par_yd_delta_low, color=xp.get_color(), linestyle=lstyle[2], linewidth=2)
            plt.loglog(mca.xpartials, par_yd_delta_high, color=xp.get_color(), linestyle=lstyle[3], linewidth=2)
        plt.xlabel("Number of trials r")
        plt.ylabel(r"$\delta$")
        plt.legend()

        # One pair of figures PER probability (the name carries pp), unlike the
        # shared delta figure above. The curves are relative increments between
        # consecutive checkpoints, so they start at the second one.
        plt.figure(refName+f'_yfConvergence_{pp}')
        xx = mca.xpartials[1:]
        yy = np.absolute(partials_yF[1:] - partials_yF[:-1]) / partials_yF[1:]
        plt.loglog(xx, yy, color='k', linestyle=lstyle[0], linewidth=2, label='yF')
        yy = np.absolute(partials_uyF[1:] - partials_uyF[:-1]) / partials_uyF[1:]
        plt.loglog(xx, yy, color='tab:red', linestyle=lstyle[0], linewidth=2, label='uyF')
        yy = np.absolute(partials_yFlow[1:] - partials_yFlow[:-1]) / partials_yFlow[1:]
        plt.loglog(xx, yy, color='tab:red', linestyle=lstyle[1], linewidth=2, label=f'{pp*100} % Coverage Interval Low')
        yy = np.absolute(partials_yFhigh[1:] - partials_yFhigh[:-1]) / partials_yFhigh[1:]
        plt.loglog(xx, yy, color='tab:red', linestyle=lstyle[2], linewidth=2, label=f'{pp*100} % Coverage Interval High')
        plt.xlabel("Number of trials r")
        plt.ylabel(r"Relative increment $\left|\frac{x_r-x_{r-1}}{x_r}\right|$")
        plt.legend()
        
        plt.figure(refName+f'_ydConvergence_{pp}')
        yy = np.absolute(partials_yD[1:] - partials_yD[:-1]) / partials_yD[1:]
        plt.loglog(xx, yy, color='k', linestyle=lstyle[0], linewidth=2, label='yD')
        yy = np.absolute(partials_uyD[1:] - partials_uyD[:-1]) / partials_uyD[1:]
        plt.loglog(xx, yy, color='tab:red', linestyle=lstyle[0], linewidth=2, label='uyD')
        yy = np.absolute(partials_yDlow[1:] - partials_yDlow[:-1]) / partials_yDlow[1:]
        plt.loglog(xx, yy, color='tab:red', linestyle=lstyle[1], linewidth=2, label=f'{pp*100} % Coverage Interval Low')
        yy = np.absolute(partials_yDhigh[1:] - partials_yDhigh[:-1]) / partials_yDhigh[1:]
        plt.loglog(xx, yy, color='tab:red', linestyle=lstyle[2], linewidth=2, label=f'{pp*100} % Coverage Interval High')
        plt.xlabel("Number of trials r")
        plt.ylabel(r"Relative increment $\left|\frac{x_r-x_{r-1}}{x_r}\right|$")
        plt.legend()

    # Blocking: shows every figure built above at once (13 with p='all').
    plt.show()
    print('*' * 50)
    return
def plotContribPies(gum_list, datasets_names, Y):
    """Two-ring polar bar chart of the uncertainty budget of ``yF`` or ``yD``.

    One figure per dataset, showing where the combined variance of the chosen
    output quantity comes from.

    Parameters
    ----------
    gum_list : udos_gumuf.microdosimetryGUMUF or list of them
        Finished GUM-UF objects -- ``calculate()`` must have been run on each.
        The budget is read off each object with ``getContributions()``; no
        calibration arguments are passed, because the object kept them. A
        single object is accepted and wrapped in a list internally.
    datasets_names : str or list of str
        One label per object, in the same order. Each becomes the figure name,
        ``<label>_u<Y>_contributions``. A single string is accepted.
    Y : {'yF', 'yD'}
        Which output quantity's budget to draw.

    Returns
    -------
    None
        Creates one matplotlib figure per dataset and does NOT call
        ``plt.show()``; the caller decides when to display them.

        Nothing is drawn, and a warning is printed instead, if ``Y`` is not
        recognised, if any object has not had ``calculate()`` run, or if any is
        a simulation (``lin_method == 'NA/simulation'``) -- for a simulation
        the count yields are the only input quantity, so the budget is a single
        wedge and the figure would say nothing. The check runs over the whole
        list before any figure is made, so one bad entry draws none of them.

    Notes
    -----
    The two rings are NOT a hierarchy, which is what a nested donut normally
    means. They are the SAME categories plotted twice:

    * the **outer** ring is the full budget, each wedge proportional to that
      quantity's share of ``u(Y)^2``;
    * the **inner** ring drops the single largest contributor and rescales what
      is left to a full turn.

    The inner ring is therefore a zoom: in these budgets one quantity routinely
    takes 90 % or more of the variance, which would squash everything else into
    invisible slivers. Each inner wedge is drawn in the light twin of its own
    outer colour, so the two rings can be read together off one legend -- which
    labels the OUTER ring, and so has one entry more than the inner ring has
    wedges.

    The rows that make up the complete budget are selected internally per model
    (``all_Ni``, ``all_a`` and one row per scalar coefficient). The descriptive
    ``av_*``/``min_*``/``max_*`` rows of the budget are deliberately left out:
    including them would double-count, since the ``all_*`` rows already hold
    the summed contribution of each bin-wise group.

    A budget whose contributions are all zero would produce NaN-width wedges
    rather than an error, but a real budget sums to 1, and the
    ``wasCalculated`` guard above rules out the only way to reach this point
    with an empty one.

    The ``tab20`` colormap holds ten dark/light pairs, so this scheme supports
    at most ten input quantities. Beyond that the colour indices run past the
    end of the map and several categories silently share the last colour. The
    current models need at most six rows, so this is a limit to remember when
    adding a model, not a present bug.
    """

    if not isinstance(gum_list, list):
        gum_list = [gum_list]
    if not isinstance(datasets_names, list):
        datasets_names = [datasets_names]

    lm_list = []
    for gumi in gum_list:
        if gumi.lin_method == "NA/simulation":
            print("*** WARNING: plotContribPies was not implemented for simulation data. ***")
            return
        if gumi.wasCalculated == False:
            print("*** WARNING: plotContribPies was called before calculate(). ***")
            return
        lm_list.append(gumi.lin_method)
    if Y not in ["yF", "yD"]:
            print(f"*** WARNING: output quantity '{Y}' not known. ***")
            return

    for refName, gumi in zip(datasets_names, gum_list):
        pdContr = gumi.getContributions()
        if gumi.lin_method == "single" or gumi.lin_method == "double":
            thexi = ['all_Ni', 'all_a', 'k', 'm', 'q']
            if gumi.lin_method == "double":
                thexi.append('mB')
        elif gumi.lin_method == "quadratic":
            thexi = ['all_Ni', 'all_a', 'k0', 'k1', 'k2']
        # `thexi` is the subset of rows that makes up the COMPLETE budget for
        # this model: the two bin-wise groups as a whole plus one row per
        # scalar. Handing over the raw budget would double-count, because it
        # also carries the descriptive av_/min_/max_ rows.

        dd = pdContr.set_index("Xi").loc[thexi]

        _, ax = plt.subplots(num=refName+ f"_u{Y}_contributions",subplot_kw=dict(projection="polar"))
        size = 0.3
        vals = dd[f"u{Y}_contribution"].to_numpy(dtype=float)
        # Wedge widths and their left edges: a share of the budget becomes a share
        # of a full turn, and the cumulative sum (shifted by one) stacks them.
        valsnorm = vals / np.sum(vals) * 2 * np.pi
        valsleft = np.cumsum(np.append(0, valsnorm[:-1]))

        # tab20 is a ListedColormap, so an INTEGER argument indexes its 20 colours
        # directly (a float would be read as a position along the map instead).
        # Its entries are ten dark/light pairs: the even indices are the dark
        # shades, used for the outer ring, and +1 gives the light twin of the same
        # hue, used for the inner one.
        cmap = plt.colormaps["tab20"]
        outer_cii = np.arange(vals.size + 1) * 2
        # Skip tab20's green (index 4) in favour of its olive (16), to keep the
        # figures away from a colour with unwanted local political connotations.
        outer_cii[outer_cii==4] = 16
        outer_colors = cmap(outer_cii)

        # Inner ring: the same categories minus the dominant one, each keeping the
        # light twin of its outer hue. Deleting the same position from both the
        # values and the colour indices is what keeps them paired.
        max_index = np.argmax(vals)
        inner_vals = np.delete(vals, max_index)
        inner_colors = cmap(np.delete(outer_cii, max_index) + 1)

        outer_bars = ax.bar(x=valsleft,
            width=valsnorm, bottom=1-size, height=size,
            color=outer_colors, edgecolor='w', linewidth=1, align="edge")

        # Skip the inner ring when there is nothing left to zoom into (a budget of
        # one row) or when the remainder is exactly zero (one quantity takes the
        # whole variance), either of which would divide by zero below.
        inner_total = np.sum(inner_vals)
        if inner_vals.size and inner_total > 0:
            valsnorm = inner_vals / inner_total * 2 * np.pi
            valsleft = np.cumsum(np.append(0, valsnorm[:-1]))
            ax.bar(x=valsleft,
                width=valsnorm, bottom=1-2*size, height=size,
                color=inner_colors, edgecolor='w', linewidth=1, align="edge")

        # The legend is keyed to the OUTER ring, which carries every category; the
        # inner ring is the same colours one shade lighter, minus the dominant one.
        ax.legend(
            handles=outer_bars.patches,
            labels=dd.index.astype(str).to_list(),
            loc="center left",
            bbox_to_anchor=(1.05, 0.5),
        )
        ax.set_axis_off()
    return
def plotSensitivityCoeffHist(gum_list, datasets_names):
    """Grouped bar chart comparing the sensitivity coefficients across datasets.

    One bar group per input quantity, one bar per dataset within it, so that
    the magnitude of each coefficient can be compared at a glance between
    measurements.

    Parameters
    ----------
    gum_list : udos_gumuf.microdosimetryGUMUF or list of them
        Finished GUM-UF objects -- ``calculate()`` must have been run on each.
        The coefficients are read off each object with ``getContributions()``.
        A single object is accepted and wrapped in a list internally.
    datasets_names : str or list of str
        One label per object, in the same order; they become the bar labels and
        the DataFrame column names. A single string is accepted.

    Returns
    -------
    None
        Creates **four** figures -- ``yF_sc_linear``, ``yF_sc_log``,
        ``yD_sc_linear`` and ``yD_sc_log`` -- and does NOT call ``plt.show()``.

        Nothing is drawn, and a warning is printed instead, if any object has
        not had ``calculate()`` run or is a simulation
        (``lin_method == 'NA/simulation'``), whose only input quantity is the
        count yield.

    Notes
    -----
    The row order ``Xi`` is built from the models actually present in
    ``gum_list``, so mixing a single and a double linearisation adds the ``mB``
    row, and adding a quadratic calibration appends ``k0``, ``k1``, ``k2``.
    A dataset whose model lacks a row keeps the 0 it was initialised to, which
    vanishes on the logarithmic axis rather than being drawn as an empty slot.

    The coefficients are plotted as ABSOLUTE values. Several are genuinely
    negative -- ``c_q`` for ``yD`` is, for instance -- and a shared axis (above
    all a logarithmic one) cannot show a sign. Magnitudes are what the
    comparison is about, and the budget shares are squared anyway.

    The ``yerr`` arrays carry the spread of the bin-wise groups ``N_i`` and
    ``a_i`` only: lower bar ``av - min``, upper bar ``max - av``, all taken on
    the absolute values, which is what keeps them non-negative. The scalar
    quantities have a single coefficient each and so keep a zero-length bar.

    Both axes are produced because neither alone works: the coefficients span
    several decades, so the linear axis hides the small ones, while the
    logarithmic one drops any that are exactly zero.
    """

    if not isinstance(gum_list, list):
        gum_list = [gum_list]
    if not isinstance(datasets_names, list):
        datasets_names = [datasets_names]

    lm_list = []
    for gumi in gum_list:
        if gumi.lin_method == "NA/simulation":
                print("*** WARNING: plotSensitivityCoeffHist was not implemented for simulation data. ***")
                return
        if gumi.wasCalculated == False:
            print("*** WARNING: plotSensitivityCoeffHist was called before calculate(). ***")
            return
        lm_list.append(gumi.lin_method)
    Xi = []
    if ("single" in lm_list) or ("double" in lm_list):
        Xi.append('N_i')
        Xi.append('a_i')
        Xi.append('k')
        Xi.append('m')
        Xi.append('q')
        if "double" in lm_list:
            Xi.append('mB')
    if "quadratic" in lm_list:
        Xi.append('k0')
        Xi.append('k1')
        Xi.append('k2')
    
    # Bars have shapes: 0->different_groups, 1->[lower,upper], 2->[Xi]
    yfbars = np.zeros((len(datasets_names), 2, len(Xi)))
    ydbars = np.zeros((len(datasets_names), 2, len(Xi)))

    scyf_df = pd.DataFrame(np.zeros((len(Xi),len(datasets_names))), columns=datasets_names)
    scyf_df["Xi"] = Xi
    scyd_df = pd.DataFrame(np.zeros((len(Xi),len(datasets_names))), columns=datasets_names)
    scyd_df["Xi"] = Xi

    for j, (dsi, gumi) in enumerate(zip(datasets_names, gum_list)):
        pdContr = gumi.getContributions()
        if gumi.lin_method == "single" or gumi.lin_method == "double":
            scyf_df.loc[scyf_df['Xi']=="k", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="k", 'uyF_c'].iloc[0])
            scyf_df.loc[scyf_df['Xi']=="m", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="m", 'uyF_c'].iloc[0])
            scyf_df.loc[scyf_df['Xi']=="q", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="q", 'uyF_c'].iloc[0])
            scyd_df.loc[scyd_df['Xi']=="k", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="k", 'uyD_c'].iloc[0])
            scyd_df.loc[scyd_df['Xi']=="m", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="m", 'uyD_c'].iloc[0])
            scyd_df.loc[scyd_df['Xi']=="q", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="q", 'uyD_c'].iloc[0])
            if gumi.lin_method == "double":
                scyf_df.loc[scyf_df['Xi']=="mB", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="mB", 'uyF_c'].iloc[0])
                scyd_df.loc[scyd_df['Xi']=="mB", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="mB", 'uyD_c'].iloc[0])
        elif gumi.lin_method == "quadratic":
            scyf_df.loc[scyf_df['Xi']=="k0", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="k0", 'uyF_c'].iloc[0])
            scyf_df.loc[scyf_df['Xi']=="k1", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="k1", 'uyF_c'].iloc[0])
            scyf_df.loc[scyf_df['Xi']=="k2", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="k2", 'uyF_c'].iloc[0])
            scyd_df.loc[scyd_df['Xi']=="k0", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="k0", 'uyD_c'].iloc[0])
            scyd_df.loc[scyd_df['Xi']=="k1", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="k1", 'uyD_c'].iloc[0])
            scyd_df.loc[scyd_df['Xi']=="k2", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="k2", 'uyD_c'].iloc[0])
        # Common input quantities
        scyf_df.loc[scyf_df['Xi']=="N_i", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="av_Ni", 'uyF_c'].iloc[0])
        yfbars[j, 0, 0] = np.absolute(pdContr.loc[pdContr['Xi']=="av_Ni", 'uyF_c'].iloc[0]) - np.absolute(pdContr.loc[pdContr['Xi']=="min_Ni", 'uyF_c'].iloc[0])
        yfbars[j, 1, 0] = np.absolute(pdContr.loc[pdContr['Xi']=="max_Ni", 'uyF_c'].iloc[0]) - np.absolute(pdContr.loc[pdContr['Xi']=="av_Ni", 'uyF_c'].iloc[0])
        scyf_df.loc[scyf_df['Xi']=="a_i", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="av_a", 'uyF_c'].iloc[0])
        yfbars[j, 0, 1] = np.absolute(pdContr.loc[pdContr['Xi']=="av_a", 'uyF_c'].iloc[0]) - np.absolute(pdContr.loc[pdContr['Xi']=="min_a", 'uyF_c'].iloc[0])
        yfbars[j, 1, 1] = np.absolute(pdContr.loc[pdContr['Xi']=="max_a", 'uyF_c'].iloc[0]) - np.absolute(pdContr.loc[pdContr['Xi']=="av_a", 'uyF_c'].iloc[0])
        scyd_df.loc[scyd_df['Xi']=="N_i", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="av_Ni", 'uyD_c'].iloc[0])
        ydbars[j, 0, 0] = np.absolute(pdContr.loc[pdContr['Xi']=="av_Ni", 'uyD_c'].iloc[0]) - np.absolute(pdContr.loc[pdContr['Xi']=="min_Ni", 'uyD_c'].iloc[0])
        ydbars[j, 1, 0] = np.absolute(pdContr.loc[pdContr['Xi']=="max_Ni", 'uyD_c'].iloc[0]) - np.absolute(pdContr.loc[pdContr['Xi']=="av_Ni", 'uyD_c'].iloc[0])
        scyd_df.loc[scyd_df['Xi']=="a_i", dsi] = np.absolute(pdContr.loc[pdContr['Xi']=="av_a", 'uyD_c'].iloc[0])
        ydbars[j, 0, 1] = np.absolute(pdContr.loc[pdContr['Xi']=="av_a", 'uyD_c'].iloc[0]) - np.absolute(pdContr.loc[pdContr['Xi']=="min_a", 'uyD_c'].iloc[0])
        ydbars[j, 1, 1] = np.absolute(pdContr.loc[pdContr['Xi']=="max_a", 'uyD_c'].iloc[0]) - np.absolute(pdContr.loc[pdContr['Xi']=="av_a", 'uyD_c'].iloc[0])
    # Plot sensitivity coefficients histogram
    for yscale in ['linear', 'log']:
        _, ax = plt.subplots(num='yF_sc_'+yscale)
        scyf_df.plot.bar(ax=ax, x='Xi', yerr=yfbars)
        ax.set_ylabel("Sensitivity coefficient")
        ax.set_yscale(yscale)
        _, ax = plt.subplots(num='yD_sc_'+yscale)
        scyd_df.plot.bar(ax=ax, x='Xi', yerr=ydbars)
        ax.set_ylabel("Sensitivity coefficient")
        ax.set_yscale(yscale)
    return
