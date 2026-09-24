"""Seawater properties (UNESCO/EOS polynomials).

Note: Annotations not used as not supported in Veusz 3.2 (see package docstring).
"""

import numpy as np
from .dt import T68conv, T90conv


def ptmp(s, t, p, pr=0):
    """Calculates potential temperature as per UNESCO 1983 report.

    Parameters
    ----------
    s(p) : array_like
           salinity [psu (PSS-78)]
    t(p) : array_like
           temperature [:math:°C (ITS-90)]
    p : array_like
        pressure [db].
    pr : array_like
        reference pressure [db], default = 0

    Returns
    -------
    pt : array_like
         potential temperature relative to PR [:math:°C (ITS-90)]

    Examples
    --------
    >>> import seawater as sw
    >>> t = T90conv([[0, 0, 0, 0, 0, 0],
    ...              [10, 10, 10, 10, 10, 10],
    ...              [20, 20, 20, 20, 20, 20],
    ...              [30, 30, 30, 30, 30, 30],
    ...              [40, 40, 40, 40, 40, 40]])
    >>> s = [[25, 25, 25, 35, 35, 35],
    ...      [25, 25, 25, 35, 35, 35],
    ...      [25, 25, 25, 35, 35, 35],
    ...      [25, 25, 25, 35, 35, 35],
    ...      [25, 25, 25, 35, 35, 35]]
    >>> p = [0, 5000, 10000, 0, 5000, 10000]
    >>> sw.T68conv(sw.ptmp(s, t, p, pr=0))
    array([[  0.        ,  -0.30614418,  -0.96669485,   0.        ,
             -0.3855565 ,  -1.09741136],
           [ 10.        ,   9.35306331,   8.46840949,  10.        ,
              9.29063461,   8.36425752],
           [ 20.        ,  19.04376281,  17.94265   ,  20.        ,
             18.99845171,  17.86536441],
           [ 30.        ,  28.75124632,  27.43529911,  30.        ,
             28.72313484,  27.38506197],
           [ 40.        ,  38.46068173,  36.92544552,  40.        ,
             38.44979906,  36.90231661]])

    References
    ----------
    .. [1] Fofonoff, P. and Millard, R.C. Jr UNESCO 1983. Algorithms for
    computation of fundamental properties of seawater. UNESCO Tech. Pap. in
    Mar. Sci., No. 44, 53 pp.  Eqn.(31) p.39.
    http://unesdoc.unesco.org/images/0005/000598/059832eb.pdf

    .. [2] Bryden, H. 1973. New Polynomials for thermal expansion, adiabatic
    temperature gradient and potential temperature of sea water.
    Deep-Sea Res. Vol20,401-408. doi:10.1016/0011-7471(73)90063-6

    Modifications: 92-04-06. Phil Morgan.
                   99-06-25. Lindsay Pender, Fixed transpose of row vectors.
                   03-12-12. Lindsay Pender, Converted to ITS-90.
    """

    def adtg(s, t, p):
        """Calculates adiabatic temperature gradient as per UNESCO 1983 routines.
        References
        ----------
        .. [1] Fofonoff, P. and Millard, R.C. Jr UNESCO 1983. Algorithms for
        computation of fundamental properties of seawater. UNESCO Tech. Pap. in
        Mar. Sci., No. 44, 53 pp.
        http://unesdoc.unesco.org/images/0005/000598/059832eb.pdf

        .. [2] Bryden, H. 1973. New Polynomials for thermal expansion, adiabatic
        temperature gradient and potential temperature of sea water. Deep-Sea Res.
        Vol20,401-408. doi:10.1016/0011-7471(73)90063-6

        Modifications: 93-04-22. Phil Morgan.
                       99-06-25. Lindsay Pender, Fixed transpose of row vectors.
                       03-12-12. Lindsay Pender, Converted to ITS-90.
        """
        T68 = T68conv(t)
        a = [3.5803e-05, 8.5258e-06, -6.836e-08, 6.6228e-10]
        b = [1.8932e-06, -4.2393e-08]
        c = [1.8741e-08, -6.7795e-10, 8.733e-12, -5.4481e-14]
        d = [-1.1351e-10, 2.7759e-12]
        e = [-4.6206e-13, 1.8676e-14, -2.1687e-16]
        return (
            a[0]
            + (a[1] + (a[2] + a[3] * T68) * T68) * T68
            + (b[0] + b[1] * T68) * (s - 35)
            + (c[0] + (c[1] + (c[2] + c[3] * T68) * T68) * T68 + (d[0] + d[1] * T68) * (s - 35)) * p
            + (e[0] + (e[1] + e[2] * T68) * T68) * p * p
        )

    # Theta1.
    del_P = pr - p
    del_th = del_P * adtg(s, t, p)
    th = T68conv(t) + 0.5 * del_th
    q = del_th
    sqrt2 = np.sqrt(2)

    # Theta2.
    del_th = del_P * adtg(s, T90conv(th), p + 0.5 * del_P)
    th = th + (1 - 1 / sqrt2) * (del_th - q)
    q = (2 - sqrt2) * del_th + (-2 + 3 / sqrt2) * q

    # Theta3.
    del_th = del_P * adtg(s, T90conv(th), p + 0.5 * del_P)
    th = th + (1 + 1 / sqrt2) * (del_th - q)
    q = (2 + sqrt2) * del_th + (-2 - 3 / sqrt2) * q

    # Theta4.
    del_th = del_P * adtg(s, T90conv(th), p + del_P)
    return T90conv(th + (del_th - 2 * q) / 6)


def dens0(s, t):
    """Density of Sea Water at atmospheric pressure.

    Parameters
    ----------
    s(p=0) : array_like
             salinity [psu (PSS-78)]
    t(p=0) : array_like
             temperature [:math:°C (ITS-90)]

    Returns
    -------
    dens0(s, t) : array_like
                  density  [kg m :sup:`3`] of salt water with properties
                  (s, t, p=0) 0 db gauge pressure

    Examples
    --------
    Data from UNESCO Tech. Paper in Marine Sci. No. 44, p22
    >>> import seawater as sw
    >>> s = [0, 0, 0, 0, 35, 35, 35, 35]
    >>> t = T90conv([0, 0, 30, 30, 0, 0, 30, 30])
    >>> sw.dens0(s, t)
    array([  999.842594  ,   999.842594  ,   995.65113374,   995.65113374,
            1028.10633141,  1028.10633141,  1021.72863949,  1021.72863949])

    References
    ----------
    .. [1] Fofonoff, P. and Millard, R.C. Jr UNESCO 1983. Algorithms for
    computation of fundamental properties of seawater. UNESCO Tech. Pap. in
    Mar. Sci., No. 44, 53 pp.  Eqn.(31) p.39.
    http://unesdoc.unesco.org/images/0005/000598/059832eb.pdf

    .. [2] Millero, F.J. and  Poisson, A. International one-atmosphere equation
    of state of seawater. Deep-Sea Res. 1981. Vol28A(6) pp625-629.
    doi:10.1016/0198-0149(81)90122-9

    Modifications: 92-11-05. Phil Morgan.
                   03-12-12. Lindsay Pender, Converted to ITS-90.
    """
    T68 = T68conv(t)

    def smow():
        """Density of Standard Mean Ocean Water (Pure Water) using EOS 1980."""
        a = (999.842594, 0.06793952, -0.00909529, 0.0001001685, -1.120083e-06, 6.536332e-09)
        return a[0] + (a[1] + (a[2] + (a[3] + (a[4] + a[5] * T68) * T68) * T68) * T68) * T68

    # UNESCO 1983 Eqn.(13) p17.
    b = (0.824493, -0.0040899, 7.6438e-05, -8.2467e-07, 5.3875e-09)
    c = (-0.00572466, 0.00010227, -1.6546e-06)
    d = 0.00048314
    return (
        smow()
        + (b[0] + (b[1] + (b[2] + (b[3] + b[4] * T68) * T68) * T68) * T68) * s
        + (c[0] + (c[1] + c[2] * T68) * T68) * s * np.sqrt(s)
        + d * s**2
    )


def dens(s, t, p):
    """Density of Sea Water using UNESCO 1983 (EOS 80) polynomial.

    Parameters
    ----------
    s(p) : array_like
           salinity [psu (PSS-78)]
    t(p) : array_like
           temperature [:math:°C (ITS-90)]
    p : array_like
        pressure [db].

    Returns
    -------
    dens : array_like
           density  [kg m :sup:`3`]

    Examples
    --------
    Data from Unesco Tech. Paper in Marine Sci. No. 44, p22.
    >>> import seawater as sw
    >>> s = [0, 0, 0, 0, 35, 35, 35, 35]
    >>> t = T90conv([0, 0, 30, 30, 0, 0, 30, 30])
    >>> p = [0, 10000, 0, 10000, 0, 10000, 0, 10000]
    >>> sw.dens(s, t, p)
    array([  999.842594  ,  1045.33710972,   995.65113374,  1036.03148891,
            1028.10633141,  1070.95838408,  1021.72863949,  1060.55058771])

    References
    ----------
    .. [1] Fofonoff, P. and Millard, R.C. Jr UNESCO 1983. Algorithms for
    computation of fundamental properties of seawater. UNESCO Tech. Pap. in
    Mar. Sci., No. 44, 53 pp.  Eqn.(31) p.39.
    http://unesdoc.unesco.org/images/0005/000598/059832eb.pdf

    .. [2] Millero, F.J., Chen, C.T., Bradshaw, A., and Schleicher, K. A new
    high pressure equation of state for seawater. Deap-Sea Research., 1980,
    Vol27A, pp255-264. doi:10.1016/0198-0149(80)90016-3

    Modifications: 92-11-05. Phil Morgan.
                   99-06-25. Lindsay Pender, Fixed transpose of row vectors.
                   03-12-12. Lindsay Pender, Converted to ITS-90.
    """
    T68 = T68conv(t)

    def seck(s, p=0):
        """Secant Bulk Modulus (K) of Sea Water using Equation of state 1980.
        UNESCO polynomial implementation.
        """
        # Compute compression terms.
        p = p / 10.0  # Convert from db to atmospheric pressure units.

        # Pure water terms of the secant bulk modulus at atmos pressure.
        # UNESCO Eqn 19 p 18.
        h = [3.239908, 0.00143713, 0.000116092, -5.77905e-07]
        AW = h[0] + (h[1] + (h[2] + h[3] * T68) * T68) * T68

        k = [8.50935e-05, -6.12293e-06, 5.2787e-08]
        BW = k[0] + (k[1] + k[2] * T68) * T68
        e = [19652.21, 148.4206, -2.327105, 0.01360477, -5.155288e-05]
        KW = e[0] + (e[1] + (e[2] + (e[3] + e[4] * T68) * T68) * T68) * T68

        # Sea water terms of secant bulk modulus at atmos. pressure.
        j0 = 0.000191075
        i = [0.0022838, -1.0981e-05, -1.6078e-06]
        sqrt_s = np.sqrt(s)
        A = AW + (i[0] + (i[1] + i[2] * T68) * T68 + j0 * sqrt_s) * s
        m = [-9.9348e-07, 2.0816e-08, 9.1697e-10]
        B = BW + (m[0] + (m[1] + m[2] * T68) * T68) * s  # Eqn 18.
        f = [54.6746, -0.603459, 0.0109987, -6.167e-05]
        g = [0.07944, 0.016483, -0.00053009]
        K0 = (
            KW
            + (f[0] + (f[1] + (f[2] + f[3] * T68) * T68) * T68 + (g[0] + (g[1] + g[2] * T68) * T68) * sqrt_s)
            * s
        )  # Eqn 16.
        return K0 + (A + B * p) * p  # Eqn 15.`

    # UNESCO 1983. Eqn..7  p.15.
    densP0 = dens0(s, t)
    K = seck(s, p)
    p = p / 10.0  # Convert from db to atm pressure units.
    return densP0 / (1 - p / K)


def sw_pden(s, t90, p, pr):
    return dens(s, ptmp(s, t90, p, pr), pr)


def oxygen_solubility(t, S):
    """
    Alternative: O2sol or O2sol_SP_pt
    Oxygen solubility after Garcia and Gordon (1992)
    This function is an implementation of the Computation of Oxygen Solubility equation, as specified in Seabird Application Note 64, Appendix A.
    :param t: temperature, degrees celsius
    :param S: Salinity, PSU
    :return oxsol: Oxygen solubility
    """
    a = [3.88767, -0.256847, 4.94457, 4.0501, 3.22014, 2.00907]
    b = [-0.00817083, -0.010341, -0.00737614, -0.00624523]
    c0 = -4.88682e-07
    Ts = np.log((298.15 - t) / (273.15 + t))
    oxsol = np.exp(np.polyval(a, Ts) + S * np.polyval(b, Ts) + c0 * S**2)
    return oxsol


def oxygen_solubility_scor(t, S, P=0, p_atm=1013.25):
    """
    Oxygen solubility according to recommendations by SCOR WG 142 "Quality Control Procedures
    for Oxygen and Other Biogeochemical Sensors on Floats and Gliders"

    :param t: temperature in °C
    :param S: salinity (PSS-78)
    :param P: hydrostatic pressure in dBar (default: 0 dBar)
    :param p_atm: atmospheric (air) pressure in mBar (default: 1013.25 mBar)
    :return: Oxygen solubility in µmol/L
    Note: to convert to mg/L multiply to the molar weight of O2: 0.0319988 mg/µmol (31.9988 g/mol (CIAAW 2015))

    From Matlab function O2conc=O2stoO2c(O2sat,t,S,P,p_atm) of
    convert oxygen saturation (O2sat: oxygen saturation in %) to
    molar oxygen concentration (in umol L-1):
    O2conc = O2sat / oxygen_solubility_scor(...)
    by Henry Bittig (Laboratoire d'Ocйanographie de Villefranche-sur-Mer, France
    bittig@obs-vlfr.fr 28.10.2015, 19.04.2018: v1.1, fixed typo in B2 exponent)
    22.11.2022
    """

    # Scaled temperature
    t_k = t + 273.15
    # for use in TCorr and SCorr
    t_sca = np.log((298.15 - t) / t_k)

    # Saturated water vapor in mBar
    pH2Osat = 1013.25 * np.exp(24.4543 - 67.4509 * (100 / t_k) - 4.8489 * np.log(t_k / 100) - 0.000544 * S)

    # Temperature correction part from Garcia and Gordon (1992), Benson and Krause (1984) refit mL(STP) L-1; and conversion from mL(STP) L-1 to umol L-1
    TCorr = 44.6596 * np.exp(np.polyval([3.88767, -0.256847, 4.94457, 4.0501, 3.22014, 2.00907], t_sca))
    # Salinity correction part from Garcia and Gordon (1992), Benson and Krause (1984) refit ml(STP) L-1
    Scorr = np.exp(
        S * np.polyval([-0.00817083, -0.010341, -0.00737614, -0.00624523], t_sca) - 4.88682e-07 * S**2
    )
    # Molar volume of O2 in m3 mol-1 Pa dBar-1 (Enns et al. 1965)
    Vm = 0.317
    # Universal gas constant in J mol-1 K-1
    R = 8.314
    return 100 * (TCorr * Scorr) * (p_atm - pH2Osat) / (1013.25 - pH2Osat) / np.exp(Vm * P / (R * t_k))
