# -*- coding: utf-8 -*-
import abc
from functools import wraps
import numpy as np


__all__ = ["LinearEnduranceCurve", "BiLinearEnduranceCurve",
           "TriLinearEnduranceCurve"]


def ensure_array(method):
    @wraps(method)
    def wrapped_method(self, x):
        x_is_float_or_int = isinstance(x, float) or isinstance(x, int)
        if x_is_float_or_int:
            xm = np.array([x], dtype=float)
        else:
            xm = np.asarray(x, dtype=float)
        ym = method(self, xm)
        if x_is_float_or_int:
            ym = ym[0]
        return ym
    return wrapped_method


class AbstractEnduranceCurve(abc.ABC):
    """Abstract endurance curve.

    Concrete subclasses should define methods:
        `get_endurance`
        `get_stress`

    Model parameters (e.g. slopes and knee points) are class attributes
    which act as defaults. Subclasses accept the same parameters as
    keyword arguments at initialization; a parameter given there is
    stored on the instance and overrides the class default for that
    instance only.
    """

    Ninf = np.inf

    def __init__(self, Sc):
        """Define endurance curve.

        See class docstring for more information.

        Arguments
        ---------
        Sc : float
            Characteristic stress
        """
        self.Sc = Sc

    def _set_parameters(self, **parameters):
        """Set model parameters on the instance, skipping those that are None.

        Parameters left as None are not set on the instance, so the
        class attribute (default) continues to apply.
        """
        for name, value in parameters.items():
            if value is not None:
                setattr(self, name, value)

    @abc.abstractmethod
    def get_endurance(self, S):
        """Return endurance value(s) for stress range(s) S.

        Arguments
        ---------
        S : float or 1darray
            Stress range(s) to find the corresponding endurance(s) for.

        Returns
        -------
        float or 1darray
            Endurance for the stress range(s) S.
        """

    @abc.abstractmethod
    def get_stress(self, N):
        """Return stress range(s) for the endurance(s) N.

        Arguments
        ---------
        N : float or 1darray
            Endurance(s) to find the corresponding stress for.

        Returns
        -------
        float or 1darray
            Stress range(s) for endurance(s) N.
        """

    def find_miner_sum(self, S):
        """Calculate Miner sum of stress ranges S with the endurance curve.

        The method calculates the Miner sum from the stress ranges.

        Arguments
        ---------
        S : 1darray or 2darray
            If `S` is a 1darray (N) it is assumed that each
            stress range corresponds to one full cycle. If `S` is
            given in a 2darray (N, 2), it is assumed that the first
            column is stress range and the second column contains the
            count of that stress range.

        Returns
        -------
        float
            Miner sum

        Raises
        ------
        ValueError
            If `S` is not a 1darray (N, ) or 2darray (N, 2).

        Example
        -------
        >>> import fatpack
        >>> import numpy as np
        >>> np.random.seed(10)

        First we create an endurance curve with detail category 90.
        >>> curve = fatpack.LinearEnduranceCurve(90.)

        The miner sum is then found from a signal y after extracting 
        rainflow ranges in the following way

        >>> y = np.random.normal(size=100000) * 10.
        >>> S = fatpack.find_rainflow_ranges(y)
        >>> D = curve.find_miner_sum(S)
        >>> print("The damage in signal y is D={0:3.2e}".format(D))
        The damage in signal y is D=6.54e-05

        """

        Sr = np.asarray(S, dtype=float)
        shape = Sr.shape
        if len(shape) == 1:
            miner_sum = np.sum(1. / self.get_endurance(Sr))
        elif len(shape) == 2 and shape[1] == 2:
            miner_sum = np.sum(Sr[:, 1] / self.get_endurance(Sr[:, 0]))
        else:
            raise ValueError("S must be 1darray (N) or 2darray (N, 2)")
        return miner_sum


class LinearEnduranceCurve(AbstractEnduranceCurve):
    """Define a linear endurance curve.

            ^                log N - log S
            |
            | *
            |    *
            |       *         m
            |          * - - - - - +
      S     |             *        .
      t  Sc + - - - - - - - -*     . 1
      r     |                .  *  .
      e     |                .     *
      s     |                .        *
      s     |                .           *
            |                .              *
            |                .                 *
            |                .                    *
            |----------------|-------------------------->
                             Nc
                          Endurance

    In fatpack the slope parameter (m) and the `detail category` or
    `characteristic` stress and endurance (Sc, Nc) is used to define
    the linear curve. The characteristic endurance `Nc` (default 2.0e6)
    and the slope `m` (default 5.0) can be given as keyword arguments,
    e.g. `LinearEnduranceCurve(90., m=3.0, Nc=5.0e6)`. The defaults are
    class attributes and can also be adjusted on the instance and class.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    First we create an endurance curve with detail category 90.
    >>> curve = fatpack.LinearEnduranceCurve(90.)

    Let us find the damage according to Miner's linear damage rule from
    a rainflow counted signal y

    >>> y = np.random.normal(size=100000) * 10.
    >>> S = fatpack.find_rainflow_ranges(y)
    >>> D = curve.find_miner_sum(S)
    >>> print("The damage in signal y is D={0:3.2e}".format(D))
    The damage in signal y is D=6.54e-05

    Finally, we can create a figure of the endurance curve with matplotlib
    
    >>> import matplotlib.pyplot as plt
    >>> N = np.logspace(4, 9, 1000)
    >>> S = curve.get_stress(N)
    >>> line = plt.loglog(N, S)
    >>> grd = plt.grid(which='both')
    >>> title = plt.title("Linear endurance curve")
    >>> xlab = plt.xlabel("Cycles to failure (1)")
    >>> ylab = plt.ylabel("Stress range (MPa)")
    >>> plt.show(block=True)

    """

    m = 5.0
    Nc = 2.0e6

    def __init__(self, Sc, *, m=None, Nc=None):
        """Define linear endurance curve.

        See class docstring for more information.

        Arguments
        ---------
        Sc : float
            Characteristic stress
        m : float, optional
            Slope parameter. Defaults to the class attribute `m`.
        Nc : float, optional
            Characteristic endurance. Defaults to the class attribute `Nc`.
        """
        super().__init__(Sc)
        self._set_parameters(m=m, Nc=Nc)

    @property
    def C(self):
        """Characteristic intercept constant."""
        return self.Nc * self.Sc ** self.m

    @ensure_array
    def get_endurance(self, S):
        # A stress range of zero gives infinite endurance, i.e. no damage
        with np.errstate(divide="ignore"):
            return self.Nc * (self.Sc / S) ** self.m

    @ensure_array
    def get_stress(self, N):
        return self.Sc * (self.Nc / N) ** (1. / self.m)


class BiLinearEnduranceCurve(AbstractEnduranceCurve):
    """Define a bilinear endurance curve.

            ^                log N - log S
            |
            |*
            | *  m1
            |  *- -+
            |   *  .
     S   Sc +- - * . 1
     t      |    .*.
     r      |    . *
     e      |    .  *
     s   Sd +- - - - *
     s      |    .    . *      m2
            |    .    .    * - - - -+
            |    .    .       *     . 1
            |    .    .          *  .
            |    .    .             *
            |    .    .                *
            |    .    .                   *
            |----|----|---------------------------------->
                 Nc   Nd
                             Endurance


    The slope parameters (m1, m2), endurance value at the knee point
    of the bilinear curve (Nd) and the `detail category` or
    `characteristic` stress and endurance (Sc, Nc) is used to define
    the bilinear curve. The characteristic endurance `Nc` (default 2.0e6),
    the knee point endurance `Nd` (default 5.0e6) and the slopes `m1`
    (default 3.0) and `m2` (default 5.0) can be given as keyword
    arguments, e.g. `BiLinearEnduranceCurve(90., m1=3.0, m2=5.0)`. The
    defaults are class attributes and can also be adjusted on the
    instance and class.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    First we create an endurance curve with detail category 90.
    >>> curve = fatpack.BiLinearEnduranceCurve(90.)

    Let us find the damage according to Miner's linear damage rule from
    a rainflow counted signal y

    >>> y = np.random.normal(size=100000) * 10.
    >>> S = fatpack.find_rainflow_ranges(y)
    >>> D = curve.find_miner_sum(S)
    >>> print("The damage in signal y is D={0:3.2e}".format(D))
    The damage in signal y is D=1.18e-04

    Finally, we can create a figure of the endurance curve with matplotlib
    
    >>> import matplotlib.pyplot as plt
    >>> N = np.logspace(4, 9, 1000)
    >>> S = curve.get_stress(N)
    >>> line = plt.loglog(N, S)
    >>> grd = plt.grid(which='both')
    >>> title = plt.title("Bi linear endurance curve")
    >>> xlab = plt.xlabel("Cycles to failure (1)")
    >>> ylab = plt.ylabel("Stress range (MPa)")
    >>> plt.show(block=True)

    """

    Nc = 2.0e6
    Nd = 5.0e6
    m1 = 3.0
    m2 = 5.0

    def __init__(self, Sc, *, m1=None, m2=None, Nc=None, Nd=None):
        """Define bilinear endurance curve.

        See class docstring for more information.

        Arguments
        ---------
        Sc : float
            Characteristic stress
        m1 : float, optional
            Slope parameter of the first segment (N <= Nd). Defaults to
            the class attribute `m1`.
        m2 : float, optional
            Slope parameter of the second segment (N > Nd). Defaults to
            the class attribute `m2`.
        Nc : float, optional
            Characteristic endurance. Defaults to the class attribute `Nc`.
        Nd : float, optional
            Endurance at the knee point. Defaults to the class attribute
            `Nd`.
        """
        super().__init__(Sc)
        self._set_parameters(m1=m1, m2=m2, Nc=Nc, Nd=Nd)

    @property
    def Sd(self):
        """Stress range at the knee point (constant amplitude fatigue limit)."""
        return self.Sc * (self.Nc / self.Nd) ** (1. / self.m1)

    @property
    def curve1(self):
        """Linear endurance curve of the first segment (N <= Nd).

        A new curve is created from the current parameters on each access.
        """
        return LinearEnduranceCurve(self.Sc, m=self.m1, Nc=self.Nc)

    @property
    def curve2(self):
        """Linear endurance curve of the second segment (N > Nd).

        A new curve is created from the current parameters on each access.
        """
        return LinearEnduranceCurve(self.Sd, m=self.m2, Nc=self.Nd)

    @ensure_array
    def get_endurance(self, S):
        Sd = self.Sd
        N = np.ones_like(S) * self.Ninf
        N[S > Sd] = self.curve1.get_endurance(S[S > Sd])
        N[S <= Sd] = self.curve2.get_endurance(S[S <= Sd])
        return N

    @ensure_array
    def get_stress(self, N):
        S = np.zeros_like(N)
        S[N <= self.Nd] = self.curve1.get_stress(N[N <= self.Nd])
        S[N > self.Nd] = self.curve2.get_stress(N[N > self.Nd])
        return S

    @property
    def C1(self):
        """Intercept constant for the first slope."""
        return self.curve1.C

    @property
    def C2(self):
        """Intercept constant for the second slope."""
        return self.curve2.C


class TriLinearEnduranceCurve(BiLinearEnduranceCurve):
    """Define a trilinear endurance curve.
            ^                log N - log S
            |              
            |*
            | *  m1
            |  *---+
            |   *  |
     S   Sc +    * | 1
     t      |     *|
     r   Sd +      *       m2
     e      |         *--------+
     s      |            *     | 1
     s      |               *  |
            |                  *
         Sl +                     *  *  *  *  *  *  *  *
            |
            |
            |---|----|-------------|-------------------->
               Nc   Nd             Nl
                             Endurance

    The slope parameters (m1, m2), endurance values at the knee points
    of the trilinear curve (Nd, Nl) and the `detail category` or
    `characteristic` stress and endurance (Sc, Nc) is used to define
    the trilinear curve. The characteristic endurance `Nc` (default
    2.0e6), the knee point endurances `Nd` (default 5.0e6) and `Nl`
    (default 1.0e8) and the slopes `m1` (default 3.0) and `m2` (default
    5.0) can be given as keyword arguments, e.g.
    `TriLinearEnduranceCurve(90., Nl=2.0e8)`. The defaults are class
    attributes and can also be adjusted on the instance and class.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    First we create an endurance curve with detail category 90.
    >>> curve = fatpack.TriLinearEnduranceCurve(90.)

    Let us find the damage according to Miner's linear damage rule from
    a rainflow counted signal y

    >>> y = np.random.normal(size=100000) * 10.
    >>> S = fatpack.find_rainflow_ranges(y)
    >>> D = curve.find_miner_sum(S)
    >>> print("The damage in signal y is D={0:3.2e}".format(D))
    The damage in signal y is D=9.13e-05

    Finally, we can create a figure of the endurance curve with matplotlib
    
    >>> import matplotlib.pyplot as plt
    >>> N = np.logspace(4, 9, 1000)
    >>> S = curve.get_stress(N)
    >>> line = plt.loglog(N, S)
    >>> grd = plt.grid(which='both')
    >>> title = plt.title("Tri linear endurance curve")
    >>> xlab = plt.xlabel("Cycles to failure (1)")
    >>> ylab = plt.ylabel("Stress range (MPa)")
    >>> plt.show(block=True)

    """
    
    Nc = 2.0e6
    Nd = 5.0e6
    Nl = 1.0e8
    m1 = 3.0
    m2 = 5.0

    def __init__(self, Sc, *, m1=None, m2=None, Nc=None, Nd=None, Nl=None):
        """Define trilinear endurance curve.

        See class docstring for more information.

        Arguments
        ---------
        Sc : float
            Characteristic stress
        m1 : float, optional
            Slope parameter of the first segment (N <= Nd). Defaults to
            the class attribute `m1`.
        m2 : float, optional
            Slope parameter of the second segment (Nd < N <= Nl).
            Defaults to the class attribute `m2`.
        Nc : float, optional
            Characteristic endurance. Defaults to the class attribute `Nc`.
        Nd : float, optional
            Endurance at the first knee point. Defaults to the class
            attribute `Nd`.
        Nl : float, optional
            Endurance at the cut-off limit. Defaults to the class
            attribute `Nl`.
        """
        super().__init__(Sc, m1=m1, m2=m2, Nc=Nc, Nd=Nd)
        self._set_parameters(Nl=Nl)

    @property
    def Sl(self):
        """Variable amplitude fatigue limit."""
        return self.Sd * (self.Nd / self.Nl) ** (1. / self.m2)

    @ensure_array
    def get_endurance(self, S):
        N = super().get_endurance(S)
        N[S<self.Sl] = self.Ninf
        return N

    @ensure_array
    def get_stress(self, N):
        S = super().get_stress(N)
        S[N > self.Nl] = self.curve2.get_stress(self.Nl)
        return S


if __name__ == "__main__":
    import doctest
    doctest.testmod()
