import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

def dec(a):
    a = np.asarray(a, float)
    return np.where(a > 0, 1 + a/100, 1 + 100/np.abs(a))

def implied(a): return 1/dec(a)

def multiplicative(r):  # r: (n,2) implied
    return r / r.sum(1, keepdims=True)

def additive(r):  # == Shin for two-way
    s = r.sum(1, keepdims=True)
    return r - (s - 1)/r.shape[1]

def power(r):
    out = np.empty_like(r)
    for i, row in enumerate(r):
        k = brentq(lambda k: (row**k).sum() - 1, 0.5, 3.0)
        out[i] = row**k
    return out

def probit(r):
    out = np.empty_like(r)
    for i, row in enumerate(r):
        z = norm.ppf(row)
        c = brentq(lambda c: norm.cdf(z - c).sum() - 1, -2, 2)
        out[i] = norm.cdf(z - c)
    return out

def shin(r):
    out = np.empty_like(r)
    for i, row in enumerate(r):
        S = row.sum()
        def p_of(z):
            return (np.sqrt(z*z + 4*(1-z)*row*row/S) - z) / (2*(1-z))
        z = brentq(lambda z: p_of(z).sum() - 1, 0, 0.4) if S > 1 else 0.0
        out[i] = p_of(z)
    return out

METHODS = dict(multiplicative=multiplicative, additive=additive, power=power,
               probit=probit, shin=shin)
