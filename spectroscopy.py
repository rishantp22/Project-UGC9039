"""General spectral reduction routines for AST 5765. 
The Optical Rotation Curve and Enclosed Dynamical Mass of UGC 9039- Paper
Rishant Prakash

Coordinates are zero-based. Positive shifts move features toward larger x.
New implementation; normalized median combination follows the method used in
"""
import warnings
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit, OptimizeWarning
from scipy.signal import correlate, correlation_lags


def splinterp(xnew, xold, yold):
    """Evaluate a cubic spline once at the requested coordinates.

    Parameters
    ----------
    xnew : array_like
        Evaluation coordinates. Values outside the input range extrapolate;
        scientific callers must discard these edges.
    xold, yold : array_like
        Finite one-dimensional samples with strictly increasing x.

    Returns
    -------
    ynew : ndarray
        Cubic-spline values at xnew, including subpixel locations.
    """
    x, y = np.asarray(xold, float), np.asarray(yold, float)
    if x.ndim != 1 or y.shape != x.shape or x.size < 4:
        raise ValueError('Need at least four matching one-dimensional samples.')
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(np.diff(x) <= 0):
        raise ValueError('Samples must be finite and x strictly increasing.')
    return CubicSpline(x, y, extrapolate=True)(xnew)


def gaussian(x, amplitude, center, sigma, baseline):
    """Evaluate a Gaussian plus constant (x and sigma in the same units)."""
    return baseline + amplitude * np.exp(-0.5 * ((x-center)/sigma)**2)


def fit_line(x, y, guess, halfwidth=5):
    """Fit an isolated emission line with a Gaussian and constant background.

    Parameters
    ----------
    x, y : array_like
        Spectral coordinates and values.
    guess : float
        Approximate line center in x units.
    halfwidth : float
        Fit all samples within this distance from guess.

    Returns
    -------
    parameters, covariance : ndarray
        Amplitude, center, sigma, background and least-squares covariance.
    """
    x,y=np.asarray(x),np.asarray(y)
    keep=(np.abs(x-guess)<=halfwidth)&np.isfinite(y)
    xx,yy=x[keep],y[keep]
    base=np.median(np.r_[yy[:2],yy[-2:]])
    p,c=curve_fit(gaussian,xx,yy,p0=[yy.max()-base,guess,1.3,base],
                  bounds=([0,guess-2,0.3,-np.inf],[np.inf,guess+2,4,np.inf]),maxfev=10000)
    if not np.isfinite(c).all(): raise RuntimeError('Line covariance is nonfinite.')
    return p,c


def xcorr_shift(spectrum, reference, oversample=10, maxlag=10, fit_halfwidth=1.5):
    """Measure a subpixel spectral displacement with linear cross-correlation.

    Parameters
    ----------
    spectrum, reference : array_like
        Same-length, finite spectra. A feature farther to the right in
        spectrum produces a positive result.
    oversample : int
        Samples per original pixel, at least 10 for the project.
    maxlag : float
        Search limit in original pixels.
    fit_halfwidth : float
        Gaussian fit half-width around the discrete peak, in original pixels.

    Returns
    -------
    shift : float
        Displacement in original pixels.
    diagnostics : dict
        Normalized peak correlation, fit status, lag and correlation arrays.
        An edge peak is flagged invalid rather than silently accepted.

    Notes
    -----
    Interpolates each input once; never evaluates beyond its domain. The grid
    has (N-1)*oversample+1 samples (including both endpoints). Zero padding
    and full linear correlation prevent wraparound. Failed Gaussian fits
    retry a narrower window, then warn and return the discrete peak.
    """
    a,b=np.asarray(spectrum,float),np.asarray(reference,float)
    if a.ndim!=1 or b.shape!=a.shape or not np.all(np.isfinite([a,b])):
        raise ValueError('Require finite matching 1D spectra.')
    if int(oversample)!=oversample or oversample<1 or maxlag<=0:
        raise ValueError('Invalid sampling or lag range.')
    x=np.arange(a.size,dtype=float)
    fine=np.arange((a.size-1)*oversample+1,dtype=float)/oversample
    aa,bb=splinterp(fine,x,a),splinterp(fine,x,b)
    aa-=aa.mean();bb-=bb.mean()
    norm=np.linalg.norm(aa)*np.linalg.norm(bb)
    if norm==0: raise ValueError('Constant spectra cannot constrain a shift.')
    aa,bb=np.pad(aa,aa.size),np.pad(bb,bb.size)
    cc=correlate(aa,bb,mode='full',method='fft')/norm
    lags=correlation_lags(aa.size,bb.size,mode='full')/oversample
    use=np.abs(lags)<=maxlag
    lags,cc=lags[use],cc[use]
    ip=int(np.argmax(cc));peak=float(lags[ip]);status='gaussian'
    if ip in [0,len(cc)-1]:
        return peak,dict(quality=float(cc[ip]),status='edge',lags=lags,cc=cc)
    shift=peak
    for width in [fit_halfwidth,min(0.4,fit_halfwidth)]:
        near=np.abs(lags-peak)<=width+1e-8
        xx,yy=lags[near],cc[near]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error',OptimizeWarning)
                par,cov=curve_fit(gaussian,xx,yy,
                    p0=[max(np.ptp(yy),1e-4),peak,1,yy.min()],
                    bounds=([0,peak-width,0.05,-2],[10,peak+width,20,2]),maxfev=5000)
            if np.isfinite(cov).all() and abs(par[1]-peak)<0.5 and abs(par[1])<maxlag:
                shift=float(par[1]);break
        except (RuntimeError,ValueError,OptimizeWarning): pass
    else:
        status='discrete';warnings.warn('Gaussian correlation fit failed; using discrete peak.')
    return shift,dict(quality=float(cc[ip]),status=status,lags=lags,cc=cc)


def normmedcomb(cube, region):
    """Normalize each frame by its region median and median-combine.

    Parameters
    ----------
    cube : ndarray
        Image cube (frame, y, x).
    region : tuple of slice
        Spatial normalization region (yslice, xslice).

    Returns
    -------
    flat, factors : ndarray
        Combined flat and individual normalization factors.
    """
    cube=np.asarray(cube,float)
    factors=np.median(cube[(slice(None),)+region],axis=(1,2))
    if not np.all(np.isfinite(factors)) or np.any(factors<=0):
        raise ValueError('Flat normalizations must be finite and positive.')
    result=np.median(cube/factors[:,None,None],axis=0)
    result/=np.median(result[region])
    return result,factors


def extract_stripes(image, center, low, high, height=5):
    """Median-combine nonoverlapping row stripes centered on a reference row.

    Parameters
    ----------
    image : ndarray
        Two-dimensional spectral image (y, x).
    center : int
        Central original row; must become a stripe center.
    low, high : int
        Allowed original rows [low, high), excluding detector edges.
    height : odd int
        Rows per stripe.

    Returns
    -------
    spectra, centers, reference_index : ndarray, ndarray, int
        Median spectra, original row centers and index of the center stripe.
    """
    half=height//2
    if height%2!=1: raise ValueError('Stripe height must be odd.')
    centers=np.arange(center-((center-half-low)//height)*height,
                      high-half,height,dtype=int)
    rows=centers[:,None]+np.arange(-half,half+1)
    return np.nanmedian(image[rows],axis=1),centers,int(np.flatnonzero(centers==center)[0])


def mass_uncertainty(radius, velocity, sigma_radius, sigma_velocity, grav_constant):
    """Return spherical-equivalent enclosed mass and first-order uncertainty.

    Parameters
    ----------
    radius, sigma_radius : array_like
        Nonnegative radius and uncertainty in kpc.
    velocity, sigma_velocity : array_like
        Signed velocity and uncertainty in km/s.
    grav_constant : float
        G in kpc (km/s)^2 / solar mass.

    Returns
    -------
    mass, sigma_mass : ndarray
        Solar masses. Uses derivatives without division by r or v, so the
        formula remains finite at zero; first-order errors there are limited.
    """
    r,v=np.asarray(radius),np.asarray(velocity)
    m=r*v*v/grav_constant
    sm=np.sqrt((v*v*sigma_radius/grav_constant)**2+
               (2*r*v*sigma_velocity/grav_constant)**2)
    return m,sm
