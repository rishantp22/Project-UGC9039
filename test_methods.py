"""Nontrivial deterministic numerical tests; synthetic data are tests only.
The Optical Rotation Curve and Enclosed Dynamical Mass of UGC 9039- Paper Rishant Prakash"""
import numpy as np
from spectroscopy import splinterp, xcorr_shift, extract_stripes, mass_uncertainty


def run_tests():
    """Exercise interpolation, shift sign, gain/offset invariance and mass errors."""
    records={}
    x=np.linspace(-3,3,25);xn=np.linspace(-2.8,2.8,217)-0.13
    poly=lambda t: 0.7*t**3-2.1*t*t+0.4*t+3
    err=np.max(np.abs(splinterp(xn,x,poly(x))-poly(xn)))
    assert err<1e-10
    records['cubic_max_abs_error']=float(err)
    # Analytic non-polynomial truth; does not reuse the shifting routine.
    gauss=lambda t: np.exp(-0.5*((t-0.23)/0.8)**2)
    err=np.max(np.abs(splinterp(xn,x,gauss(x))-gauss(xn)))
    assert err<5e-4
    records['gaussian_max_abs_error']=float(err)
    x=np.arange(256.)
    profile=lambda t: np.exp(-.5*((t-55)/2.4)**2)+.6*np.exp(-.5*((t-121)/3.7)**2)+.3*np.exp(-.5*((t-191)/1.8)**2)
    rng=np.random.default_rng(5765)
    for d in [-4.37,-.27,0,.43,3.61]:
        measured,diag=xcorr_shift(2.7*profile(x-d)+5,profile(x))
        assert abs(measured-d)<.025 and diag['status']=='gaussian'
        records[f'shift_{d:+.2f}_recovered']=measured
    measured,diag=xcorr_shift(profile(x-1.37)+rng.normal(0,.015,x.size),profile(x))
    assert abs(measured-1.37)<.1
    records['noisy_shift_1.37_recovered']=measured
    try: xcorr_shift(np.ones(30),np.ones(30))
    except ValueError: pass
    else: raise AssertionError('Constant spectra must fail.')
    _,diag=xcorr_shift(profile(x-15),profile(x),maxlag=5)
    assert diag['status']=='edge'
    a=np.tile(np.arange(30.)[:,None],(1,8));a[14,3]=1e6
    stripes,centers,ref=extract_stripes(a,14,3,27)
    assert centers[ref]==14 and stripes[ref,3]==15 # median of 12,13,1e6,15,16
    G=4.30091727e-6;r,v,sr,sv=10.,200.,.2,3.
    m,sm=mass_uncertainty(r,v,sr,sv,G)
    monte=(rng.normal(r,sr,200000)*rng.normal(v,sv,200000)**2/G).std()
    assert abs(monte/sm-1)<.02
    records['mass_analytic_sigma_msun']=float(sm)
    records['mass_monte_carlo_sigma_msun']=float(monte)
    for key,value in records.items(): print(f'TEST {key}: {value:.10g}')
    return records

if __name__=='__main__': run_tests()
