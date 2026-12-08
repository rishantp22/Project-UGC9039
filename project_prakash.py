#!/usr/bin/env python3
"""The Optical Rotation Curve and Enclosed Dynamical Mass of UGC 9039- Paper
Rishant Prakash

AST 5765, Fall 2020 project (Galaxy); 2026-11-20.
Run from this directory: ./project_prakash.py > out 2>&1
Project choices live below; generic numerical methods are in spectroscopy.py.
"""
from pathlib import Path
import os
import csv
import json
import subprocess
import sys
import hashlib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
PRODUCTS = ROOT / 'products'
FIGURES = ROOT / 'figures'

os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
import numpy as np
import scipy
import astropy
from astropy.io import fits
from astropy.constants import G
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2
from spectroscopy import (splinterp, xcorr_shift, fit_line, gaussian,
                          normmedcomb, extract_stripes, mass_uncertainty)
from test_methods import run_tests

# Project configuration: all pixel coordinates are zero-based, high limits exclusive.
BIAS_NUMBERS = range(334, 344)
FLAT_NUMBERS = range(324, 334)
GALAXY_NUMBER, LAMP_NUMBER = 397, 395
NORMALIZATION_REGION = (slice(30, 250), slice(30, 1000))
VALID_ROWS = (20, 262)  # Reject the strongly vignetted/unstable slit edges.
STRIPE_HEIGHT = 5
SKY_CENTER_RANGE = (234, 254)  # Original stripe centers; full rows 232:257.
GALAXY_CENTER_RANGE = (64, 219)  # Contiguous line detections, see quality panel.
LAMP_X_RANGE = (20, 1000)
GALAXY_X_RANGE = (375, 720)  # All five lines; avoiding detector edges and red continuum.
OVERSAMPLE, MAX_LAG = 10, 20
MIN_CORRELATION, MIN_LINE_SNR = 0.25, 5.0
VELOCITY_POLYNOMIAL_DEGREE = 3  # Smooth global trend; retain physical wiggles in scatter.
OUTER_RADIUS_KPC = 15.0  # Beyond the steep central velocity rise (~10 kpc).
C_KMS, H0, SYSTEMIC_KMS = 299792.458, 67.0, 10100.0
SIGMA_Y_PIX = 0.5  # Handout uncertainty on the measured offset, not on stripe index.
HALPHA_AIR_A = 6562.8
# The isolated bluest and reddest complete lines are used for the required two-line scale.
# The feature at x=0 is clipped. x=1018 fits within x=1014:1023.
LAMP_MATCHES = [(40,6532.8822),(141,6598.9529),(261,6678.2762),
                (320,6717.043),(644,6929.4673),(699,6965.431),
                (788,7024.0504),(802,7032.4131),(854,7067.218),
                (976,7147.042),(1018,7173.9381)]
G_UNITS = G.to_value('kpc km2 / (s2 solMass)')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.dpi':180})


def save_figure(fig, name):
    """Save the same labeled plot as PDF and PNG, then release its memory."""
    fig.tight_layout()
    for ext in ['pdf','png']: fig.savefig(FIGURES / f'{name}.{ext}',bbox_inches='tight')
    plt.close(fig)


def read_frame(number):
    """Read one supplied frame as floating point and preserve its header."""
    a,h=fits.getdata(DATA/f'bs{number}n.fits',header=True)
    if a.shape!=(280,1024): raise ValueError(f'Unexpected frame shape {a.shape}')
    return a.astype(float),h


def write_fits(name, image, header, history):
    """Write a 32-bit floating point product with its processing history."""
    h=header.copy()
    h.add_history(history)
    fits.writeto(PRODUCTS/name,np.asarray(image,dtype=np.float32),h,overwrite=True)


def all_shifts(spectra, ref_index, x_range, maxlag=MAX_LAG):
    """Measure all stripes using one consistent correlation implementation."""
    lo,hi=x_range
    reference=spectra[ref_index,lo:hi]
    results=[xcorr_shift(row[lo:hi],reference,OVERSAMPLE,maxlag) for row in spectra]
    return np.array([r[0] for r in results]),[r[1] for r in results]


def main():
    """Run the numbered project workflow and save a complete reproducible record."""
    for directory in [PRODUCTS,FIGURES]: directory.mkdir(exist_ok=True)
    print('Data directory:',DATA)
    print('Environment:',sys.version.split()[0], 'numpy',np.__version__,
          'scipy',scipy.__version__,'astropy',astropy.__version__)

    # Steps 1–4 | Verify spline interpolation and subpixel correlation
    # Use synthetic signals with known displacements to check the shift sign
    # and recovery accuracy before measuring the real FITS spectra.
    print('\nSteps 1-4: interpolation and cross-correlation validation')
    tests=run_tests()
    # Handout's five-point example, with integer num arguments for modern NumPy.
    xo=np.linspace(-2,2,5)
    xn=np.linspace(-2,2,21)-.2
    example=splinterp(xn,xo,np.exp(-xo**2/2)/np.sqrt(2*np.pi))
    print('Step 1 requested Gaussian example:',example)
    fig,ax=plt.subplots(1,2,figsize=(10,3.4))
    ax[0].plot(xo,np.exp(-xo**2/2)/np.sqrt(2*np.pi),'o',label='5 input samples')
    ax[0].plot(xn,example,'.-',label='Spline, grid offset -0.2')
    ax[0].set(xlabel='x',ylabel='Normalized Gaussian')
    ax[0].legend(fontsize=8)
    sx=np.arange(256.)
    fun=lambda t: np.exp(-.5*((t-55)/2.4)**2)+.6*np.exp(-.5*((t-121)/3.7)**2)+.3*np.exp(-.5*((t-191)/1.8)**2)
    shift,diag=xcorr_shift(fun(sx-3.61),fun(sx))
    ax[1].plot(diag['lags'],diag['cc'])
    ax[1].axvline(3.61,color='k',ls='--',label='Truth 3.61 pix')
    ax[1].axvline(shift,color='C1',label=f'Measured {shift:.4f}')
    ax[1].set(xlabel='Lag (original pixel)',ylabel='Normalized correlation')
    ax[1].legend(fontsize=8)
    save_figure(fig,'01_method_tests')

    # Step 5 | Build the master bias
    # Combine the bias frames pixel by pixel to estimate the additive
    # detector offset. The median limits the effect of outlying pixels.
    raw,header=read_frame(GALAXY_NUMBER)
    raw_lamp,lamp_header=read_frame(LAMP_NUMBER)
    bias=np.median([read_frame(i)[0] for i in BIAS_NUMBERS],axis=0)

    # Step 6 | Build the master flat
    # Normalize the bias-subtracted flats in the well-illuminated interior
    # so differences in exposure brightness do not drive the combination.
    flat,factors=normmedcomb(np.array([read_frame(i)[0]-bias for i in FLAT_NUMBERS]),NORMALIZATION_REGION)
    print('\nStep 5: master bias [150,150] =',bias[150,150],'ADU')
    print('Step 6: master normalized flat [150,150] =',flat[150,150])

    # Step 7 | Calibrate the galaxy and lamp images
    # Subtract the additive bias and divide by the relative flat response.
    # Bad flat pixels must not silently become usable data; none occur in retained area.
    valid_flat=np.isfinite(flat)&(flat>0)
    if not valid_flat[20:262,20:1000].all(): raise ValueError('Bad flat pixels in science region.')
    gal=np.divide(raw-bias,flat,out=np.full_like(raw,np.nan),where=valid_flat)
    lamp=np.divide(raw_lamp-bias,flat,out=np.full_like(raw,np.nan),where=valid_flat)
    print('Step 7: corrected galaxy [150,150] =',gal[150,150],'normalized ADU')
    print('Step 7: corrected lamp [150,150] =',lamp[150,150],'normalized ADU')
    write_fits('master_bias.fits',bias,header,'Median of frames 334-343.')
    write_fits('master_flat.fits',flat,header,'Bias-subtracted normalized median of frames 324-333.')
    write_fits('galaxy_calibrated.fits',gal,header,'Master bias subtracted; divided by master flat.')
    write_fits('lamp_calibrated.fits',lamp,lamp_header,'Master bias subtracted; divided by master flat.')

    # Step 8 | Locate the galaxy center
    # The median across spectral columns gives a spatial brightness profile.
    # Exclude the slit edges before finding its peak.
    profile=np.nanmedian(gal,axis=1)
    trimmed_profile=profile.copy()
    trimmed_profile[:VALID_ROWS[0]]=0
    trimmed_profile[VALID_ROWS[1]:]=0
    center=int(np.argmax(trimmed_profile))
    print('\nStep 8: brightness peak original row =',center)
    print('Step 8: useful galaxy stripe centers (inclusive) =',GALAXY_CENTER_RANGE)

    # Step 9 | Extract five-row median spectra
    # Use the same stripes for the galaxy and lamp so their shifts can be
    # compared at the same positions. g and l are their extracted spectra,
    # ys stores original detector row centers, and k is the reference index.
    g,ys,k=extract_stripes(gal,center,*VALID_ROWS,STRIPE_HEIGHT)
    l,_,_=extract_stripes(lamp,center,*VALID_ROWS,STRIPE_HEIGHT)
    print('Step 9: number of stripes =',len(g),'; reference stripe index =',k)
    print('Step 9: original stripe centers =',ys)

    # Step 10 | Estimate the sky spectrum
    # Take the background from the outer rows on one side of the galaxy,
    # where the spatial profile in Figure 03 is near its baseline.
    sky_mask=(ys>=SKY_CENTER_RANGE[0])&(ys<=SKY_CENTER_RANGE[1])
    sky_low=int(ys[sky_mask].min()-2)
    sky_high=int(ys[sky_mask].max()+3)
    # Column medians of 25 original rows suppress isolated cosmic rays/bad pixels.
    sky=np.nanmedian(gal[sky_low:sky_high],axis=0)
    naive=g.copy()-sky
    print('Step 10: sky original rows [low, high) =',sky_low,sky_high)

    # Steps 11–12 | Measure instrumental shifts
    # The lamp has fixed emission wavelengths. Apparent displacements
    # relative to its central stripe trace distortion along the slit.
    # Use the unshifted sky subtraction as a comparison for Figure 04.
    lamp_shifts,lamp_diag=all_shifts(l,k,LAMP_X_RANGE,maxlag=10)
    naive_shifts,_=all_shifts(naive,k,GALAXY_X_RANGE)
    raw_shifts,_=all_shifts(g,k,LAMP_X_RANGE)
    sky_shift=float(np.mean(lamp_shifts[sky_mask]))
    print('Steps 11-12: intrinsic lamp shift range =',lamp_shifts.min(),lamp_shifts.max(),'pixel')

    # Step 13 | Align and subtract the sky in each stripe
    # Shift the sky estimate from its own mean lamp offset to the lamp
    # offset at the target stripe. Interpolate the sky template only.
    print('Step 13: mean intrinsic sky shift =',sky_shift,'pixel')
    x=np.arange(g.shape[1],dtype=float)
    # Positive delta moves a sky feature right: shifted(x)=original(x-delta).
    clean=np.array([row-splinterp(x-(s-sky_shift),x,sky) for row,s in zip(g,lamp_shifts)])
    # Preserve original image coordinates for the explicitly requested [150,150].
    full_shifts=np.interp(np.arange(gal.shape[0]),ys,lamp_shifts)
    clean_full=np.full_like(gal,np.nan)
    for y in range(VALID_ROWS[0],VALID_ROWS[1]):
        clean_full[y]=gal[y]-splinterp(x-(full_shifts[y]-sky_shift),x,sky)
    # Mask extrapolated spectral edges in scientific outputs.
    clean[:,:20]=np.nan
    clean[:,1000:]=np.nan
    clean_full[:,:20]=np.nan
    clean_full[:,1000:]=np.nan
    print('Step 13: sky-subtracted original pixel [150,150] =',clean_full[150,150])
    write_fits('galaxy_sky_subtracted.fits',clean_full,header,'Shifted sky subtracted; original pixel coordinates; invalid edges NaN.')
    # Striped products have explicit row-coordinate table; remove inherited row WCS.
    stripe_header=header.copy()
    for key in ['CRVAL2','CRPIX2','CDELT2','CTYPE2']: stripe_header.remove(key,ignore_missing=True)
    stripe_header['CTYPE2']='STRIPE'
    stripe_header['HISTORY']='Original row centers saved in stripe_coordinates.csv.'
    write_fits('galaxy_stripes.fits',clean,stripe_header,'Five-row medians; intrinsic-shift-adjusted sky subtraction.')
    write_fits('lamp_stripes.fits',l,stripe_header,'Five-row medians, same positions as galaxy.')
    np.savetxt(PRODUCTS/'stripe_coordinates.csv',np.c_[np.arange(len(ys)),ys],delimiter=',',header='stripe_index,original_row_center',comments='',fmt='%d')

    # Steps 14–15 | Measure rotation shifts and select usable spectra
    # Subtract each lamp shift from its galaxy shift to isolate motion
    # relative to the central stripe. Figure 05 shows the quality cuts.
    doppler,diagnostics=all_shifts(clean,k,GALAXY_X_RANGE)
    corrected=doppler-lamp_shifts
    quality=np.array([d['quality'] for d in diagnostics])

    # Estimate continuum noise with the scaled median absolute deviation.
    # Columns 750:950 lie redward of the galaxy lines used for correlation.
    # The H-alpha peak and the correlation strength screen out weak or
    # ambiguous matches. Require a successful Gaussian peak fit as well.
    noise=1.4826*np.nanmedian(np.abs(clean[:,750:950]-np.nanmedian(clean[:,750:950],axis=1)[:,None]),axis=1)
    line_snr=(np.nanmax(clean[:,405:445],axis=1)-np.nanmedian(clean[:,375:390],axis=1))/noise
    spatial=(ys>=GALAXY_CENTER_RANGE[0])&(ys<=GALAXY_CENTER_RANGE[1])
    good=spatial&(quality>=MIN_CORRELATION)&(line_snr>=MIN_LINE_SNR)&np.array([d['status']=='gaussian' for d in diagnostics])
    assert abs(corrected[k])<1e-6 and good[k]
    print('\nSteps 14-15: retained original rows =',ys[good])
    print('Steps 14-15: corrected center shift =',corrected[k],'pixel')
    print('Steps 14-15: retained/extracted =',good.sum(),len(g))

    # Steps 16–17 | Identify lamp lines and measure dispersion
    # The nominal pixel positions in LAMP_MATCHES seed Gaussian fits.
    # Widely separated endpoints give a longer baseline for the slope.
    # Residuals at intermediate lines check the linear calibration.
    # Fit the required two endpoint lines; use all others only to validate the scale.
    centroids=[]
    centroid_errors=[]
    for guess,wave in LAMP_MATCHES:
        p,cov=fit_line(x,l[k],guess,4 if guess==1018 else 5)
        centroids.append(p[1])
        centroid_errors.append(np.sqrt(cov[1,1]))
    centroids=np.array(centroids)
    centroid_errors=np.array(centroid_errors)
    wavelengths=np.array([t[1] for t in LAMP_MATCHES])
    separation=centroids[-1]-centroids[0]
    dispersion=(wavelengths[-1]-wavelengths[0])/separation
    dispersion_error=dispersion*np.hypot(centroid_errors[0],centroid_errors[-1])/separation
    intercept=wavelengths[0]-dispersion*centroids[0]
    wave=x*dispersion+intercept
    cal_residual=wavelengths-(intercept+dispersion*centroids)
    quadratic=np.polyfit(centroids,wavelengths,2)

    # Step 18 | Convert corrected shifts to line-of-sight velocities
    # Multiplying by the dispersion gives a wavelength shift. Using the
    # observed central H-alpha wavelength gives a differential Doppler
    # velocity relative to the galaxy center.
    ha,ha_cov=fit_line(x,clean[k],422,7)
    lambda_ref=intercept+dispersion*ha[1]
    velocity_scale=C_KMS*dispersion/lambda_ref
    velocity=corrected*velocity_scale
    print('\nSteps 16-17: atlas: saved NIST air wavelengths + Palomar DBSP atlas in reference/.')
    print('Step 17: endpoint centroids =',centroids[[0,-1]],'+/-',centroid_errors[[0,-1]],'pixel')
    print('Step 17: dispersion =',dispersion,'+/-',dispersion_error,'Angstrom/pixel (formal)')
    print('Step 17: largest intermediate line residual =',np.max(np.abs(cal_residual)),'Angstrom')
    print('Step 18: observed central H-alpha wavelength =',lambda_ref,'Angstrom')
    print('Step 18: velocity scale =',velocity_scale,'km/s per original pixel')
    print('Step 18: H-alpha optical cz check =',C_KMS*(lambda_ref/HALPHA_AIR_A-1),'km/s')
    np.savetxt(PRODUCTS/'wavelength_calibration.csv',np.c_[centroids,centroid_errors,wavelengths,cal_residual],delimiter=',',header='centroid_pixel,sigma_pixel,air_wavelength_A,linear_residual_A',comments='')

    # Step 19 | Estimate the velocity uncertainty
    # Use the scatter about a smooth cubic as a common velocity error.
    # The fit describes the overall trend and provides a scatter estimate.
    offsets=ys-center
    poly=np.polynomial.Polynomial.fit(offsets[good],velocity[good],VELOCITY_POLYNOMIAL_DEGREE)
    residual=velocity[good]-poly(offsets[good])
    sigma_v=float(np.std(residual,ddof=1))
    sigma_v_dof=float(np.sqrt(np.sum(residual**2)/(good.sum()-VELOCITY_POLYNOMIAL_DEGREE-1)))
    sigma_v5=float(np.std(velocity[good]-np.polynomial.Polynomial.fit(offsets[good],velocity[good],5)(offsets[good]),ddof=1))

    # Step 20 | Estimate the distance
    # Apply the handout's low-redshift Hubble relation in Mpc.
    distance=SYSTEMIC_KMS/H0

    # Step 21 | Convert original row offsets to projected radii
    # Use the header plate scale in arcseconds per original pixel and the
    # small-angle relation. Retain the sign for the rotation curve.
    pixel_kpc=1000*distance*float(header['CCDSCALE'])/206264.806247
    signed_radius=offsets*pixel_kpc
    radius=np.abs(signed_radius)
    sigma_radius=SIGMA_Y_PIX*pixel_kpc

    # Steps 22–23 | Estimate enclosed mass and propagate uncertainty
    # For circular motion in a spherical potential, M = R*v**2/G.
    # Propagate the radius and velocity terms through this expression.
    mass,sigma_mass=mass_uncertainty(radius,velocity,sigma_radius,sigma_v,G_UNITS)
    print('\nStep 19: cubic residual sample SD =',sigma_v,'km/s (adopted)')
    print('Step 19: residual dof-corrected RMS =',sigma_v_dof,'km/s; degree-5 sample SD =',sigma_v5)
    print('Step 20: D = cz/H0 =',distance,'Mpc (prescribed low-z approximation)')
    print('Step 21: CCDSCALE =',header['CCDSCALE'],'arcsec/pixel; spatial scale =',pixel_kpc,'kpc/pixel')
    print('Step 21: radius uncertainty per stripe =',sigma_radius,'kpc')
    print('Steps 22-23: max radius =',radius[good].max(),'kpc; mass there =',mass[good][np.argmax(radius[good])],'+/-',sigma_mass[good][np.argmax(radius[good])],'solar masses')

    # Step 24 | Compare outer rotation with a concentrated-mass model
    # Fold the two sides to compare speed magnitudes at positive radii.
    # Fit beyond the inner rise, using the same points for both models.
    # Fold by radius; never fit signed velocities as circular speeds or add two
    # sides' enclosed masses. A shared radius samples the same enclosed mass.
    outer=good&(radius>=OUTER_RADIUS_KPC)
    r_out=radius[outer]
    v_out=np.abs(velocity[outer])
    n_outer=int(outer.sum())
    vflat=float(v_out.mean())
    chi_flat=float(np.sum(((v_out-vflat)/sigma_v)**2))
    basis=r_out**-.5
    kepler_A=float(np.sum(basis*v_out)/np.sum(basis*basis))
    chi_kepler=float(np.sum(((v_out-kepler_A*basis)/sigma_v)**2))
    kepler_p=float(chi2.sf(chi_kepler,n_outer-1))
    slope,cov=np.polyfit(np.log(r_out),np.log(v_out),1,w=v_out/sigma_v,cov='unscaled')
    beta=float(slope[0])
    sigma_beta=float(np.sqrt(cov[0,0]))

    # Sensitivity checks | Sky subtraction and spectral window
    # Sky-line residual diagnostic excludes galaxy emission windows.
    sky_windows=np.r_[np.arange(495,515),np.arange(535,555),np.arange(590,625)]
    naive_cont=naive-np.nanmedian(naive[:,750:950],axis=1)[:,None]
    clean_cont=clean-np.nanmedian(clean[:,750:950],axis=1)[:,None]
    rms_before=float(np.sqrt(np.nanmean(naive_cont[good][:,sky_windows]**2)))
    rms_after=float(np.sqrt(np.nanmean(clean_cont[good][:,sky_windows]**2)))
    # Independent H-alpha-only and alternate-sky consistency checks.
    ha_shifts,_=all_shifts(clean,k,(405,442))
    ha_delta=(ha_shifts-doppler)*velocity_scale
    alt_sky=np.nanmedian(gal[237:257],axis=0)
    alt_shift=float(np.mean(lamp_shifts[(ys>=239)&(ys<=254)]))
    alt_clean=np.array([row-splinterp(x-(s-alt_shift),x,alt_sky) for row,s in zip(g,lamp_shifts)])
    alt_doppler,_=all_shifts(alt_clean,k,GALAXY_X_RANGE)
    alt_delta=(alt_doppler-doppler)*velocity_scale
    print('\nStep 24: folded outer-radius test, R >=',OUTER_RADIUS_KPC,'kpc; N =',n_outer)
    print('Step 24: flat speed =',vflat,'km/s; chi2 =',chi_flat,'dof =',n_outer-1)
    print('Step 24: Keplerian chi2 =',chi_kepler,'dof =',n_outer-1,'conditional p =',kepler_p)
    print('Step 24: outer log V/log R slope =',beta,'+/-',sigma_beta,'(Keplerian: -0.5)')
    print('Step 24: interpretation: extended gravitating mass; dark-matter evidence conditional on baryonic distribution, not a unique measured dark-matter fraction.')
    print('Validation: sky-window RMS before/after shifted subtraction =',rms_before,rms_after)
    print('Validation: H-alpha-only vs 5-line shift RMS =',np.sqrt(np.mean(ha_delta[good]**2)),'km/s')
    print('Validation: alternate sky region velocity RMS difference =',np.sqrt(np.mean(alt_delta[good]**2)),'km/s')

    table=np.c_[np.arange(len(ys)),ys,good.astype(int),lamp_shifts,doppler,corrected,quality,line_snr,signed_radius,np.full(len(ys),sigma_radius),velocity,np.full(len(ys),sigma_v),mass,sigma_mass]
    columns='stripe,row_center,accepted,lamp_shift_pix,galaxy_shift_pix,corrected_shift_pix,cc_peak,halpha_peak_snr,signed_radius_kpc,sigma_radius_kpc,velocity_kms,sigma_velocity_kms,enclosed_mass_msun,sigma_mass_msun'
    np.savetxt(PRODUCTS/'all_stripes.csv',table,delimiter=',',header=columns,comments='')
    np.savetxt(PRODUCTS/'rotation_curve.csv',table[good],delimiter=',',header=columns,comments='')
    with open(PRODUCTS/'rejection_reasons.csv','w') as f:
        w=csv.writer(f);w.writerow(['stripe','row','accepted','reason'])
        for i,y in enumerate(ys):
            reasons=[]
            if not spatial[i]: reasons.append('outside coherent emission-line region')
            if quality[i]<MIN_CORRELATION: reasons.append('correlation peak below 0.25')
            if line_snr[i]<MIN_LINE_SNR: reasons.append('Halpha peak SNR below 5')
            if diagnostics[i]['status']!='gaussian': reasons.append(diagnostics[i]['status'])
            w.writerow([i,y,int(good[i]),'; '.join(reasons) or 'retained'])

    # Diagnostic figures | Calibration, extraction, and interpretation
    # Figures cover every plotted handout deliverable, with consolidated panels.

    # Figure 02 | Raw data, master calibrations, and corrected galaxy
    fig,axs=plt.subplots(2,2,figsize=(8,5))
    for ax,image,title in zip(axs.ravel(),[raw,bias,flat,gal],['Raw galaxy','Master bias','Normalized master flat','Bias / flat corrected galaxy']):
        lim=np.nanpercentile(image,[5,99])
        im=ax.imshow(image,origin='lower',aspect='auto',vmin=lim[0],vmax=lim[1],cmap='magma')
        ax.set(title=title,xlabel='Spectral pixel x',ylabel='Original row y')
        fig.colorbar(im,ax=ax,pad=.01)
    save_figure(fig,'02_frame_calibration')

    # Figure 03 | Spatial profile, extracted stripes, and sky spectrum
    fig,axs=plt.subplots(2,2,figsize=(8,5))
    axs[0,0].plot(profile,label='Column median')
    axs[0,0].plot(trimmed_profile,alpha=.7,label='Edges zeroed')
    axs[0,0].axvline(center,color='k',ls='--')
    axs[0,0].axvspan(sky_low,sky_high,color='C2',alpha=.2,label='Sky')
    axs[0,0].axvspan(62,222,color='C1',alpha=.12,label='Accepted stripes')
    axs[0,0].legend(fontsize=7)
    axs[0,0].set(xlabel='Original row',ylabel='Median counts')
    axs[0,1].imshow(g,origin='lower',aspect='auto',vmin=10,vmax=90,cmap='magma')
    axs[0,1].set(xlabel='x',ylabel='Stripe index',title='5-row median galaxy')
    axs[1,0].plot(x,g[k],lw=.7,label='Central stripe')
    axs[1,0].plot(x,sky,lw=.7,label='Sky')
    axs[1,0].legend()
    axs[1,0].set(xlabel='x',ylabel='Counts')
    axs[1,1].imshow(l,origin='lower',aspect='auto',vmin=0,vmax=600,cmap='magma')
    axs[1,1].set(xlabel='x',ylabel='Stripe index',title='5-row median lamp')
    save_figure(fig,'03_extraction')

    # Figure 04 | Compare sky corrections and the measured shifts
    fig,axs=plt.subplots(2,2,figsize=(8,5))
    for ax,a,title in zip(axs[0],[naive,clean],['Unshifted sky subtraction','Shifted sky subtraction']):
        im=ax.imshow(a-np.nanmedian(a[:,750:950],axis=1)[:,None],origin='lower',aspect='auto',vmin=-10,vmax=50,cmap='magma',extent=[0,1024,ys[0]-2.5,ys[-1]+2.5])
        ax.set(xlim=(370,725),xlabel='Spectral pixel',ylabel='Original row',title=title)
    axs[1,0].plot(ys,lamp_shifts,'o-',ms=3,label='Lamp intrinsic')
    axs[1,0].plot(ys,raw_shifts,'o-',ms=3,label='Galaxy + sky, full spectrum')
    axs[1,0].set(xlabel='Original row',ylabel='Shift (pixel)')
    axs[1,0].legend(fontsize=8)
    axs[1,1].plot(ys,naive_shifts,'.-',label='Unshifted sky')
    axs[1,1].plot(ys,doppler,'.-',label='Shifted sky')
    axs[1,1].plot(ys[good],corrected[good],'ko',ms=3,label='Intrinsic corrected / retained')
    axs[1,1].set(xlabel='Original row',ylabel='Shift (pixel)')
    axs[1,1].legend(fontsize=7)
    save_figure(fig,'04_sky_and_shifts')

    # Figure 05 | Show the correlation and H-alpha selection criteria
    fig,axs=plt.subplots(2,1,figsize=(10,5),sharex=True)
    axs[0].plot(ys,quality,'o-')
    axs[0].axhline(MIN_CORRELATION,ls='--',color='k')
    axs[0].set(ylabel='Correlation peak')
    axs[1].plot(ys,line_snr,'o-')
    axs[1].axhline(MIN_LINE_SNR,ls='--',color='k')
    axs[1].set(xlabel='Original row',ylabel='H-alpha peak / noise',yscale='log')
    for ax in axs: ax.axvspan(62,222,color='C2',alpha=.15)
    save_figure(fig,'05_quality_selection')


    # Figure 06 | Compare the lamp with the reference atlas
    # Synthetic atlas is created from saved NIST data, not claimed to be an observed lamp.
    atlas=np.genfromtxt(ROOT/'reference/nist_near_lines.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    grid=np.linspace(6480,7200,10000)
    synthetic=np.zeros_like(grid)
    for row in atlas:
        if row['species'].endswith(' II'): continue # low-pressure neutral NeAr lamp
        synthetic+=row['relative_intensity']*np.exp(-.5*((grid-row['wavelength_air_A'])/.85)**2)
    np.savetxt(PRODUCTS/'synthetic_atlas.csv',np.c_[grid,synthetic],delimiter=',',header='air_wavelength_A,arbitrary_relative_intensity',comments='')
    plt.rcParams.update({'font.size':8})
    fig,axs=plt.subplots(3,1,figsize=(4,4.6))
    axs[0].plot(wave,l[k]/1000,lw=.8)
    axs[0].set(xlim=(6500,7200),ylabel='Lamp (1000 counts)')
    for p,w in zip(centroids,wavelengths): axs[0].axvline(w,color='k',alpha=.2,lw=.6)
    axs[1].plot(grid,synthetic,lw=.8,color='C1')
    axs[1].set(xlim=(wave[0],wave[-1]),ylabel='Atlas (relative)',xlabel='Air wavelength (Angstrom)')
    axs[2].errorbar(centroids,cal_residual,xerr=centroid_errors,fmt='o',ms=4)
    axs[2].axhline(0,color='k',lw=.5)
    axs[2].set(xlabel='Lamp centroid (original pixel)',ylabel='Residual (Angstrom)')
    save_figure(fig,'06_wavelength_atlas')
    plt.rcParams.update({'font.size':10})

    # Figure 07 | Inspect Gaussian fits to the two dispersion endpoints
    fig,axs=plt.subplots(1,2,figsize=(10,3.5))
    for ax,guess in zip(axs,[40,1018]):
        p,cov=fit_line(x,l[k],guess,4 if guess==1018 else 5)
        xx=np.linspace(guess-5,min(1023,guess+5),200)
        use=np.abs(x-guess)<=5
        ax.plot(x[use],l[k,use],'o',label='Lamp samples')
        ax.plot(xx,gaussian(xx,*p),label=f'Center {p[1]:.4f}')
        ax.set(xlabel='Original pixel',ylabel='Counts')
        ax.legend(fontsize=8)
    save_figure(fig,'07_endpoint_fits')
    plt.rcParams.update({'font.size':8})

    # Figure 08 | Show signed velocities and residuals about the cubic
    fig,axs=plt.subplots(2,1,figsize=(4,4),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    axs[0].errorbar(signed_radius[good],velocity[good],xerr=sigma_radius,yerr=sigma_v,fmt='o',ms=4,capsize=2,label='Measured, corrected')
    xx=np.linspace(offsets[good].min(),offsets[good].max(),400)
    axs[0].plot(xx*pixel_kpc,poly(xx),label='Cubic for residual scale')
    axs[0].axhline(0,color='k',lw=.5)
    axs[0].legend(fontsize=8)
    axs[0].set(ylabel='Line-of-sight velocity (km/s)')
    axs[1].errorbar(signed_radius[good],residual,yerr=sigma_v,fmt='o',ms=3)
    axs[1].axhline(0,color='k',lw=.5)
    axs[1].set(xlabel='Signed major-axis distance (kpc)',ylabel='Residual (km/s)')
    save_figure(fig,'08_rotation_curve')
    plt.rcParams.update({'font.size':10})

    # Figure 09 | Show the spatial conversion and enclosed-mass profile
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    axs[0].errorbar(ys[good],signed_radius[good],yerr=sigma_radius,fmt='o',ms=3)
    axs[0].set(xlabel='Original row',ylabel='Signed radius (kpc)')
    for side,mark,label in [(-1,'o','Lower rows'),(1,'s','Upper rows')]:
        use=good&(np.sign(offsets)==side)
        axs[1].errorbar(radius[use],mass[use]/1e11,xerr=sigma_radius,yerr=sigma_mass[use]/1e11,fmt=mark,ms=4,capsize=2,label=label)
    axs[1].set(xlabel='Radius (kpc)',ylabel=r'$M(<R)$ ($10^{11}\ M_\odot$)')
    axs[1].legend(fontsize=8)
    save_figure(fig,'09_radius_and_mass')
    plt.rcParams.update({'font.size':8})

    # Figure 13 | Present the enclosed-mass profile in a single panel
    fig,ax=plt.subplots(figsize=(4,3.3))
    for side,mark,label in [(-1,'o','Lower rows'),(1,'s','Upper rows')]:
        use=good&(np.sign(offsets)==side)
        ax.errorbar(radius[use],mass[use]/1e11,xerr=sigma_radius,yerr=sigma_mass[use]/1e11,fmt=mark,ms=3,capsize=2,label=label)
    ax.set(xlabel='Radius (kpc)',ylabel=r'$M(<R)$ ($10^{11}\ M_\odot$)')
    ax.legend(fontsize=7)
    save_figure(fig,'13_mass_report')
    plt.rcParams.update({'font.size':10})
    plt.rcParams.update({'font.size':9})

    # Figure 10 | Compare outer rotation models and slit light
    fig,axs=plt.subplots(1,2,figsize=(8,3.8))
    for side,mark,label in [(-1,'o','Lower rows'),(1,'s','Upper rows')]:
        use=good&(np.sign(offsets)==side)
        axs[0].errorbar(radius[use],np.abs(velocity[use]),xerr=sigma_radius,yerr=sigma_v,fmt=mark,ms=4,capsize=2,label=label)
    rr=np.linspace(r_out.min(),r_out.max(),200)
    axs[0].plot(rr,np.full_like(rr,vflat),color='k',label='Outer constant speed')
    axs[0].plot(rr,kepler_A/np.sqrt(rr),'--',color='C3',label='Outer Keplerian fit')
    axs[0].set(xlabel='Radius (kpc)',ylabel='Speed (km/s)')
    axs[0].legend(fontsize=7)
    # Cumulative slit continuum is only a light proxy, never a calibrated mass.
    continuum=np.nanmedian(clean[:,750:950],axis=1)
    folded_r=np.arange(0,81,5)*pixel_kpc
    cumulative=np.array([np.sum(continuum[np.abs(offsets)<=r/pixel_kpc+1e-6]) for r in folded_r])
    cumulative/=cumulative[-1]
    axs[1].plot(folded_r,cumulative,'o-',ms=3,label='Cumulative slit continuum')
    norm_mass=mass[good&(radius>20)].mean()
    for side,mark,label in [(-1,'o','Mass: lower rows'),(1,'s','Mass: upper rows')]:
        use=good&(np.sign(offsets)==side)
        axs[1].plot(radius[use],mass[use]/norm_mass,mark,ms=3,label=label)
    axs[1].set(xlabel='Radius (kpc)',ylabel='Relative enclosed mass / slit light')
    axs[1].legend(fontsize=7)
    save_figure(fig,'10_extended_mass_test')

    # Figure 11 | Identify the central galaxy emission features
    fig,ax=plt.subplots(figsize=(10,3))
    ax.plot(wave,clean[k],lw=.7)
    for lab,guess in [('N II',397),('H-alpha',422),('N II',453),('S II',663),('S II',686)]:
        ax.axvline(wave[guess],alpha=.4,color='C1')
        ax.text(wave[guess],220,lab,rotation=90,va='top',fontsize=8)
    ax.set(xlim=(6740,6990),xlabel='Observed wavelength (Angstrom)',ylabel='Central-stripe counts')
    save_figure(fig,'11_central_emission_lines')

    # Figure 12 | Show how sky and window choices affect the velocities
    fig,ax=plt.subplots(figsize=(9,3.5))
    ax.plot(ys[good],ha_delta[good],'o-',label='H-alpha-only minus five-line')
    ax.plot(ys[good],alt_delta[good],'s-',label='Alternate sky minus adopted')
    ax.axhline(0,color='k',lw=.5)
    ax.axhspan(-sigma_v,sigma_v,color='gray',alpha=.12,label='Adopted velocity scatter')
    ax.set(xlabel='Original row',ylabel='Velocity difference (km/s)')
    ax.legend(fontsize=8)
    save_figure(fig,'12_sensitivity')

    result=dict(center_row=center,reference_stripe=k,n_stripes=len(g),accepted_stripes=int(good.sum()),
        distance_mpc=distance,spatial_scale_kpc_pixel=pixel_kpc,radius_error_kpc=sigma_radius,
        dispersion_A_pixel=dispersion,dispersion_formal_error=dispersion_error,
        endpoint_pixels=centroids[[0,-1]].tolist(),endpoint_errors=centroid_errors[[0,-1]].tolist(),
        central_halpha_A=lambda_ref,velocity_scale_kms_pixel=velocity_scale,
        wavelength_max_residual_A=float(np.max(np.abs(cal_residual))),
        local_quadratic_scale_A_pixel=float(2*quadratic[0]*ha[1]+quadratic[1]),
        velocity_error_kms=sigma_v,velocity_error_dof_kms=sigma_v_dof,degree5_error_kms=sigma_v5,
        max_radius_kpc=float(radius[good].max()),outermost_velocity_kms=float(velocity[good][-1]),
        outermost_mass_msun=float(mass[good][-1]),outermost_mass_error_msun=float(sigma_mass[good][-1]),
        outer_speed_kms=vflat,outer_speed_formal_error_kms=sigma_v/np.sqrt(n_outer),
        n_outer=n_outer,flat_chi2=chi_flat,kepler_chi2=chi_kepler,outer_dof=n_outer-1,
        kepler_conditional_p=kepler_p,outer_log_slope=beta,outer_log_slope_error=sigma_beta,
        sky_rms_unshifted=rms_before,sky_rms_shifted=rms_after,
        halpha_window_rms_difference_kms=float(np.sqrt(np.mean(ha_delta[good]**2))),
        alternate_sky_rms_difference_kms=float(np.sqrt(np.mean(alt_delta[good]**2))),tests=tests)
    (PRODUCTS/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    macros={'Distance':f'{distance:.2f}','SpatialScale':f'{pixel_kpc:.4f}','RadiusError':f'{sigma_radius:.4f}',
        'Dispersion':f'{dispersion:.6f}','DispersionError':f'{dispersion_error:.6f}',
        'LambdaCenter':f'{lambda_ref:.2f}','VelocityScale':f'{velocity_scale:.3f}',
        'VelocityError':f'{sigma_v:.1f}','VelocityDof':f'{sigma_v_dof:.1f}','VelocityFive':f'{sigma_v5:.1f}',
        'MaxRadius':f'{radius[good].max():.2f}','MaxMass':f'{mass[good][-1]/1e11:.2f}',
        'MaxMassError':f'{sigma_mass[good][-1]/1e11:.2f}','OuterSpeed':f'{vflat:.1f}',
        'OuterSpeedError':f'{sigma_v/np.sqrt(n_outer):.1f}','NOuter':str(n_outer),
        'FlatChi':f'{chi_flat:.2f}','KeplerChi':f'{chi_kepler:.2f}','OuterDof':str(n_outer-1),
        'Slope':f'{beta:.3f}','SlopeError':f'{sigma_beta:.3f}','SkyBefore':f'{rms_before:.2f}',
        'SkyAfter':f'{rms_after:.2f}','HaSensitivity':f'{result["halpha_window_rms_difference_kms"]:.1f}',
        'SkySensitivity':f'{result["alternate_sky_rms_difference_kms"]:.2f}'}
    (PRODUCTS/'results.tex').write_text(''.join('\\newcommand{\\'+name+'}{'+value+'}\n' for name,value in macros.items()))
    with open(PRODUCTS/'selected_rows.tex','w') as f:
        for i in np.flatnonzero(good)[::3]:
            f.write(f'{ys[i]} & {signed_radius[i]:.2f} & {velocity[i]:.1f} & {mass[i]/1e11:.2f} & {sigma_mass[i]/1e11:.2f} '+r'\\'+'\n')
    # Include a complete tabular rather than inputting rows inside an alignment:
    # this avoids LaTeX file-hook interactions with AASTeX/revtex.
    table_start = r'''\begin{tabular}{rrrrr}
\hline\hline
Row & Signed $R$ & $v$ & $M$ & $\sigma_M$ \\
 & (kpc) & (km s$^{-1}$) & \multicolumn{2}{c}{($10^{11}M_\odot$)} \\
\hline
'''
    table_end = r'''\hline
\end{tabular}
'''
    (PRODUCTS/'selected_table.tex').write_text(
        table_start+(PRODUCTS/'selected_rows.tex').read_text()+table_end)

    # Step 25 | Record run inputs and the Git history of the main script
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob('*.fits'))}
    (PRODUCTS/'input_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    git=subprocess.run(['git','log','--follow','--format=fuller','--',str(ROOT/'project_prakash.py')],cwd=ROOT,capture_output=True,text=True)
    git_text=git.stdout.strip()
    git_path=ROOT/'project-prakash-prob25-gitlog.txt'
    if git_text:
        git_path.write_text(git_text+'\n')
        print('\nStep 25: actual project Git history exported.')
    elif git_path.exists():
        print('\nStep 25: no local tracked history; preserved bundled source Git log.')
    else:
        git_path.write_text('No committed Git history exists for this main file.\n')
        print('\nStep 25: no tracked project history is available yet.')
    print('Step 25: supplied class log and dated analysis entries are included.')
    print('Completed all numerical analysis and figure generation. See products/results.json.')
    return result

if __name__=='__main__': main()
