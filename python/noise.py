"""
Shared CCD/CMOS noise model for Calibra (v4.16).

Before v4.16 the photometric error was computed as

    var = raw_flux/gain + A*s^2 + A^2*s^2/n_ann

where raw_flux is the aperture SUM including sky and pedestal (so the sky was
counted twice: once as Poisson noise of raw_flux and once through the measured
sky scatter s), and 'gain' was the single-frame gain even for averaged stacks.
On the AE UMa V stack (49-frame average) this overestimated faint-star errors
by about a factor 3.

The model used now (all quantities in ADU):

    var = F_net / g_eff  +  k^2 * A * s^2 * (1 + A / n_sky)

    F_net  net (background-subtracted) flux in the aperture
    g_eff  effective gain [e-/ADU]: gain * N for an AVERAGE of N frames
           (N from STACKCNT / NCOMBINE / NSTACK), gain for a SUM or single frame
    A      aperture area [px]
    s      sigma-clipped standard deviation of the sky annulus [ADU/px]
           (already contains sky Poisson noise, read noise and dark noise)
    n_sky  number of annulus pixels actually used (after sigma clipping)
    k      'sky noise factor' (>= 1) for pixel-to-pixel correlated noise in
           registered/interpolated stacks. Default 1. It can be measured with
           blank_sky_noise_factor() below (the pipeline prints it).

References: the CCD equation - Merline & Howell 1995, Exp. Astron. 6, 163; Howell,
Handbook of CCD Astronomy (2nd ed., 2006), sec. 4.4. Magnitude error 1.0857 / SNR
(1.0857 = 2.5 / ln 10).
"""
import numpy as np

STACK_KEYWORDS = ('STACKCNT', 'NCOMBINE', 'NSTACK', 'NSUBEXP', 'SNAPSHOT')


def stack_count(header):
    """Number of combined frames from the FITS header (1 if unknown)."""
    if header is None:
        return 1
    for key in STACK_KEYWORDS:
        try:
            n = int(header.get(key, 0) or 0)
        except (TypeError, ValueError):
            n = 0
        if n > 1:
            return n
    return 1


# v5.7.1: compare the gain of the active instrument setup with the camera driver's EGAIN keyword
GAIN_KEYWORDS = ('EGAIN', 'E-GAIN', 'GAIN_E')          # e-/ADU ('GAIN' is the camera's gain SETTING, e.g. 100)
_GAIN_WARNED = set()


def header_gain(header):
    """Gain in e-/ADU written by the capture software (EGAIN), or None."""
    if header is None:
        return None
    for k in GAIN_KEYWORDS:
        try:
            v = float(header.get(k))
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v > 0:
            return v
    return None


def check_header_gain(gain, header, tol=0.25, out=print):
    """Warn (once per combination and session) when the gain of the active setup differs from the
    frame's EGAIN by more than tol (relative). Returns the message or None. Only the error model
    depends on the gain - magnitudes and zero points do not."""
    eg = header_gain(header)
    try:
        g = float(gain)
    except (TypeError, ValueError):
        return None
    if eg is None or not np.isfinite(g) or g <= 0 or abs(g / eg - 1) <= tol:
        return None
    try:
        b = int(header.get('XBINNING', 1) or 1)
    except (TypeError, ValueError):
        b = 1
    if b > 1 and abs(g / (eg * b * b) - 1) <= tol:
        # v5.21.1: the camera AVERAGES the binned pixels (MWT ASI6200 / MaxIm, ASI2600 / NINA): the gain of a
        # binned pixel is EGAIN (per unbinned pixel) x bin^2 - measured 2026-12-20 by photon transfer
        return None
    key = (round(g, 3), round(eg, 3), b)
    if key in _GAIN_WARNED:
        return None
    _GAIN_WARNED.add(key)
    msg = (f"NOTE - gain check: the frame header gives EGAIN = {eg:.3f} e-/ADU (camera driver"
           f"{', per unbinned pixel' if b > 1 else ''}), the active instrument setup uses {g:.3f} e-/ADU "
           f"(Settings -> CCD). Only the error estimates depend on it (photon errors scale with "
           f"1/sqrt(gain)); check the setup.")
    if b > 1:
        msg += (f" At bin {b} the value of a binned pixel is EGAIN if the camera sums the pixels and "
                f"EGAIN x {b * b} = {eg * b * b:.3f} if it averages them (MWT and ASI2600 average); the setup fits neither.")
    if out:
        out(msg)
    return msg


def effective_gain(gain, header=None, stack_mode='average'):
    """
    Effective gain [e-/ADU] of an image.

    stack_mode: 'average' (pixel values are the mean of N frames: noise in ADU
    is reduced, so g_eff = gain * N), 'sum' (g_eff = gain) or 'none'
    (ignore stack keywords).
    Returns (g_eff, N).
    """
    try:
        g = float(gain)
    except (TypeError, ValueError):
        g = 1.0
    if not np.isfinite(g) or g <= 0:
        g = 1.0
    try:
        check_header_gain(g, header)          # v5.7.1 (once per session and combination)
    except Exception:
        pass
    n = stack_count(header)
    if str(stack_mode).lower() == 'average' and n > 1:
        return g * n, n
    return g, n


def flux_variance(net_flux, area, sky_std, n_sky, g_eff, sky_factor=1.0):
    """Variance [ADU^2] of a background-subtracted aperture flux (see module doc)."""
    n_sky = max(int(n_sky), 1)
    k2 = float(sky_factor) ** 2 if sky_factor and sky_factor > 0 else 1.0
    return max(float(net_flux), 0.0) / g_eff + k2 * area * sky_std ** 2 * (1.0 + area / n_sky)


def sky_stats(pixels, sigma=3.0, maxiters=5):
    """Sigma-clipped (median, std, n_used) of sky pixels (same algorithm as
    astropy sigma_clip with median/std; v4.17: plain-numpy implementation,
    see python/fastphot.fast_sky_stats)."""
    from python.fastphot import fast_sky_stats
    return fast_sky_stats(pixels, sigma=sigma, maxiters=maxiters)


def blank_sky_noise_factor(image, star_xy, aperture_radius, annulus_inner, annulus_outer,
                           n_samples=1500, avoid_radius=None, rng_seed=1):
    """
    Empirical check of the noise model on empty sky.

    Places apertures at random positions at least `avoid_radius` px from every
    star in star_xy (0-based pixel coordinates), measures the background-
    subtracted aperture sums and compares their scatter with the prediction
    sqrt(A*s^2*(1 + A/n_sky)). Returns (factor, measured_rms, predicted_rms, n)
    or None. factor ~ 1 means the sky term is right; > 1 indicates correlated
    noise (typical for registered stacks).
    """
    from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
    from astropy.stats import mad_std
    img = np.asarray(image, dtype=float)
    ny, nx = img.shape
    if avoid_radius is None:
        avoid_radius = annulus_outer + 3 * aperture_radius
    margin = int(np.ceil(annulus_outer)) + 2
    rng = np.random.default_rng(rng_seed)
    cand = np.column_stack([rng.uniform(margin, nx - margin, n_samples * 4),
                            rng.uniform(margin, ny - margin, n_samples * 4)])
    if star_xy is not None and len(star_xy):
        from scipy.spatial import cKDTree
        tree = cKDTree(np.asarray(star_xy, dtype=float))
        d, _ = tree.query(cand)
        cand = cand[d > avoid_radius]
    cand = cand[:n_samples]
    if len(cand) < 50:
        return None
    ap = CircularAperture(cand, r=aperture_radius)
    an = CircularAnnulus(cand, r_in=annulus_inner, r_out=annulus_outer)
    sums = aperture_photometry(img, ap, method='exact')['aperture_sum']
    nets, preds = [], []
    for i, m in enumerate(an.to_mask(method='center')):
        med, std, n = sky_stats(m.get_values(img))
        if n < 10 or not np.isfinite(med):
            continue
        nets.append(float(sums[i]) - med * ap.area)
        preds.append(np.sqrt(ap.area * std ** 2 * (1 + ap.area / n)))
    if len(nets) < 50:
        return None
    measured = float(mad_std(nets))
    predicted = float(np.median(preds))
    if predicted <= 0:
        return None
    return measured / predicted, measured, predicted, len(nets)


def ensemble_zero_point(zps, errs, clip=3.0, floor=0.01):
    """v5.23: zero point of an ensemble of comparison stars (calibrated light curves) - ensemble
    differential photometry in the sense of Honeycutt, R. K. 1992, PASP 104, 435.

    zps:  per-star zero points (catalogue mag - instrumental mag), errs: their photometric errors.
    Weighted mean with weights 1/(err^2 + floor^2) - the floor (0.01 mag) stands for the catalogue
    error, so one very bright star does not take all the weight. With 3 or more stars, stars more
    than `clip` x the robust scatter (1.4826 MAD, at least the floor) from the median are left out,
    iterated until nothing changes (Rousseeuw & Croux 1993, JASA 88, 1273, for the MAD scale).
    Error: max(scatter / sqrt(N), sqrt(1 / sum w)) - the larger of the measured scatter and what the
    errors of the stars alone give; for a single star its own error (+ floor), no fixed 0.01.
    Before 5.23 this was a plain mean, no clipping, and 0.01 for a single star.
    Returns (zp, zp_err, keep) with keep a boolean array (False = clipped); (nan, nan, keep) if empty.
    """
    z = np.asarray(zps, float)
    e = np.asarray(errs, float)
    e = np.where(np.isfinite(e) & (e > 0), e, 0.05)
    keep = np.isfinite(z)
    if not keep.any():
        return np.nan, np.nan, keep
    if keep.sum() >= 3 and clip:
        for _ in range(5):
            med = np.median(z[keep])
            sig = max(1.4826 * np.median(np.abs(z[keep] - med)), floor)
            new = np.isfinite(z) & (np.abs(z - med) <= clip * sig)
            if new.sum() < 2 or (new == keep).all():
                break
            keep = new
    w = 1.0 / (e[keep] ** 2 + floor ** 2)
    zp = float(np.sum(w * z[keep]) / np.sum(w))
    n = int(keep.sum())
    err_w = float(np.sqrt(1.0 / np.sum(w)))
    err_s = float(np.std(z[keep], ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return zp, max(err_w, err_s), keep
