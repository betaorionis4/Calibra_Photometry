import numpy as np
import warnings
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from astropy.nddata import Cutout2D
from astropy.modeling import models, fitting
from astropy.utils.exceptions import AstropyWarning

_SIGMA_MIN = 1.1754943508222875e-38      # lower bound of Gaussian2D.x_stddev / y_stddev in astropy


class _P:
    """Parameter value holder with the .value attribute of an astropy Parameter."""
    __slots__ = ('value',)

    def __init__(self, v):
        self.value = float(v)


class _GaussFit:
    """Result of _fit_gaussian2d with the attributes the caller used from the astropy model."""
    def __init__(self, p):
        self.p = p
        self.amplitude, self.x_mean, self.y_mean, self.x_stddev, self.y_stddev, self.theta = (_P(v) for v in p)

    def __call__(self, x, y):
        return models.Gaussian2D.evaluate(x, y, *self.p)


def _fit_gaussian2d(xx, yy, z, amp, cx, cy, sigma0=2.0):
    """v5.26: the fit of astropy's LevMarLSQFitter for a Gaussian2D (same model functions
    Gaussian2D.evaluate / fit_deriv, same scipy.optimize.leastsq call with the analytic Jacobian,
    maxfev 100, xtol 1e-7, sigma bounded below as astropy does) - without the model and fitter
    overhead, about 2x faster (1.3 -> 0.6 ms per star). Raises ValueError like astropy for
    non-finite values."""
    from scipy.optimize import leastsq
    x = xx.ravel().astype(float)
    y = yy.ravel().astype(float)
    zz = np.ravel(z).astype(float)
    ev = models.Gaussian2D.evaluate
    dv = models.Gaussian2D.fit_deriv

    def _clip(p):
        q = np.array(p, float)
        q[3] = max(q[3], _SIGMA_MIN)
        q[4] = max(q[4], _SIGMA_MIN)
        return q

    def _res(p):
        r = ev(x, y, *_clip(p)) - zz
        if not np.all(np.isfinite(r)):
            raise ValueError("non-finite value in the fit")
        return r

    def _jac(p):
        return np.array([np.ravel(d) for d in dv(x, y, *p)])

    p0 = np.array([amp, cx, cy, sigma0, sigma0, 0.0], float)
    p, *_ = leastsq(_res, p0, Dfun=_jac, col_deriv=True, maxfev=100,
                    epsfcn=fitting.DEFAULT_EPS ** 2, xtol=fitting.DEFAULT_ACC, full_output=True)
    return _GaussFit(_clip(p))


def refine_coordinates_psf(image_data, results, box_size, aperture_radius, saturation_limit, max_plots_to_show, plot_output_dir=None, base_filename="", print_psf_fitting=False):
    """Refine the star positions with a 2-D Gaussian fit in a box_size cut-out (v5.26: scipy leastsq
    with astropy's Gaussian2D model and derivatives, the settings of LevMarLSQFitter) and measure the FWHM = 2.355 sigma (2 sqrt(2 ln 2) sigma; mean of the x and y
    widths). A fitted centre that moves by more than max(1.5 px, FWHM/2) is not used. Saturated
    stars (peak above saturation_limit) are flagged. (The neighbour subtraction in neighbours.py uses
    a Moffat profile for the wings; for the centre and FWHM the Gaussian is sufficient.)
    Up to max_plots_to_show diagnostic plots are saved to plot_output_dir (v5.29: the display_plots
    parameter is gone - the Agg backend in a worker thread cannot show windows).
    Updates `results` in place; returns the median FWHM in pixels (None if no star was fitted)."""
    if print_psf_fitting:
        print("=================================================================")
        print("--- 2. PSF Modeling & Coordinate Refinement ---")
        print("=================================================================\n")
    plots_shown = 0

    all_fwhms = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AstropyWarning)
        for rs in results:
            star_id = rs['id']
            x = rs['x'] - 1 if rs['x'] is not None else None
            y = rs['y'] - 1 if rs['y'] is not None else None
            if x is None or y is None: continue

            try:
                cutout = Cutout2D(image_data, (x, y), box_size)
            except Exception:
                continue

            stamp = cutout.data
            sy, sx = stamp.shape
            if sy < 4 or sx < 4:
                continue

            yy, xx = np.mgrid[:sy, :sx]
            cx, cy = cutout.to_cutout_position((x, y))

            bg_guess = np.median(stamp)
            amp_guess = np.max(stamp) - bg_guess
            # v5.23: saturation is tested inside the aperture only - a saturated neighbour elsewhere in
            # the box no longer marks the star as saturated
            r_sat = max(float(aperture_radius or 0), 2.0)
            in_ap = (xx - cx) ** 2 + (yy - cy) ** 2 <= r_sat ** 2
            peak_adu = np.max(stamp[in_ap]) if in_ap.any() else np.max(stamp)
            is_saturated = peak_adu > saturation_limit
            rs['saturated'] = is_saturated
            sat_status = "SATURATED!" if is_saturated else "OK"

            data_to_fit = stamp - bg_guess

            try:
                g_fit = _fit_gaussian2d(xx, yy, data_to_fit, amp_guess, cx, cy)
                # v4.15: check both widths (sign of a fitted Gaussian sigma is arbitrary)
                if (abs(g_fit.x_stddev.value) > box_size or abs(g_fit.y_stddev.value) > box_size
                        or g_fit.amplitude.value <= 0):
                    raise ValueError("Calculus Diverged")
            except Exception:
                # print(f"[{star_id}] FAILED PSF FIT")
                continue

            fwhm_x = g_fit.x_stddev.value * 2.355
            fwhm_y = g_fit.y_stddev.value * 2.355
            # v4.15: abs() of each width (was abs of the mean, wrong if the fitted widths had opposite signs)
            avg_fwhm = (abs(fwhm_x) + abs(fwhm_y)) / 2.0
            all_fwhms.append(avg_fwhm)

            psf_integral_flux = 2 * np.pi * g_fit.amplitude.value * abs(g_fit.x_stddev.value * g_fit.y_stddev.value)
            pixel_flux_sum = np.sum(data_to_fit)
            diff_percent = ((psf_integral_flux - pixel_flux_sum) / pixel_flux_sum * 100) if pixel_flux_sum != 0 else 0.0

            fit_x_cutout = g_fit.x_mean.value
            fit_y_cutout = g_fit.y_mean.value
            fit_x_orig, fit_y_orig = cutout.to_original_position((fit_x_cutout, fit_y_cutout))
            
            fits_x = fit_x_orig + 1.0
            fits_y = fit_y_orig + 1.0
            # v5.23: a fit pulled away by a brighter neighbour in the box would move the aperture off
            # the star - shifts larger than max(1.5 px, 0.5 FWHM) keep the detection position
            if np.hypot(fits_x - rs['x'], fits_y - rs['y']) > max(1.5, 0.5 * avg_fwhm):
                fits_x, fits_y = rs['x'], rs['y']
                rs['psf_shift_rejected'] = True

            rs['refined_x'] = fits_x
            rs['refined_y'] = fits_y

            if print_psf_fitting:
                print(f"[{star_id}] Peak: {peak_adu:,.0f} ({sat_status}) | FWHM: {avg_fwhm:.2f}px | Integral Diff: {diff_percent:+.1f}%")
            
            if plots_shown < max_plots_to_show:
                model_image = g_fit(xx, yy)
                residual_image = data_to_fit - model_image
                
                fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(18, 4))
                
                im1 = ax1.imshow(data_to_fit, origin='lower', cmap='viridis')
                ax1.set_title('Raw Data (bg sub)')
                plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
                circ = patches.Circle((fit_x_cutout, fit_y_cutout), radius=aperture_radius, edgecolor='red', facecolor='none', linewidth=2)
                ax1.add_patch(circ)
                
                im2 = ax2.imshow(model_image, origin='lower', cmap='viridis')
                ax2.set_title('Gaussian Model')
                plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
                
                im3 = ax3.imshow(residual_image, origin='lower', cmap='seismic') 
                ax3.set_title('Residuals')
                plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
                
                distances = np.sqrt((xx - fit_x_cutout)**2 + (yy - fit_y_cutout)**2)
                rad_limit = aperture_radius + 2.0
                rad_mask = distances <= rad_limit
                
                ax4.scatter(distances[rad_mask].flatten(), data_to_fit[rad_mask].flatten(), color='royalblue', alpha=0.7, s=25, label='Physical Pixels')
                curve_dist = np.linspace(0, rad_limit, 100)
                ax4.plot(curve_dist, g_fit(fit_x_cutout + curve_dist, fit_y_cutout), color='darkorange', linewidth=2.5, label='Gaussian Curve')
                ax4.axvline(x=aperture_radius, color='red', linestyle='--', linewidth=2, label='Aperture')
                ax4.set_title(f'Radial Profile (r < {rad_limit})')
                ax4.set_xlim(0, rad_limit)
                ax4.legend(loc='upper right', fontsize=9)
                
                plt.tight_layout()
                if plot_output_dir:
                    plot_path = os.path.join(plot_output_dir, f"{base_filename}_star_{star_id}.png")
                    plt.savefig(plot_path)
                plt.close(fig)
                plots_shown += 1

    median_fwhm = np.median(all_fwhms) if all_fwhms else None
    if print_psf_fitting:
        if median_fwhm:
            print(f"Image PSF Quality -> Median FWHM: {median_fwhm:.2f} px")
        else:
            print("PSF Fitting Failed for all stars in this image.")
    return median_fwhm
