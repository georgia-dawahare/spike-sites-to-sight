"""Simple properties of the natural images, one number per image (or per pair of images). Notebook 15 explains each."""
import numpy as np
from scipy import fft, ndimage

# Each image pixel is one screen pixel, centred on the screen (AllenSDK stimulus_info). The screen is 1920 x 1200 pixels on a
# 61.2 cm diagonal, 15 cm from the eye, so one pixel covers about 0.103 degrees of visual angle at the centre of the screen
# (BrainObservatoryMonitor().pixels_to_visual_degrees(1)). Allen warps the images so a degree stays about that size
# across the screen; 0.103 is used everywhere, which is an approximation.
DEG_PER_PIXEL = 0.1033

# Mice see much coarser detail than we do: behaviour and V1 responses fade out by about 0.5 cycles per degree (detail
# about 2 degrees across). mouse_view blurs an image so that a pattern at that frequency keeps half its contrast.
MOUSE_CUTOFF_CPD = 0.5
_SIGMA_DEG = np.sqrt(np.log(2) / 2) / (np.pi * MOUSE_CUTOFF_CPD)  # a Gaussian blur keeps exp(-2 pi^2 sigma^2 f^2) of a pattern at f
MOUSE_BLUR_PIXELS = _SIGMA_DEG / DEG_PER_PIXEL                     # about 3.6 pixels
SMALL_STEP = 4  # mouse views are blurred enough that every 4th pixel (0.4 degrees) keeps their detail, for the pairwise measures


def mouse_view(image):
    """The image blurred to about the detail a mouse can see, with brightness from 0 to 1."""
    return ndimage.gaussian_filter(np.asarray(image, dtype=float) / 255, MOUSE_BLUR_PIXELS)


def mean_luminance(image):
    """Average pixel value, from 0 (black) to 1 (white)."""
    return float(np.asarray(image, dtype=float).mean() / 255)


def rms_contrast(image):
    """Spread of the pixel values divided by their mean: how far pixels typically sit from the image's average brightness."""
    pixels = np.asarray(image, dtype=float)
    return float(pixels.std() / pixels.mean())


def _gradients(pixels):
    """Brightness change per pixel, left to right and top to bottom, from Sobel filters (which weight the change by 8 in total)."""
    return ndimage.sobel(pixels, axis=1) / 8, ndimage.sobel(pixels, axis=0) / 8


def edge_strength(image):
    """Average size of the brightness change from one pixel to the next, divided by the mean brightness.

    The change at each pixel combines the left-right and top-bottom changes: sqrt(dx^2 + dy^2). Dividing by the mean
    brightness makes it a contrast, like rms_contrast, so a uniformly brighter copy of the same image has the same edge strength.
    """
    pixels = np.asarray(image, dtype=float)
    dx, dy = _gradients(pixels)
    return float(np.hypot(dx, dy).mean() / pixels.mean())


def mouse_edge_strength(image):
    """edge_strength of the mouse view, per degree of visual angle instead of per pixel: edges a mouse can resolve."""
    view = mouse_view(image)
    dx, dy = _gradients(view)
    return float(np.hypot(dx, dy).mean() / DEG_PER_PIXEL / view.mean())


def detail_beyond_mouse(image):
    """Share of the image's contrast (pixel variance) that the mouse-view blur removes: detail finer than a mouse can see."""
    pixels = np.asarray(image, dtype=float) / 255
    return float(1 - mouse_view(image).var() / pixels.var())


def dark_share(image):
    """Share of the mouse view's contrast that comes from pixels darker than the mean.

    Contrast here is the summed squared difference from the mean. 0.5 means dark and light parts contribute equally; above
    0.5, the image's contrast is mostly dark things on a lighter background; below 0.5, light things on a darker one.
    """
    view = mouse_view(image)
    deviation = (view - view.mean()) ** 2
    return float(deviation[view < view.mean()].sum() / deviation.sum())


def orientation_bias(image):
    """How much the mouse view's edges favour one orientation: 0 when every orientation is equally present, 1 when all
    edges run the same way. Also returns the favoured edge orientation in degrees (0 = horizontal edges, 90 = vertical).

    Uses the averaged *structure tensor*: the mean of dx^2, dy^2 and dx*dy over the image. Its two eigenvalues measure the
    gradient energy along the most and least common gradient directions; the bias is their difference over their sum.
    """
    dx, dy = _gradients(mouse_view(image))
    xx, yy, xy = (dx * dx).mean(), (dy * dy).mean(), (dx * dy).mean()
    bias = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy)
    gradient_angle = 0.5 * np.degrees(np.arctan2(2 * xy, xx - yy))  # direction brightness changes most: across the edges
    return float(bias), float((gradient_angle + 90) % 180)          # an edge runs at right angles to its gradient


def small_mouse_views(images):
    """Mouse views of all images, keeping every SMALL_STEP-th pixel: images x rows x columns."""
    return np.stack([mouse_view(im)[::SMALL_STEP, ::SMALL_STEP] for im in images])


def pattern_similarity(views):
    """Correlation of every pair of mouse views, pixel by pixel: images x images. 1 means the same pattern of light and dark
    (whatever the overall brightness and contrast), 0 unrelated."""
    flat = views.reshape(len(views), -1)
    return np.corrcoef(flat)


def screen_change(views):
    """How much the screen changes when one image replaces another: the root mean square difference of the two mouse
    views, pixel by pixel, in brightness units (0 to 1). images (previous) x images (next)."""
    flat = views.reshape(len(views), -1)
    squares = (flat ** 2).sum(axis=1)
    distance = squares[:, None] + squares[None, :] - 2 * flat @ flat.T
    return np.sqrt(np.maximum(distance, 0) / flat.shape[1])


# Spatial-frequency bands for the coarse-to-fine test, in cycles per degree: two octaves each, up to the mouse's limit.
# Detail at 0.04 cycles per degree repeats every 25 degrees (about the size of a mouse V1 receptive field), at 0.16 every
# 6 degrees, at 0.5 every 2 degrees. Mouse V1 responds best around 0.04; LGN and areas AL and RL prefer lower, PM higher.
BANDS_CPD = {"coarse": (0, 0.04), "medium": (0.04, 0.16), "fine": (0.16, MOUSE_CUTOFF_CPD)}


def frequencies_cpd(shape):
    """Spatial frequency in cycles per degree of each coefficient of a 2-D discrete cosine transform of an image this shape."""
    rows, columns = shape
    fy = np.arange(rows) / (2 * rows) / DEG_PER_PIXEL       # coefficient k of an n-point DCT is a cosine of k / 2n cycles per pixel
    fx = np.arange(columns) / (2 * columns) / DEG_PER_PIXEL
    return np.hypot(fy[:, None], fx[None, :])


def band_contrasts(image, bands=BANDS_CPD):
    """RMS contrast carried by each spatial-frequency band: the spread of the image's brightness made of detail in that band,
    divided by the mean brightness. Squared, the bands add up: over bands covering every frequency, the squares sum to
    rms_contrast squared.

    Uses the discrete cosine transform, which treats the image as mirrored at its borders, so the jump in brightness
    between opposite edges doesn't add spurious detail the way a Fourier transform's wrap-around would.
    """
    pixels = np.asarray(image, dtype=float)
    power = fft.dctn(pixels - pixels.mean(), norm="ortho") ** 2 / pixels.size  # sums to the pixel variance (Parseval)
    f = frequencies_cpd(pixels.shape)
    return {name: float(np.sqrt(power[(f >= low) & (f < high)].sum()) / pixels.mean()) for name, (low, high) in bands.items()}


FEATURES = {"mean luminance": mean_luminance, "RMS contrast": rms_contrast, "edge strength (pixel scale)": edge_strength,
            "edge strength (mouse scale)": mouse_edge_strength, "dark share": dark_share,
            "orientation bias": lambda image: orientation_bias(image)[0]}
