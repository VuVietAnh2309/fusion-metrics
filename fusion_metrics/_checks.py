# fusion-metrics — Copyright (c) 2026 Vu Viet Anh (Vũ Việt Anh) <vietanhresearcher@gmail.com>
# MIT License (third-party-derived metrics: see NOTICE). https://github.com/VuVietAnh2309/fusion-metrics
"""Input checks for the public metric functions.

They look only at shapes and pass the arrays on untouched, so valid inputs give exactly the
same numbers as without them. Without the checks, a colour image or images of different shapes
end deep inside NumPy / SciPy with an unrelated message, or (histogram metrics) return a
number that is not the grayscale metric.
"""
import functools

import numpy as np


def check_images(where, **images):
    """Raise ValueError if an image is colour (H, W, 3 or 4) or the images differ in shape.

    where: the name put in front of the message (the metric, or "evaluate").
    images: label -> array, in the order the labels should be listed (e.g. A=..., B=..., F=...).
    """
    shapes = {k: tuple(np.shape(v)) for k, v in images.items()}
    for k, s in shapes.items():
        if len(s) == 3 and s[-1] in (3, 4):
            raise ValueError(
                f"{where}: {k} has shape {s}, which looks like a colour (RGB/RGBA) image; the metrics expect a 2-D "
                "grayscale image. Read images with fm.read_gray(path) (MATLAB imread + rgb2gray) or convert an RGB "
                "array with fm.rgb2gray(x).")
    if len(set(shapes.values())) > 1:
        labels = list(shapes)
        names = " and ".join([", ".join(labels[:-1]), labels[-1]])
        got = ", ".join(f"{k} {s}" for k, s in shapes.items())
        raise ValueError(f"{where}: {names} must have the same shape, got {got}")


def full_reference(fn):
    """Decorator for a metric fn(A, B, F, ...): check A, B and F, then call fn unchanged."""
    @functools.wraps(fn)
    def checked(A, B, F, *args, **kwargs):
        check_images(fn.__name__, A=A, B=B, F=F)
        return fn(A, B, F, *args, **kwargs)
    return checked


def no_reference(fn):
    """Decorator for a no-reference metric fn(F, ...): check F only, then call fn unchanged."""
    @functools.wraps(fn)
    def checked(F, *args, **kwargs):
        check_images(fn.__name__, F=F)
        return fn(F, *args, **kwargs)
    return checked
