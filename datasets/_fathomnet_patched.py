import sys, os

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]

from fathomnet.scripts import fathomnet_generate as fg

_Orig = fg.ObjectDetectionAnnotation

def _Safe(*args, **kwargs):
    bbox = kwargs.get("bbox")
    if bbox is not None and len(bbox) == 4:
        x, y, w, h = bbox
        if w < 0: x, w = x + w, -w
        if h < 0: y, h = y + h, -h
        kwargs["bbox"] = [x, y, w, h]
        if "area" in kwargs:
            kwargs["area"] = w * h
    elif kwargs.get("area") is not None:
        kwargs["area"] = abs(kwargs["area"])
    return _Orig(*args, **kwargs)

fg.ObjectDetectionAnnotation = _Safe

if __name__ == "__main__":
    sys.exit(fg.main())