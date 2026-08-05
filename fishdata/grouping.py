import re


def frame_key(stem, pattern=None):
    # splits a frame filename stem into (video id, temporal order). the default
    # split covers "frame000001", "frame_12" and "00:01:49.900000". datasets named
    # some other way pass a regex with "video" and "order" groups instead
    if pattern is not None:
        match = re.match(pattern, stem)
        if match is None:
            raise ValueError(f"frame_pattern did not match {stem!r}")
        video, token = match.group("video"), match.group("order")
    else:
        video, _, token = stem.rpartition("_")
    # every number in the token, as a tuple, so timestamps sort field by field
    return (video or stem), tuple(int(n) for n in re.findall(r"\d+", token))
