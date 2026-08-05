# tests for the clip augs in fishdata/transforms.py, run as `python tests/test_transforms.py` or under pytest

import random
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fishdata.transforms import AUGMENTATIONS, RandomResizedCrop, Rotate90, build_augmentations

REPO = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- helpers


def painted_clip(rects, frames=4, height=480, width=640):
    # clip with each rect painted solid white, plus the matching xyxy boxes
    clip = torch.zeros((frames, 3, height, width))
    for x1, y1, x2, y2 in rects:
        clip[..., y1:y2, x1:x2] = 1.0
    boxes = [torch.tensor(rects, dtype=torch.float32) for _ in range(frames)]
    return clip, boxes


def painted_masks(rects, frames=4, height=480, width=640):
    masks = []
    for _ in range(frames):
        m = torch.zeros((len(rects), height, width))
        for i, (x1, y1, x2, y2) in enumerate(rects):
            m[i, y1:y2, x1:x2] = 1.0
        masks.append(m)
    return masks


def recover_extent(plane, threshold=0.5):
    # xyxy extent of the lit pixels of an [H, W] plane, in box coords
    on = plane > threshold
    if not on.any():
        return None
    ys, xs = torch.nonzero(on, as_tuple=True)
    return torch.tensor(
        [xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1],
        dtype=torch.float32,
    )


def assert_close(actual, expected, tol, what):
    diff = (torch.as_tensor(actual) - torch.as_tensor(expected)).abs().max().item()
    assert diff <= tol, f"{what}: max |diff| = {diff:.3f} > {tol} ({actual} vs {expected})"


# ------------------------------------------------- 1. box math vs pixels
# checked against the pixels: paint a solid rect into the clip, augment, recover the rect's
# extent from the output pixels, compare to the transformed box


def test_rotate90_box_matches_pixels():
    # rotation is exact (no interpolation) so tol can be 0
    rect = (100, 60, 260, 400)  # deliberately non-square and off-center
    for k in (1, 2, 3):
        clip, boxes = painted_clip([rect], height=480, width=640)
        aug = Rotate90(p=1.0, choices=[k])
        out, out_boxes, _ = aug(clip, boxes, None)

        expect_h, expect_w = (640, 480) if k % 2 else (480, 640)
        assert out.shape == (4, 3, expect_h, expect_w), f"k={k} shape {out.shape}"

        recovered = recover_extent(out[0, 0])
        assert_close(out_boxes[0][0], recovered, 0.0, f"Rotate90 k={k} box vs pixels")

        # and stay inside the (possibly swapped) frame
        b = out_boxes[0][0]
        assert 0 <= b[0] <= b[2] <= expect_w and 0 <= b[1] <= b[3] <= expect_h, f"k={k} oob {b}"


def test_rotate90_directions_are_ccw():
    # a top-left blob has to land bottom-left after one ccw turn
    clip, boxes = painted_clip([(0, 0, 100, 100)], height=200, width=400)
    _, out_boxes, _ = Rotate90(p=1.0, choices=[1])(clip, boxes, None)
    # (x, y) -> (y, W - x): [0,0,100,100] -> x in [0,100], y in [400-100, 400]
    assert_close(out_boxes[0][0], torch.tensor([0.0, 300.0, 100.0, 400.0]), 0.0, "ccw k=1")


def test_random_resized_crop_box_matches_pixels():
    rects = [(50, 40, 200, 180), (300, 250, 500, 430), (600, 20, 639, 100)]
    failures = 0
    for seed in range(40):
        random.seed(seed)
        # one rect per channel, so they can be recovered separately
        clip = torch.zeros((3, 3, 480, 640))
        for i, (x1, y1, x2, y2) in enumerate(rects):
            clip[:, i, y1:y2, x1:x2] = 1.0
        boxes = [torch.tensor(rects, dtype=torch.float32) for _ in range(3)]

        aug = RandomResizedCrop(scale=(0.4, 1.0), ratio=(3 / 4, 4 / 3), p=1.0, min_visibility=0.25)
        out, out_boxes, _ = aug(clip, boxes, None)
        assert out.shape == clip.shape, f"seed {seed}: shape changed {out.shape}"

        # match survivors back to source rects by channel: a kept box must line up
        # with the visible part of the rect painted in that channel
        kept = out_boxes[0]
        assert len(kept) <= len(rects)
        matched = []
        for i in range(len(rects)):
            extent = recover_extent(out[0, i])
            if extent is not None:
                matched.append((i, extent))
        # tol covers the bilinear ramp at the rect edge, magnified by the upscale
        for box in kept:
            best = min((float((box - e).abs().max()), i) for i, e in matched)
            assert best[0] <= 4.0, f"seed {seed}: box {box.tolist()} has no pixel match ({best})"
        if len(kept) != len(matched):
            failures += 1  # visible in pixels but dropped for low visibility
    print(f"    (crop kept fewer than visible on {failures}/40 seeds, from min_visibility)")


def test_random_resized_crop_single_box_vs_pixels():
    # one rect, so keep/drop and the box<->pixel match are unambiguous. also checks the
    # drop rule against the pixels: a dropped box has less than min_visibility of its
    # area still lit, a kept box at least that much
    class RecordingCrop(RandomResizedCrop):
        def _window(self, height, width):
            self.last = super()._window(height, width)
            return self.last

    rect = (0, 0, 200, 180)  # cornered, so crops cut it in half often
    area = (rect[2] - rect[0]) * (rect[3] - rect[1])
    min_visibility = 0.25
    kept_count = 0
    for seed in range(120):
        random.seed(seed)
        clip, boxes = painted_clip([rect], frames=2, height=480, width=640)
        aug = RecordingCrop(scale=(0.2, 0.8), p=1.0, min_visibility=min_visibility)
        out, out_boxes, _ = aug(clip, boxes, None)

        # lit output pixels, scaled back down through the crop magnification
        _, _, crop_width, crop_height = aug.last
        lit = (out[0, 0] > 0.5).sum().item()
        visible = lit * crop_width * crop_height / (640 * 480 * area)

        if len(out_boxes[0]):
            kept_count += 1
            assert visible >= min_visibility - 0.05, f"seed {seed}: kept at visible={visible:.3f}"
            assert_close(out_boxes[0][0], recover_extent(out[0, 0]), 4.0, f"seed {seed}: box")
            assert torch.equal(out_boxes[0], out_boxes[1]), f"seed {seed}: frames disagree"
        else:
            assert visible <= min_visibility + 0.05, f"seed {seed}: dropped at visible={visible:.3f}"
    assert 5 < kept_count < 115, f"degenerate test: kept {kept_count}/120"
    print(f"    (single box kept on {kept_count}/120 crops)")


def test_random_resized_crop_full_window_is_identity_like():
    # NOTE: needs a square frame, scale=(1,1) ratio=(1,1) only takes the whole frame there
    rects = [(50, 40, 200, 180)]
    clip, boxes = painted_clip(rects, height=320, width=320)
    random.seed(0)
    out, out_boxes, _ = RandomResizedCrop(scale=(1.0, 1.0), ratio=(1.0, 1.0), p=1.0)(
        clip, boxes, None
    )
    assert_close(out_boxes[0], boxes[0], 1e-4, "full-window boxes")
    assert torch.allclose(out, clip, atol=1e-5), "full-window frames changed"


# ------------------------------------------------------ 2. clip consistency


def test_clip_consistency():
    # all T frames identical in -> all T frames and box tensors identical out
    rects = [(50, 40, 200, 180), (300, 250, 500, 430)]
    for name, make in (
        ("rotate90", lambda: Rotate90(p=1.0)),
        ("random_resized_crop", lambda: RandomResizedCrop(p=1.0)),
    ):
        for seed in range(150):
            random.seed(seed)
            torch.manual_seed(seed)
            frame = torch.rand(3, 480, 640)
            clip = frame[None].repeat(7, 1, 1, 1)
            boxes = [torch.tensor(rects, dtype=torch.float32) for _ in range(7)]
            masks = painted_masks(rects, frames=7)

            out, out_boxes, out_masks = make()(clip, boxes, masks)
            for t in range(1, out.shape[0]):
                assert torch.equal(out[t], out[0]), f"{name} seed {seed}: frame {t} differs"
                assert torch.equal(out_boxes[t], out_boxes[0]), f"{name} seed {seed}: boxes {t}"
                assert torch.equal(out_masks[t], out_masks[0]), f"{name} seed {seed}: masks {t}"
            assert len(out_boxes) == 7 and len(out_masks) == 7, f"{name}: clip length changed"
            for t in range(7):
                assert len(out_boxes[t]) == len(out_masks[t]), f"{name}: boxes/masks misaligned"


def test_clip_consistency_with_distinct_frames():
    for seed in range(60):
        random.seed(seed)
        torch.manual_seed(seed)
        clip = torch.rand(5, 3, 480, 640)
        boxes = [torch.zeros((0, 4)) for _ in range(5)]

        # a one-frame clip re-run from the same seed samples the same params, so
        # stacking those must reproduce the multi-frame result exactly
        def per_frame(aug):
            out = []
            for t in range(5):
                random.seed(seed)
                out.append(aug(clip[t : t + 1], [torch.zeros((0, 4))], None)[0][0])
            return torch.stack(out)

        aug = Rotate90(p=1.0)
        random.seed(seed)
        out, _, _ = aug(clip, boxes, None)
        assert torch.equal(out, per_frame(aug)), f"rotate90 seed {seed}: frames desynced"

        aug = RandomResizedCrop(p=1.0)
        random.seed(seed)
        out, _, _ = aug(clip, boxes, None)
        assert torch.allclose(out, per_frame(aug), atol=1e-6), f"crop seed {seed}: desynced"


# ------------------------------------------------------------ 3. edge cases


def test_empty_boxes():
    for aug in (Rotate90(p=1.0, choices=[1]), RandomResizedCrop(p=1.0)):
        clip = torch.rand(3, 3, 240, 320)
        boxes = [torch.zeros((0, 4)) for _ in range(3)]
        masks = [torch.zeros((0, 240, 320)) for _ in range(3)]
        for m in (None, masks):
            random.seed(1)
            out, out_boxes, out_masks = aug(clip, boxes, m)
            assert len(out_boxes) == 3
            for b in out_boxes:
                assert b.shape == (0, 4), f"{type(aug).__name__}: empty boxes became {b.shape}"
            if m is None:
                assert out_masks is None
            else:
                for mm in out_masks:
                    assert mm.shape[0] == 0, f"{type(aug).__name__}: empty masks became {mm.shape}"
                assert mm.shape[-2:] == out.shape[-2:], "empty masks kept stale size"


def test_border_box():
    # a box flush against every border has to survive an identity-ish crop
    clip, boxes = painted_clip([(0, 0, 320, 240)], height=240, width=320)
    random.seed(0)
    _, out_boxes, _ = RandomResizedCrop(scale=(1.0, 1.0), ratio=(1.0, 1.0), p=1.0)(
        clip, boxes, None
    )
    # no 1:1 window fits a 320x240 frame, so the fallback centre square (240x240
    # at x=40) is used: box gets clipped to it and rescaled
    assert len(out_boxes[0]) == 1, "full-border box dropped"
    b = out_boxes[0][0]
    assert 0 <= b[0] < b[2] <= 320 and 0 <= b[1] < b[3] <= 240, f"border box out of range {b}"

    _, rot_boxes, _ = Rotate90(p=1.0, choices=[1])(clip, boxes, None)
    assert_close(rot_boxes[0][0], torch.tensor([0.0, 0.0, 240.0, 320.0]), 0.0, "border rot")


def test_box_outside_crop_is_dropped():
    clip = torch.zeros((2, 3, 400, 400))
    inside = [10.0, 10.0, 90.0, 90.0]
    outside = [300.0, 300.0, 380.0, 380.0]
    boxes = [torch.tensor([inside, outside]) for _ in range(2)]
    masks = painted_masks(
        [(10, 10, 90, 90), (300, 300, 380, 380)], frames=2, height=400, width=400
    )

    class FixedCrop(RandomResizedCrop):
        def _window(self, height, width):
            return 0, 0, 200, 200  # top-left quadrant only

    out, out_boxes, out_masks = FixedCrop(p=1.0, min_visibility=0.25)(clip, boxes, masks)
    for t in range(2):
        assert len(out_boxes[t]) == 1, f"expected the outside box dropped, got {out_boxes[t]}"
        assert len(out_masks[t]) == 1, "mask not dropped alongside its box"
        assert_close(out_boxes[t][0], torch.tensor([20.0, 20.0, 180.0, 180.0]), 1e-4, "kept box")


def test_min_visibility_threshold():
    # a box half inside the window survives at 0.25, gets dropped at 0.75
    clip = torch.zeros((1, 3, 400, 400))
    boxes = [torch.tensor([[100.0, 100.0, 300.0, 200.0]])]  # 50% inside x<200

    class FixedCrop(RandomResizedCrop):
        def _window(self, height, width):
            return 0, 0, 200, 200

    _, kept, _ = FixedCrop(p=1.0, min_visibility=0.25)(clip, boxes, None)
    assert len(kept[0]) == 1, "50% visible box dropped at min_visibility=0.25"
    _, dropped, _ = FixedCrop(p=1.0, min_visibility=0.75)(clip, boxes, None)
    assert len(dropped[0]) == 0, "50% visible box kept at min_visibility=0.75"


def test_non_square_input():
    for height, width in ((480, 640), (640, 480), (301, 199)):
        clip = torch.rand(3, 3, height, width)
        boxes = [torch.tensor([[5.0, 5.0, width - 5.0, height - 5.0]]) for _ in range(3)]
        masks = [torch.zeros((1, height, width)) for _ in range(3)]

        for k in (1, 2, 3):
            out, out_boxes, out_masks = Rotate90(p=1.0, choices=[k])(clip, boxes, masks)
            exp = (width, height) if k % 2 else (height, width)
            assert out.shape[-2:] == exp, f"rot k={k} {height}x{width} -> {out.shape[-2:]}"
            assert out_masks[0].shape[-2:] == exp, "mask size disagrees with frames"
            b = out_boxes[0][0]
            assert 0 <= b[0] <= b[2] <= exp[1] and 0 <= b[1] <= b[3] <= exp[0], f"oob {b}"

        for seed in range(20):
            random.seed(seed)
            out, out_boxes, out_masks = RandomResizedCrop(p=1.0)(clip, boxes, masks)
            assert out.shape == clip.shape, f"crop changed shape at {height}x{width}"
            assert out_masks[0].shape[-2:] == (height, width)
            for b in out_boxes[0]:
                assert 0 <= b[0] <= b[2] <= width and 0 <= b[1] <= b[3] <= height, f"oob {b}"


def test_p_zero_is_noop():
    clip = torch.rand(4, 3, 240, 320)
    boxes = [torch.rand(2, 4) for _ in range(4)]
    masks = [torch.rand(2, 240, 320) for _ in range(4)]
    for aug in (Rotate90(p=0.0), RandomResizedCrop(p=0.0)):
        for _ in range(50):
            out, out_boxes, out_masks = aug(clip, boxes, masks)
            assert out is clip, f"{type(aug).__name__} with p=0 touched the frames"
            assert out_boxes is boxes and out_masks is masks, "p=0 replaced boxes/masks"


def test_rotate90_choices_are_respected():
    clip = torch.rand(2, 3, 64, 64)
    boxes = [torch.zeros((0, 4)) for _ in range(2)]
    seen = set()
    aug = Rotate90(p=1.0, choices=[0, 2])
    for seed in range(200):
        random.seed(seed)
        out, _, _ = aug(clip, boxes, None)
        seen.add(0 if torch.equal(out, clip) else 2 if torch.equal(out, clip.flip(-1, -2)) else -1)
    assert seen == {0, 2}, f"choices=[0,2] produced {seen}"


def test_crop_window_always_valid():
    # window has to stay in range even for impossible aspect ratios
    for height, width in ((640, 640), (100, 900), (900, 100), (17, 23)):
        for ratio in ((3 / 4, 4 / 3), (10.0, 20.0), (0.01, 0.02)):
            for seed in range(50):
                random.seed(seed)
                x, y, cw, ch = RandomResizedCrop(ratio=ratio)._window(height, width)
                assert 0 <= x and x + cw <= width, f"{height}x{width} {ratio}: x window {x},{cw}"
                assert 0 <= y and y + ch <= height, f"{height}x{width} {ratio}: y window {y},{ch}"
                assert cw > 0 and ch > 0, "degenerate window"


# ------------------------------------------------------------ 4. round trip


def test_rotate90_round_trip():
    rects = [(100, 60, 260, 400), (10, 10, 40, 40)]
    clip, boxes = painted_clip(rects, height=480, width=640)
    masks = painted_masks(rects)
    aug = Rotate90(p=1.0, choices=[1])
    out, out_boxes, out_masks = clip, boxes, masks
    for _ in range(4):
        out, out_boxes, out_masks = aug(out, out_boxes, out_masks)
    assert torch.equal(out, clip), "4x rot90 changed the frames"
    for t in range(len(boxes)):
        assert_close(out_boxes[t], boxes[t], 1e-4, "4x rot90 boxes")
        assert torch.equal(out_masks[t], masks[t]), "4x rot90 masks"


def test_rotate90_mask_follows_box():
    rects = [(100, 60, 260, 400)]
    clip, boxes = painted_clip(rects, height=480, width=640)
    masks = painted_masks(rects)
    for k in (1, 2, 3):
        _, out_boxes, out_masks = Rotate90(p=1.0, choices=[k])(clip, boxes, masks)
        assert_close(out_boxes[0][0], recover_extent(out_masks[0][0]), 0.0, f"mask/box k={k}")


def test_crop_mask_follows_box():
    rects = [(50, 40, 200, 180), (300, 250, 500, 430)]
    clip, boxes = painted_clip(rects)
    masks = painted_masks(rects)
    for seed in range(30):
        random.seed(seed)
        _, out_boxes, out_masks = RandomResizedCrop(p=1.0)(clip, boxes, masks)
        for box, mask in zip(out_boxes[0], out_masks[0]):
            extent = recover_extent(mask)
            assert extent is not None, f"seed {seed}: kept box has an empty mask"
            assert_close(box, extent, 4.0, f"seed {seed}: crop mask/box")


# ----------------------------------------------------------- registration


def test_registration_and_build():
    assert AUGMENTATIONS["random_resized_crop"] is RandomResizedCrop
    assert AUGMENTATIONS["rotate90"] is Rotate90
    built = build_augmentations(
        [
            {"name": "rotate90", "p": 0.5, "choices": [0, 1, 2, 3]},
            {"name": "random_resized_crop", "p": 0.5, "scale": [0.6, 1.0], "min_visibility": 0.3},
        ]
    )
    assert isinstance(built[0], Rotate90) and built[0].choices == [0, 1, 2, 3]
    assert isinstance(built[1], RandomResizedCrop) and built[1].scale == (0.6, 1.0)


def test_yaml_config_builds():
    from fishdata.config import load_config

    config = load_config(REPO / "configs" / "data_config.yaml")
    names = {type(a).__name__ for a in build_augmentations(config.datasets[0].augmentations)}
    assert {"Rotate90", "RandomResizedCrop"} <= names, f"config wired {names}"


# ------------------------------------------------------------ 5. integration


AUG_SPEC = [
    {"name": "hflip", "p": 1.0},
    {"name": "rotate90", "p": 1.0, "choices": [1, 2, 3]},
    {"name": "random_resized_crop", "p": 1.0, "scale": [0.5, 1.0], "min_visibility": 0.3},
    {"name": "color_jitter", "brightness": 0.2, "contrast": 0.2},
]


def _integration_datasets(augmentations=AUG_SPEC):
    from fishdata.config import load_config
    from fishdata.dataset import ClipDataset

    config = load_config(REPO / "configs" / "data_config.yaml")
    root = REPO / config.root
    out = []
    for name in ("zebrafish", "deepfish"):
        spec = next(s for s in config.datasets if s.name == name)
        data_dir = root / f"{name}_train"
        if not data_dir.exists():
            continue
        out.append(
            (
                name,
                ClipDataset(
                    spec=replace(spec, augmentations=augmentations, num_samples={"train": 40}),
                    data_dir=data_dir,
                    clip=config.clip,
                    image_size=config.image_size,
                    loss_frames=config.loss_frames,
                    split="train",
                    seed=config.seed,
                ),
            )
        )
    return out


def test_integration_clipdataset():
    datasets = _integration_datasets()
    assert datasets, "no integration datasets found under data/final"
    for name, ds in datasets:
        for i in range(min(8, len(ds))):
            sample = ds[i]
            frames = sample["frames"]
            height, width = frames.shape[-2:]
            assert frames.shape[1:] == (3, 640, 640), f"{name}: frames {frames.shape}"
            assert frames.min() >= 0 and frames.max() <= 1, f"{name}: frames out of [0,1]"
            assert len(sample["boxes"]) == frames.shape[0], f"{name}: clip length mismatch"
            assert len(sample["labels"]) == frames.shape[0]
            for t, b in enumerate(sample["boxes"]):
                assert b.shape[-1] == 4 and b.ndim == 2, f"{name}: boxes {b.shape}"
                assert len(sample["labels"][t]) == len(b), f"{name}: labels/boxes misaligned"
                if len(b):
                    assert b[:, 0].min() >= 0 and b[:, 1].min() >= 0, f"{name}: negative box {b}"
                    assert b[:, 2].max() <= width and b[:, 3].max() <= height, f"{name}: oob {b}"
                    assert (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all(), "degenerate"
        print(f"    ({name}: {min(8, len(ds))} samples of {len(ds)} checked)")


def render_samples(out_dir, per_dataset=3):
    # eyeball check: raw clip on the top row, augmented on the bottom, boxes drawn on
    # both, so it's obvious whether they still land on the same fish
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def draw(ax, frame, frame_boxes, title):
        ax.imshow(frame.permute(1, 2, 0).numpy())
        ax.set_title(title, fontsize=8)
        ax.axis("off")
        for x1, y1, x2, y2 in frame_boxes.tolist():
            ax.add_patch(
                plt.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1, lw=1.5, edgecolor="lime", facecolor="none"
                )
            )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    plain = dict(_integration_datasets(augmentations=[]))
    for name, ds in _integration_datasets():
        rendered = 0
        for i in range(len(ds)):
            if rendered >= per_dataset:
                break
            random.seed(700 + i)
            sample = ds[i]
            frames, boxes = sample["frames"], sample["boxes"]
            if not sum(len(b) for b in boxes):
                continue  # crop dropped every box, nothing to look at
            raw = plain[name][i]
            t_count = frames.shape[0]
            fig, axes = plt.subplots(2, t_count, figsize=(t_count * 2.6, 5.6))
            for t in range(t_count):
                n_raw = len(raw["boxes"][t])
                draw(axes[0][t], raw["frames"][t], raw["boxes"][t], f"raw t={t} n={n_raw}")
                draw(axes[1][t], frames[t], boxes[t], f"aug t={t} n={len(boxes[t])}")
            fig.suptitle(f"{name} sample {i}: raw (top) vs augmented (bottom)", fontsize=11)
            fig.tight_layout()
            path = out_dir / f"aug_{name}_{rendered}.png"
            fig.savefig(path, dpi=110)
            plt.close(fig)
            written.append(path)
            rendered += 1
    return written


# ---------------------------------------------------------------- runner


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = []
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:  # noqa: BLE001 - report and keep going
            failed.append(test.__name__)
            print(f"FAIL  {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    if failed:
        print("failed: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    if "--render" in sys.argv:
        target = sys.argv[sys.argv.index("--render") + 1]
        for path in render_samples(target):
            print(f"wrote {path}")
        sys.exit(0)
    sys.exit(main())
