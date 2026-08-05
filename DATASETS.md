# Dataset Processing Details

Each dataset script in `datasets/` follows a 4-step pattern: Download -> Process -> Preview -> Split.

## Complete Datasets

### brackish
- **Source**: [Roboflow](https://public.roboflow.com/ds/vGBLxigwno?key=bhFPGoB3VB)
- **Download**: Automatic
- **Annotations**: COCO format (from Roboflow train/val/test splits merged into one)
- **Category filter**: `small_fish`, `fish`
- **Split**: By deployment site (extracted from image filename prefix before `_jpg`)
- **Size**: 11,780 train / 2,894 val images; 10,870 / 3,250 annotations

### deep_vision
- **Source**: [NMDC FTP](https://ftp.nmdc.no/nmdc/IMR/MachineLearning/fishDatasetSimulationAlgorithm.zip)
- **Download**: Automatic
- **Annotations**: CSV -> COCO conversion
- **Category filter**: None (all are fish)
- **Split**: By deployment (first token of filename before `_`)
- **Size**: 1,493 train / 374 val images; 3,995 / 828 annotations

### deepfish
- **Source**: [QLD Data](http://data.qld.edu.au/public/Q5842/2020-AlzayatSaleh-00e364223a600e83bd9c3f5bcd91045-DeepFish/DeepFish.tar)
- **Download**: Automatic
- **Annotations**: Segmentation masks -> bounding boxes (connected component analysis). Each annotation also keeps a COCO polygon `segmentation` traced from its instance's mask, so real per-instance masks are available (see `use_masks` in `configs/data_config.yaml`), not just boxes.
- **Category filter**: None (only fish)
- **Split**: By deployment (first token of filename before `_`)
- **Size**: 264 train / 46 val images; 342 / 46 annotations
- **Note**: `create_coco_dataset` derives each image's COCO id from the image filename on disk, which `add_dataset_shortname_prefix_to_image_names` renames in place under `raw/` on first run. Re-running after that (e.g. to force regeneration) re-derives ids from the now-prefixed names, so `create_coco_dataset` strips the shortname prefix back off before using it as the id, to stay matched with the (always-unprefixed) mask-derived annotation `image_id`.

### fathomnet
- **Source**: [FathomNet API](https://fathomnet.org/)
- **Download**: Automatic via `fathomnet-generate` CLI (~12 hours)
- **Annotations**: COCO format from FathomNet API (fish concepts: Actinopterygii, Sarcopterygii, Chondrichthyes, Myxini descendants)
- **Category filter**: None (filtered at download)
- **Split**: Random
- **Size**: 159,768 train / 39,943 val images; 455,719 / 113,626 annotations

### fishclef
- **Source**: [Zenodo](https://zenodo.org/records/15202605/files/fishclef_2015_release.zip?download=1)
- **Download**: Automatic
- **Annotations**: XML -> COCO conversion, frames extracted from .flv videos
- **Category filter**: None (majority "Null" = general fish)
- **Split**: By video ID
- **Size**: 12,050 train / 2,715 val images; 19,148 / 4,211 annotations

### fjordfish
- **Source**: [Zenodo](https://zenodo.org/records/17950781) (FjordFish v1.1, CC BY 4.0)
- **Download**: Automatic (`FjordFish.zip`, ~6.1 GB)
- **Annotations**: YOLO TXT -> COCO, converted directly (`supervision.from_yolo` returned 0 images here). `images/` is walked recursively; rows are read as `class cx cy w h`, polygon rows fall back to their enclosing box.
- **Category filter**: 22 of the 27 classes hardcoded in `CLASS_NAMES` — all wrasse, gadoid, shark and goby classes are kept; the 5 crustacean classes `brown_crab`, `green_crab`, `hermit`, `lobster`, `decapods_unknown` are dropped (249 of 6,350 source boxes)
- **Split**: Random over all images
- **Size**: 2,401 train / 601 val images; 4,876 / 1,225 annotations
- **Note**: the docstring says the zip has no `data.yaml` and a flat `images/`+`labels/`; the release actually ships `data.yaml` plus an official `images/{train,val}` split (2,086 / 916 images). The script uses neither — it flattens both dirs and re-splits randomly. `data.yaml` also lists 28 classes (an extra `unknown`, and `gadines_unknown` where the script says `gadids_unknown`); no annotation in this release uses the 28th id.

### jedi
- **Source**: [JAMSTEC J-EDI Organism Detection Dataset (JODD)](https://www.godac.jamstec.go.jp/jedi/e/dataset/jedi_organism_detection_dataset.html) (CC BY-NC 4.0, © JAMSTEC)
- **Download**: Automatic (`JediOrganismDetectionDataset.zip`)
- **Annotations**: COCO format (already provided), used directly
- **Category filter**: `fish` — the other 19 JODD classes are dropped (`shark`, `ray`, `squid`, `octopus`, `shrimp`, `crab`, `squat-lobster`, `sea-spider`, `jellyfish`, `comb-jelly`, `sea-cucumber`, `urchin`, `starfish`, `crinoid`, `ragworm`, `tunicate`, `sponge`, `coral/sea-anemone`, `machine`); 806 of 4,543 boxes survive
- **Split**: By dive/video id (filename prefix before the last `_`), falling back to random if fewer than 3 groups. On the ingested export this yields ~2,410 groups over 2,440 images.
- **Size**: 1,952 train / 488 val images; 643 / 163 annotations
- **Note**: the release ships three COCO jsons (`coco_train_data` 4,864 images, `coco_valid_data` 847, `coco_test_data` 2,440). `_find_coco_and_images` takes the first json `rglob` returns and stops, so only one is ingested — in the current run that was `coco_test_data/coco.json`, i.e. 2,440 of 8,151 images. Images are also renamed in place under `data/raw/`.

### mft25
- **Source**: Hugging Face [`Vranlee/MFT25`](https://huggingface.co/datasets/Vranlee/MFT25) (~1.82 GB). The shipped README links the paper "When Trackers Date Fish: A Benchmark and Framework for Underwater Multiple Fish Tracking" ([arXiv 2507.06400](https://arxiv.org/abs/2507.06400)).
- **Download**: Automatic via `huggingface_hub.snapshot_download`, then any `.zip` in the snapshot is extracted
- **Annotations**: MOT (`<seq>/gt/gt.txt`) -> COCO; frames copied out of `img1/` as `<seq>_<frame>`, image size read from `seqinfo.ini` when present else from the first frame, rows whose MOT conf flag (column 7) is 0 are dropped
- **Category filter**: None (single `fish` category)
- **Split**: By MOT sequence (seeded shuffle; 6 sequences train, 2 val)
- **Size**: 28,842 train / 3,243 val images; 231,236 / 32,430 annotations
- **Note**: 15 sequences are downloaded but only the 8 that ship a `gt/gt.txt` are ingested (BT-001, BT-003, BT-005, MSK-002, PF-001, SN-001, SN-013, SN-015); the other 7 have frames but no public ground truth.

### mit_river_herring
- **Source**: [LILA](https://storage.googleapis.com/public-datasets-lila/mit-river-herring/mit_river_herring.zip)
- **Download**: Automatic
- **Annotations**: COCO format (multiple sub-datasets joined into one)
- **Category filter**: None (only herring)
- **Split**: By location+video (first two tokens of filename)
- **Size**: 214,055 train / 47,995 val images; 71,007 / 20,475 annotations

### nmarine
- **Source**: [Canada Open Government Portal](https://ouvert.canada.ca/data/dataset/2ae46860-f82a-4127-bb1f-b02e36ef6a70) — DFO N-MARINE, Newfoundland marine refuge
- **Download**: Automatic (16 hardcoded resource URLs: `nmarine_csv.zip`, the data dictionary, and 14 per-deployment frame zips)
- **Annotations**: per-video CSV -> COCO. Boxes come from the `TL_x/TL_y/BR_x/BR_y` corner columns (the `x/y/w/h` variant isn't present in this release); the label comes from the `species` column. Image width/height are hardcoded to 1920x1080 rather than read from the frames.
- **Category filter**: None — all 9 source taxa are kept, including the skates `Amblyraja radiata` / `Bathyraja spinicauda` and the whelk `Buccinum undatum`
- **Split**: By source video (CSV stem, e.g. `097_20210716_133845` = camera + timestamp); 185 videos, seeded shuffle 80/20
- **Size**: 15,205 train / 5,731 val images; 17,685 / 6,205 annotations
- **Note**: the docstring says non-fish marine taxa are filtered out, but `CATEGORIES_FILTER` is `None`, so nothing is dropped.

### noaa_fitw
- **Source**: [NOAA Labeled Fishes in the Wild](https://www.fisheries.noaa.gov/west-coast/science-data/labeled-fishes-wild) (NMFS/SWFSC v1.1, ~423 MB; archive on `storage.googleapis.com/nmfs_odp_swfsc`)
- **Download**: Automatic
- **Annotations**: OpenCV cascade `.dat` positive files -> COCO. Each line is parsed backwards to locate the box count `n` so filenames containing spaces don't break the parser; image tokens are matched by basename, relative path, or a normalized alphanumeric key.
- **Category filter**: None (single `fish` category)
- **Split**: Random
- **Size**: 462 train / 116 val images; 818 / 187 annotations
- **Note**: only images referenced by a `.dat` line with at least one box are ingested; the negative/background imagery in the release is not carried through.

### noaa_puget
- **Source**: [LILA](https://storage.googleapis.com/public-datasets-lila/noaa-psnf/)
- **Download**: Automatic (separate image and annotation downloads)
- **Annotations**: COCO format (annotations cleaned to remove empty bboxes)
- **Category filter**: `fish`
- **Split**: By camera (third token of filename)
- **Size**: 74,233 train / 3,456 val images; 56,032 / 126 annotations

### obsea
- **Source**: [Zenodo](https://zenodo.org/records/14888440) (`obsea_split_YOLO.zip`, CC BY) — OBSEA cabled coastal observatory, NW Mediterranean
- **Download**: Automatic
- **Annotations**: YOLO -> COCO via `supervision` (`DetectionDataset.from_yolo` per split, merged, then `as_coco`). Empty label files are deleted from the raw download first because `from_yolo`/`as_coco` choke on them.
- **Category filter**: None — all 23 source classes are kept, including the two non-fish classes `Diver` and `Octopus vulgaris`
- **Split**: Random (the release's `train`/`valid`/`test` dirs are merged and re-split)
- **Size**: 3,296 train / 824 val images; 27,728 / 7,217 annotations
- **Note**: the docstring says "all fish species", but with `CATEGORIES_FILTER = None` the `Diver` and `Octopus vulgaris` classes are relabelled `fish` as well. `drop_empty_label_files` mutates `data/raw/` in place.

### project_natick
- **Source**: [GitHub](https://github.com/microsoft/Project_Natick_Analysis/releases/download/annotated_data/data_release.zip)
- **Download**: Automatic
- **Annotations**: Pascal VOC -> COCO conversion (via supervision library)
- **Category filter**: `Fish`, `Squid`
- **Split**: Random (all images from same camera/location/datetime)
- **Size**: 857 train / 215 val images; 236 / 57 annotations

### roboflow_fish
- **Source**: [Roboflow](https://public.roboflow.com/ds/KJiCisn7wU?key=9Qk3A2qMF6)
- **Download**: Automatic
- **Annotations**: COCO format (from Roboflow train/val/test splits merged into one)
- **Category filter**: None (all are fish)
- **Split**: Pre-provided (uses Roboflow's original split)
- **Size**: 944 train / 406 val images; 2,077 / 1,065 annotations

### viame_fishtrack
- **Source**: [VIAME](https://viame.kitware.com/)
- **Download**: Automatic (separate train/val URLs)
- **Annotations**: VIAME CSV -> COCO conversion, frames extracted from videos
- **Category filter**: Non-fish excluded at download time
- **Split**: Pre-split by URL (train and val downloaded separately)
- **Size**: 36,747 train / 8,947 val images; 44,426 / 14,866 annotations

### zebrafish
- **Source**: [Kaggle](https://www.kaggle.com/datasets/aalborguniversity/aau-zebrafish-reid)
- **Download**: Automatic via kagglehub
- **Annotations**: CSV -> DataFrame -> COCO conversion
- **Category filter**: None (only Zebrafish)
- **Split**: By video (Vid1 -> train, Vid2 -> val, hardcoded)
- **Size**: 1,086 train / 1,138 val images; 3,258 / 3,414 annotations

### orange_chromide
- **Source**: [Mendeley Data](https://data.mendeley.com/datasets/7w45jx35hd/1)
- **Download**: Automatic
- **Annotations**: YOLO TXT -> COCO conversion (single class, 640x640 images)
- **Category filter**: None (single class — fish)
- **Split**: Random (all images from same pond environment, no location metadata)
- **Size**: 468 train / 118 val images; 8,448 / 2,159 annotations

## Partial Datasets

These datasets require manual download or have special dependencies.

### coralscapes
- **Source**: [Coralscapes](https://josauder.github.io/coralscapes/) / [HuggingFace `EPFL-ECEO/coralscapes`](https://huggingface.co/datasets/EPFL-ECEO/coralscapes)
- **Download**: Automatic via `huggingface_hub.snapshot_download` (Parquet shards + `id2label.json`)
- **Annotations**: Parquet -> segmentation masks -> bounding boxes (connected components)
- **Category filter**: fish only (category ID 9 in source, remapped to 1)
- **Split**: By site (sites 1-24 train, sites 25-35 val)
- **Size**: 1,657 train / 418 val images; 18,752 / 2,097 annotations
- **Special**: Requires `pyarrow` for Parquet reading

### torsi
- **Source**: [CSIRO](https://data.csiro.au/collection/64913)
- **Download**: Manual - download zip and place in `data/raw/torsi/`
- **Annotations**: COCO format (already provided)
- **Category filter**: `orange_roughy`, `eel`, `misc_fish`, `orange_roughy_edge`, `chimera`, `oreo`, `shark`, `whiptail`
- **Split**: By date (2019-07-13/14/15 train, 2019-07-16/17 val, ~19% val ratio)
- **Size**: 849 train / 202 val images; 9,757 / 3,427 annotations

### f4k
- **Source**: [perceivelab/f4k-detection-and-tracking](https://github.com/perceivelab/f4k-detection-and-tracking) (UniCT OneDrive, short link https://bit.ly/f4k-detection-tracking)
- **Download**: Automatic - the anonymous share 403s directly, but the `_layouts/15/download.aspx?share=<token>` endpoint serves the ~372MB zip
- **Annotations**: XML contour annotations -> bounding boxes, keyframes extracted from `gt_<id>.flv` videos (flat archive of `gt_<id>.flv` + `gt_<id>.xml`)
- **Category filter**: `fish`
- **Split**: By video ID (106-109 val, 110-124 train)
- **Size**: 721 train / 192 val images; 3,061 / 399 annotations
- **Special**: Requires OpenCV (`cv2`) for video frame extraction

### kakadu
- **Source**: Manual download
- **Download**: Manual - place dataset in `data/raw/kakadu/`
- **Annotations**: COCO format (cleaned to remove empty bboxes)
- **Category filter**: None (all are fish)
- **Split**: Random
- **Size**: 35,289 train / 8,823 val images; 66,234 / 16,670 annotations

### marine_detect
- **Source**: [Orange-OpenSource/marine-detect](https://github.com/Orange-OpenSource/marine-detect) (two datasets: FishInv + MegaFauna)
- **Download**: Automatic - `FishInv-dataset.zip` (~6.4GB) + `MegaFauna-dataset.zip` (~2.3GB) from the project's Azure blob storage (SAS URLs valid until 2099)
- **Annotations**: normalized YOLO (`class cx cy w h`) -> COCO pixel bbox conversion, two datasets merged (per-source prefix filter avoids duplicating images across both COCO jsons)
- **Category filter**: `turtle`, `ray`, `shark`, `bolbometopon_muricatum`, `chaetodontidae`, `cheilinus_undulatus`, `cromileptes_altivelis`, `fish`, `haemulidae`, `lutjanidae`, `muraenidae`, `scaridae`, `serranidae`
- **Split**: By original split suffix in filename (train/valid/test)
- **Size**: 15,998 train / 4,747 val images; 29,672 / 8,157 annotations
- **Special**: OzFish images are skipped to avoid duplication

### salmon_computer_vision
- **Source**: [Salmon-Computer-Vision/salmon-computer-vision](https://github.com/Salmon-Computer-Vision/salmon-computer-vision) (`yolov6_salmon.tar.gz`, ~100GB)
- **Download**: Automatic via a direct Dropbox archive link (`SALMON_ARCHIVE_URL`)
- **Annotations**: YOLO labels (`images/{train,valid,test}` + `labels/...`) -> COCO. Direct conversion (supervision's `from_yolo`/`as_coco` copied images but never wrote the annotations json). Class names read from the shipped COCO `instances_*.json`.
- **Category filter**: None (all classes are Pacific salmon species -> fish)
- **Empty frames**: kept (like the other video datasets here) — the export is ~1.39M frames, ~69% of them empty background that serve as negatives. Set `positives_only=True` in `yolo_dir_to_coco` to drop them.
- **Split**: By source video (frames from one clip stay together)
- **Size**: 1,070,628 train / 320,540 val images; 388,929 / 91,129 annotations

### fishtrac
- **Source**: [tmandel/fish-detrac](https://github.com/tmandel/fish-detrac); archives served from `https://web.datadrivengame.science/fishtrac/`. Paper: Mandel et al., "Detection Confidence Driven Multi-Object Tracking to Recover Reliable Tracks From Unreliable Detections", Pattern Recognition 2023.
- **Download**: Automatic (`fishtrac-train.zip`)
- **Annotations**: UA-DETRAC MATLAB ground truth (`DETRAC-Train-Annotations-MAT/<seq>.mat`, `gtInfo` X/Y/W/H matrices, 0 = target absent) -> COCO; frames copied out of `DETRAC-images/<seq>/` as `<seq>__<frame>`, boxes clamped to the image bounds
- **Category filter**: None (every box is a fish)
- **Split**: By video (seeded shuffle over the sequences; 2 of the 3 available -> train, 1 -> val)
- **Size**: 371 train / 300 val images; 1,575 / 1,407 annotations
- **Special**: Requires `scipy` (`scipy.io.loadmat`), which is not in `requirements.txt`. Only the 3-video train archive is published (671 frames: `02_Oct_18_Vid-3`, `V1_Leleiwi_26June19_17`, `V1_Leleiwi_26June19_22`) — the docstring's 14 videos / ~3,449 frames describes the full dataset, whose 11-video test set is still "coming soon". `DETRAC_BBOX_ORIGIN` is a manual toggle (`top_left` default, `center_bottom` alternative) that must be verified against `previews/fishtrac_sample_image.png`.

### pomerfish
- **Source**: [Zenodo](https://zenodo.org/records/17432128) (`PomerFish.rar`, CC BY 4.0) — PomerFishObj detection subset
- **Download**: Automatic
- **Annotations**: COCO format (already provided) — `PomerFish/PomerFishObj/combined_standard.json` used directly
- **Category filter**: None — all 10 source classes kept (`Perca fluviatilis`, `Rutilus rutilus`, `Leuciscus idus`, `Oncorhynchus mykiss`, `Thymallus thymallus`, plus 5 `Salmo trutta` life-stage/sex classes)
- **Split**: Random
- **Size**: 11,991 train / 2,998 val images; 16,969 / 4,298 annotations
- **Special**: `.rar` archive — needs `rarfile` (plus an `unrar` binary) or `patoolib`; neither is in `requirements.txt`. Images are prefixed in place under `data/raw/`. The `PomerFishSeg` subset is present in the archive but unused.

### whoi_caribbean_reef_fish
- **Source**: WHOI Reef Solutions Caribbean coral reef fish dataset (a.k.a. "CoreFish"), Google Drive zip (file id `1LENr6D8XW8ivusF2riS0v27Grwa1Uj2q`). Paper: Cai et al., ICCV 2025 Workshops (CV4E).
- **Download**: Automatic via `gdown`
- **Annotations**: `coco_fishonly.json` used directly (the shipped YOLO labels and `coco_species.json` are ignored). Images are resolved by relative path — frame basenames repeat across clips — and copied to a flattened `<survey>__<clip>__<frame>` name.
- **Category filter**: None (single `fish` category)
- **Split**: Official `train_fishonly_split.txt` (7,290 frames); the source `val` and `test` splits both fold into our val via `SOURCE_SPLIT_MAP`. Falls back to a seeded by-clip split if the split file matches nothing.
- **Size**: 7,290 train / 7,200 val images; 43,078 / 56,925 annotations
- **Special**: Requires `gdown` (not in `requirements.txt`). 90 of the 14,580 images listed in `coco_fishonly.json` are missing from the zip and are skipped (14,490 ingested, 100,003 of 100,074 boxes). Val is nearly the size of train because the official test split (5,850 frames) folds into it.
