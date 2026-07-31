# V2.3.0 Validation Report

## Scope

V2.3 implements field-trial preparation and per-site profiles. It does not yet claim final site-specific accuracy, calibrated people/m², or validated tracking.

## Automated checks

```text
V2.3-specific tests: 14 passed
Full reference package: 56 passed
Python compileall: passed
```

## Tested components

- Site ID/profile validation and workspace creation
- Project-relative and absolute video path resolution
- Exact homography calculation and reprojection error
- Map meters-per-pixel calculation and provisional spatial grade
- 4K downscale-aware manual person-size rating
- Unicode Korean-path sample-frame output
- Video probe, sample extraction, contact-sheet creation
- Recording-standard decision rules
- Detection diagnostics with a deterministic fake detector
- Frozen Mixkit baseline and y>=350 ROI configuration

## Runtime-dependent checks reserved for the user's RTX 3070 Windows environment

- Actual YOLO11s 1280/0.15 QC inference on a 4K iPhone trial video
- H.264/SDR metadata from the actual iPhone file
- Feature-based motion stability on the actual scene
- OpenCV GUI interaction for ROI, person-scale, control-point and map-scale tools
- Full 594-frame Mixkit stress/demo processing and H.264 export

## Safety and interpretation gates

- Mixkit settings are preflight defaults only.
- Site-specific validation remains mandatory.
- Map-based Grade B density must be described as an estimate.
- Tracking remains blocked until detection and ROI gates pass.
