# blender/: the rebuilt event as a Blender scene

Blender is where the rebuilt event is looked at, where new camera angles are chosen and where
unwanted objects are taken out. These scripts are the bridge. They run inside Blender's own
Python, with no window, and talk to the rest of the project through files only.

| Script | Does |
|---|---|
| `k3d_scene.py` | builds a `.blend` from the results: room, cameras, display with slides, markers, sound |
| `k3d_render.py` | renders a shot from a new camera path, or from any camera in the scene, to pictures or video |
| `k3d_export.py` | takes decisions back out: a camera's path as JSON, the room without the removed objects |
| `k3d_blender.sh` | starts Blender for the three scripts above |
| `k3d_over.py` | renders a shot with the room drawn by the splat renderer (`evsplat.py`) and the rest by Blender |
| `k3d_relief.py` | lays one real picture on its own depth, for a short camera move near a real camera |
| `k3d_compare.py` | check of a finished scene: each real camera's picture from Blender beside the real frame |
| `k3d_common.py` | shared code and the conventions |

    blender/k3d_blender.sh scene  --event event.json --solve solve/ --room room.ply \
                                  --slides slides.json -o out/scene.blend --report out/report.json
    blender/k3d_blender.sh render --blend out/scene.blend --path shot.json -o out/shot.mp4
    blender/k3d_blender.sh render --blend out/scene.blend --camera A --t 754.2 -o out/a.png
    blender/k3d_blender.sh export --blend out/scene.blend --camera Camera --path mine.json
    blender/k3d_blender.sh export --blend out/scene.blend --room out/room_clean.ply
    python3 blender/k3d_compare.py --blend out/scene.blend --event event.json -o out/compare

The same without the wrapper: `blender -b -P blender/k3d_scene.py -- ...`. Each script's docstring
lists its options. Test: `python3 tests/test_blender.py` (two to three minutes, all on the CPU;
skips when Blender is not installed).

## What is in the scene

- **`k3d_world`**: an empty object that holds the step from solve space to Blender's world (Z up,
  metres when the solve knows them). The room, the cameras and the display are its children and keep
  the solve's own coordinates, so nothing is converted twice.
- **`room`** (collection Room): Gaussian splats, or a point cloud or mesh. **`sparse_points`**
  (collection Sparse): the solve's sparse points, hidden unless there is no room.
- **`cam.<name>`** (collection Cameras): one per real camera. Position fixed or keyed; direction and
  lens keyed at every solved pose, straight lines in between. The picture size of each camera, the
  recordings it wrote, its lens distortion and the pictures its poses were solved from are stored on
  the object (`k3d_width`, `k3d_height`, `k3d_files`, `k3d_distortion`, `k3d_k1` for a zoom lens,
  `k3d_images`, `k3d_aspect`).
- **`display`** (collection Display): a flat panel that glows with the slide of the moment. The slide
  pictures are copied to `slides/` beside the `.blend`, numbered; number 1 is black ("nothing shown").
- **`figure.<name>`** (collection People): a person cut out of a recording, see `--figure` below.
- **`relief.<name>`** (collection Relief): a real picture on its own depth, see `--relief` below.
- **Collection Shots**: cameras made from shot files (`k3d_scene.py --shot`, `k3d_render.py --keep`).
- **Timeline markers**: the start of every video recording, and every slide change.
- **Sequencer**: the event's sound, placed on the event's clock.
- Colours are shown as recorded (view transform "Standard"), on a black background.

Time: `frame = 1 + (t - t0) * fps`, with `t` the event time in seconds (evsync's `t_ref`), `t0` the
earliest moment anything was recorded, and `fps` the rate most of the video has (for example 30000/1001).
`t0` is kept on the scene as `k3d_t0`. Renders use fractions of a frame, so a picture can be asked
for at the exact time of a real frame.

### Working in the scene by hand

- Scrub the timeline: cameras turn and zoom, slides change, the sound plays.
- Look through a real camera: select it, View > Cameras > Set Active Object as Camera.
- A new angle: add a camera, place it, key it if it should move. `k3d_render.py --camera <its name>`
  renders it; `k3d_export.py --camera <its name> --path x.json` writes its path for other tools.
- Remove an object from the room: add a cube, scale and turn it until it encloses the object, and
  give it a name that starts with `remove`. Renders and `k3d_export.py --room` leave out every splat
  whose centre is inside such a box. The splats stay in the `.blend`; delete the box to get them back.
- Cut away what floats outside the room: a cube around the room with a name that starts with `keep`.
  When there are `keep` boxes, only splats inside one of them are used.

## Conventions (the part that goes wrong silently)

- A camera pose is what COLMAP writes: `X_cam = R * X_world + t`, the camera looks along +z, x to the
  right, y down. Quaternions are `w, x, y, z`. Blender's camera looks along -z with y up, so the
  Blender camera's rotation is `R^T * diag(1, -1, -1)` and its location is `-R^T * t`.
- Pixels: `(0, 0)` is the top-left corner of the top-left pixel; the first pixel's centre is
  `(0.5, 0.5)`. `u = fx * x/z + cx`, `v = fy * y/z + cy`. (OpenCV-style numbers that put the first
  pixel's centre at `(0, 0)` need 0.5 added to `cx` and `cy`.)
- Lens: every Blender camera has a 36 mm wide sensor fitted to the picture width, so
  `lens_mm = fx * 36 / width`. The lens centre becomes `shift_x = (width/2 - cx) / width` and
  `shift_y = (cy - height/2) / width * fx/fy`. Pixels that are not square (`fx != fy`) are set as
  the render's pixel aspect when that camera is rendered.
- Lens distortion is not applied: Blender's picture is the undistorted one. Compare it with an
  undistorted frame (`k3d_compare.py` does that). The per-frame JSON that `k3d_render.py` writes
  carries the real camera's `distortion` terms, so another tool can put the distortion back.
- The test checks all of this with a rolled camera whose lens centre is off the middle, a camera with
  non-square pixels that pans and zooms, and a solve space that is turned, shifted and scaled against
  the world: known points land within 0.25 pixel of where plain projection puts them.

## Inputs

### `--event`: the event's clock
The JSON that `evsync.py scan` writes. Used for the frame rate, the time range, a marker at the start
of every video file, and the reference recording as the sound (unless `--audio FILE@SECONDS` is given:
a sound file and the event time of its first sample).

### `--solve`: the camera solve
A folder with a COLMAP model (`cameras`, `images`, `points3D`, `.txt` or `.bin`; also looked for in
`sparse/0`) and `cameras.json`. The COLMAP model gives the sparse points. `cameras.json` gives the
real cameras over time:

    {"world": {"matrix": [[...4x4...]]},
     "cameras": [
       {"name": "A", "width": 1920, "height": 1080, "files": ["..."],
        "cx": 960.0, "cy": 540.0, "position": [x, y, z],
        "poses": [{"t": 12.0, "q": [w, x, y, z], "fx": 1500.0},
                  {"t": 13.0, "q": [w, x, y, z], "fx": 1720.0}]}]}

- `world.matrix` (optional): solve space to the real world, 4x4, Z up, metres. Without it the scene
  is turned so that the cameras' average "up" is Z, and its size stays that of the solve.
- Per pose: `t` (event seconds), `q`, and `position` or COLMAP's `tvec`; `fx` (pixels), and
  optionally `fy`, `cx`, `cy`. Anything that does not change can be given once on the camera instead.
- Optional per pose: `t_end`. The camera then stands still in this pose from `t` to `t_end` (a
  camera on a tripod between two moves). Between poses it goes evenly from one to the next.
- `k1`, `k2`, `p1`, `p2`, `k3` on the camera (`k1` also per pose, for a zoom lens): the lens
  distortion, as COLMAP and OpenCV write it. Blender's picture is the one with no distortion; the
  terms are kept on the camera object, and used to put the display in the right place.
- Optional per pose: `image`, the picture this pose was solved from (`k3d_compare.py --images`
  puts Blender's picture beside it).
- The file that `evcam.py export` writes is read as it is (it has `recordings`, each with `views`,
  and no `cameras`). Each recording becomes one camera. A view is a stretch in which the camera
  stood still: its pose (`position`, `R_room_to_camera`, `f_px`, `k1`) is held from the stretch's
  first to its last moment. The times are `t0_event`/`t1_event` when the file has them; otherwise
  the view's `t0`/`t1` in its recording file are put on the event clock with `--event`. The room
  frame of that file is kept as it is (Z up). The picture size comes from `width`/`height` on the
  recording or the view, else from the COLMAP model in `export/sparse/0` (pictures named by view
  id). The lens centre is taken as the middle of the picture.
- A COLMAP model is looked for in the solve folder itself, then `sparse/0`, `sparse`,
  `export/sparse/0`, `export`, `colmap/sparse/0`, `colmap`, `model`.
- Without `cameras.json` the cameras come from the COLMAP model's images, and `--frame-times
  times.json` says when each picture was taken and which camera took it:
  `{"image name": {"t": seconds, "camera": "A", "file": "recording"}}`. Pictures with the same
  `camera` become one camera, each pose with the lens COLMAP gave its image. A plain
  `{"image name": seconds}` is enough when each COLMAP camera is one real camera (`cam.cam1`,
  `cam.cam2`, ...). With no times file the images sit one second apart in name order.

### `--room`: the room
- `.ply` in the usual Gaussian-splat layout (`x y z`, `f_dc_*`, `f_rest_*`, `opacity`, `scale_*`,
  `rot_*`): imported as splats. Coordinates are taken as they are in the file (solve space).
- `.spz`: splats. The format is Y-up; it is turned so that it sits where the `.ply` it was made from
  would sit.
- `.ply` with only points, or `--room-as points`: small balls with their own colour.
- `.ply` with faces, `.obj`, `.glb`: a mesh.

### `--slides`: the display

    {"display": {"corners": [[x, y, z], [x, y, z], [x, y, z], [x, y, z]]},
     "slides": [{"t": 61.5, "image": "deck/Page-01.jpg"}, {"t": 140.2, "image": "deck/Page-02.jpg"},
                {"t": 3300.0, "image": null}]}

`corners`: top-left, top-right, bottom-right, bottom-left of the screen, in solve space. Each entry
holds from its `t` until the next one; `image` is relative to the JSON file; `null` means nothing
is shown. Optional `label` names the marker.

When the corners are only known in the pictures, give what the cameras saw instead, from at least
two camera positions, and the corners are placed in 3D from the solve:

    {"display": {"views": [
        {"camera": "A", "t": 300.0, "corners": [[u, v], [u, v], [u, v], [u, v]]},
        {"camera": "B", "t": 512.5, "corners": [...], "size": [960, 540], "first_pixel_centre": 0.0}]}, ...}

`size`: the picture size the corners were measured in, when it is not the solve's. `first_pixel_centre`:
0.5 (default, the convention here) or 0.0 (OpenCV-style numbers). The report gives the worst
disagreement between the views in pixels, which is a check of the slide tracking against the solve.

The file that `evslides.py event` writes can be given as it is: its `timeline` gives the slides
(`image_path`, `start`, `end`), and its `recordings[].corner_stretches` give the views of the
display, for every recording that one of the solved cameras wrote (`files` in `cameras.json`).
Only moments at which a camera's pose is known are used: inside a `t` to `t_end` stretch, or at a
solved pose; up to eight per recording, those with the most measurements first.

### `--figure` and `--place`: a person in the room
`--figure` takes the JSON of a cut-out made by `evpeople.py layer` (a video with the colour in its
left half and the matte in its right half). The person stands in the scene as a flat upright picture
that faces the camera that filmed it. `--place` says where the person was: `{"rows": [[t, x, y, z], ...]}`
in solve space (`evcam.py speaker`). Size and position follow from the filming camera's pose and lens, so
from that camera the figure looks exactly as filmed. It is visible only while its film runs, and the
camera's picture offset from the event file is counted. `--figure-gain 1.6` makes the figure 1.6 times as
bright, when the room is brighter than the filming camera's picture. The figure is flat: seen from the side it gets
narrow. A shot with `"turn_figures": 1` turns it about the person's own upright axis to face the new
camera (0.5: half way). It then has its full width, but still looks where it looked in the recording.

### `--relief`: a real picture on its own depth
`k3d_relief.py` lays a picture over a mesh at the distances an inverse-depth map gives
(`evsplat.py depths` writes such maps, fitted to the solve). From the camera's own place it is the picture
itself; a step to the side, near things move against far ones. What was hidden behind something near
is filled with stretched background: a guess. Good for moves of about a metre. Reliefs are hidden in
renders when the scene has a room; a shot names the ones it wants in `show`.

### `--trainer-blur`
Splat trainers widen each splat on the screen by a fixed blur (0.3 square pixels is usual). Blender
does not, so a trained room shows gaps in it. `--trainer-blur 0.3@960` widens every splat by that
blur, as the real cameras that saw it did (the middle value) in pictures 960 pixels wide. `k3d_export.py --room`
writes the sizes the room came with.

### Shot files (`k3d_render.py --path`, `k3d_scene.py --shot`, written by `k3d_export.py --path`)

    {"name": "shot1", "size": [1920, 1080], "space": "solve", "interp": "linear",
     "keys": [{"t": 100.0, "position": [x, y, z], "look_at": [x, y, z], "hfov": 40},
              {"t": 108.0, "position": [x, y, z], "q": [w, x, y, z], "fx": 1800}]}

`space`: `solve` (default) or `scene` (Blender's world: Z up). Direction: `look_at` a point, or a
`direction` vector (with optional `up` and `roll` in degrees), or `q`. Lens: `hfov` in degrees,
`focal_mm` on a 36 mm wide sensor, or `fx` in pixels. `k3d_render.py` writes, beside its pictures,
a JSON with the time and the exact camera (position, `q`, `fx`, `fy`, `cx`, `cy`) of every frame.
Optional `"show": [...]` and `"hide": [...]`: objects or collections that this shot takes in or leaves out.
A shot put in the scene with `k3d_scene.py --shot` is rendered with `--camera shot.<name>`, for its whole
length when no time is given.

### A shot through a splat room: `k3d_over.py`

    python3 blender/k3d_over.py --blend out/scene.blend --shot NAME --room out/model.npz \
                                --size 1280x720 --audio mix.wav@0 -o out/shot.mp4

Blender draws the display and the people with nothing behind them, `evsplat.py` draws the room from the
same camera, frame by frame, and the two are laid over each other. The room has no render grain, and
on the processor this is far faster than drawing the splats in Blender. Nothing in the room can hide
the display or a person: fine as long as they stand in front. The `remove` and `keep` boxes are not seen
either: give it the cleaned room that `k3d_export.py --room` writes. `--times T ...` gives single pictures,
`--gpu` uses the GPU through the GPU queue (that way has not been run yet).

## Checking a scene against the footage

`k3d_compare.py` (plain Python, no Blender inside it) renders every real camera's view and puts it
beside the real picture of the same moment: `<camera>.jpg`, with `compare.json` (PSNR, mean
difference). `--event event.json` takes the real frame from the recording by event time;
`--images DIR` uses the pictures the solve was made from (`--count N` per camera). `--overlay` adds
a third picture with the two on top of each other, which shows at a glance whether a camera sits
where the solve says: with only sparse points as the room, the points must lie on the textured
things they came from. Blender's picture has no lens distortion, so the distortion the solve gives
for the camera is first taken out of the real frame (`--keep-distortion` leaves it in). `--only A B`
limits the check to some cameras; `--gpu` renders on the GPU through the GPU queue.

## What Blender can and cannot do with splats (Blender 5.3.1, checked, not assumed)

- It imports splats itself: `.ply` (3DGS layout) and `.spz`. The result is a point cloud whose type is
  "3D Gaussian Splat", with attributes `position`, `scale`, `rotation`, `radiance:base` (colour terms
  and opacity) and `radiance:sh_0` to `radiance:sh_14` (view-dependent colour).
- It cannot write them: PLY export writes no points for such an object and USD export drops the
  colour. `k3d_export.py --room` writes a standard splat `.ply` from the attributes.
- All three render engines draw them. Cycles traces them (CPU, or GPU with CUDA) and needs many
  samples per pixel for a clean picture; EEVEE draws them sorted and clean.
- A splat object can change on every frame: a Geometry Nodes modifier with an "Import PLY" (or
  "Import SPZ") node whose path is built from the frame number gives a new splat cloud per frame,
  with no script. Swapping the object's data between renders works too. (Not used by these
  scripts yet.)
- **Blender mixes half-clear splats in linear light.** Splat trainers mix in display values. A white
  splat of opacity 0.5 over black comes out at 0.75 in Blender (measured: Cycles 0.753, EEVEE 0.741;
  linear-light mixing gives 0.735) and 0.50 in the trainer's renderer.
  Solid surfaces come out right (within 0.03 in the test); soft edges and thin haze come out lighter.
  So a picture from Blender's window is not the picture the splats were fitted to give.
- **`k3d_render.py --mix display` makes Blender mix as the trainers do.** Each splat's colour is
  replaced (in memory, for that render) by the colour that Blender's step to linear light turns
  back into the display value, and the picture is written with the view transform "Raw". Measured
  with Cycles: white of opacity 0.5 over black 0.51 (a trainer gives 0.50), over grey 0.5 0.74
  (0.75). This is exact for splats with one plain colour each (spherical harmonics of degree 0).
  Colour that changes with the viewing direction is only scaled to first order: not exact, and not
  tested. Slide pictures and plain points are converted too; a mesh without a picture texture, or
  anything the owner adds with an ordinary material, comes out too dark in this mode (the render
  names such objects).
- **`k3d_scene.py --mix display` builds the whole scene that way**, so that Blender's window shows
  the trainer's picture too, and every render of the scene follows. Measured on such a scene, same
  three cases (a trainer: 0.75 / 0.50 / 0.50): Cycles 0.739 / 0.506 / 0.499, EEVEE 0.748 / 0.500 /
  0.500. The `.blend` then holds the changed splat colours and the view transform "Raw" (scene
  property `k3d_mix` says so); `k3d_export.py --room` writes the real colours again (checked in
  the test). Do not set the view
  transform back to "Standard" by hand in such a scene: everything gets lighter.

Division of labour that follows: Blender for the layout, the camera paths, removing objects and
looking around; the splat trainer's own renderer for final pictures of the room, driven by the
path files and the cleaned room that `k3d_export.py` writes. `k3d_render.py` is the way to see a
shot at once, and the fallback when no other renderer is at hand; use `--mix display` for a room
of splats.

## Running without a display (measured under WSL 2 with an NVIDIA Pascal card)

| Engine | Runs | Note |
|---|---|---|
| Cycles, CPU | yes | always available; the test uses it |
| Cycles, GPU (CUDA) | yes | only with `--device gpu` (or `auto`). A made-up room of 1.26 million splats at 1920x1080: 4.8 s for the first frame and 2.6 s for the next at 64 samples; 8.3 s for one frame at 256 samples; loading the scene adds about 3 s |
| Cycles, OptiX | no | "OptiX initialization failed" under WSL 2 |
| EEVEE, Workbench, CPU | yes | Mesa's software driver; slow (0.3 million splats at 960x540: about a minute a frame) |
| EEVEE, Workbench, GPU | not dependable | through Mesa's D3D12 driver (`k3d_blender.sh` chooses it with `--device gpu`). Worked on 0.3 million splats at 960x540 (first frame 107 s for the shaders, the next 1.6 s). With 1.26 million splats at 1920x1080 on a busy machine Blender ended after 157 s without a picture; the reason was not found |

The scripts never touch the GPU unless `--device gpu` (or `auto`) is given (`k3d_compare.py`: `--gpu`).
Where several jobs share one GPU, start such a render through the machine's GPU queue:
`k3d-gpu blender/k3d_blender.sh render ... --device gpu`.

## Licence note

Blender is GPL-2.0-or-later. It is used as a separate program. The scripts in this folder use
Blender's Python API and are kept apart from the rest of the project: nothing else imports them.
