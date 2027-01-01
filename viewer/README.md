# viewer: a seat in the room

A web page that shows a rebuilt event from a seat: on a VR headset (WebXR, the
standard that headset browsers share) or on an ordinary screen with mouse and keys.
It shows

- the room, as Gaussian splats;
- the speaker, as the recorded video cut out and standing flat at the speaker's place;
- the wall display, showing the right slide at the right time;
- the sound, each track placed where it came from;
- captions, if the scene has them.

What was recorded comes first, and the page says what is what. Parts of the room
the cameras hardly saw are faded. Where nothing was recorded there is a dark grid,
not a made-up wall. The speaker is marked as a flat recording, and each seat says
how far it is from where the camera stood.

## Take a seat: the exact steps

**Start it** (one command, in the repository's folder; on Windows in a Cygwin terminal, not in WSL, which other
devices cannot reach):

    python3 viewer/serve.py /path/to/scene-folder

The next time the folder is remembered, and this is enough:

    python3 viewer/serve.py

It prints the addresses to open and runs until Ctrl-C. (Once, before the very first start:
`sh viewer/get_vendor.sh`. It fetches the 3D engine, three.js, MIT, into `viewer/vendor/`.)

**In an ordinary browser** (Chrome, Edge, Firefox; on the same computer or any other on the local network)

1. Open `https://localhost:8443/` (from another computer: the `https://192.168.x.x:8443/` address it printed).
2. The browser warns that the connection is not private. That is the certificate `serve.py` made for
   itself; nothing is wrong. Press **Advanced**, then **Proceed** (Firefox: **Accept the Risk and Continue**).
3. If several events are listed, click one. Wait for the bar; then press **Take a seat**.
4. Press the space bar to play. Drag to look around, W A S D to lean, 1 to 9 to change seats, C for captions.

**On a headset** (any headset with a browser that has WebXR: Meta Quest, Pico, Vision Pro; not tried on a real one yet)

1. Headset and computer on the same local network (the headset on the WiFi of the network the computer is on).
2. Only once: let the headset through the Windows firewall. In PowerShell **as administrator**:

       New-NetFirewallRule -DisplayName "k3d viewer" -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow -RemoteAddress LocalSubnet

   (If the headset is on another subnet than the computer, give that one instead, for example
   `-RemoteAddress 192.168.0.0/16`.)
3. Start the server as above. It prints `Open on the headset: https://192.168.x.x:8443/`. If it prints several,
   take the one on the headset's network.
4. In the headset, open its browser and type that address, with `https://` in front.
5. The browser warns about the certificate, as above: **Advanced**, then **Proceed to ... (unsafe)**.
   (Safari on Vision Pro: **Show Details**, then **visit this website**.) Once per headset.
6. Press **Take a seat**, then **Enter VR** at the top, and allow it when asked.
7. The controls float in front of you. Point at **Play** and pull the trigger (or pinch).
8. If it stutters: leave VR, choose a smaller **VR picture** at the bottom of the page (70% first), enter again.

A scene to try it with, when there is no real one yet:

    python3 viewer/make_demo.py /tmp/demo    # a made-up scene: box room, flat figure, three slides, two tones
    python3 viewer/serve.py /tmp/demo

### Controls

| In the headset | |
|---|---|
| Trigger or pinch, pointing at nothing | show or hide the controls (the other seats show with them) |
| Trigger or pinch on a button or on another seat | choose it |
| Thumbstick left / right | back / forward 10 seconds |
| A or X | play or pause |
| B or Y, or grip | show or hide the controls |
| Thumbstick press, or **Sit here** | line the seat up with where your head is now |

You can lean and look around freely. Beyond the seat's reach (0.8 m unless the scene
says otherwise) the view darkens: the rebuilt room is only trusted near the seat.

If the page says "VR needs https", the address was opened with `http://`.
If the headset cannot reach the address at all: step 2 above, and "Windows and WSL" below.

| On a screen | |
|---|---|
| Drag | look around |
| Wheel | zoom |
| W A S D, R F | move your head: forward, left, back, right, up, down |
| Home | back to the middle of the seat |
| Space | play or pause |
| ← → | back or forward 5 seconds (Shift: 30) |
| 1 … 9 | choose a seat; T shows the other seats in the room (click one to go there) |
| C | captions |
| M | parts the cameras hardly saw: fade, mark in pink, hide, show as they are |
| [ ] | draw less or more of the room |
| L | labels in the room |
| V | enter VR |

## What runs where

| File | |
|---|---|
| `serve.py` | serves the page and the data folders over HTTPS; standard library only |
| `index.html`, `k3d.css`, `js/` | the page |
| `get_vendor.sh` | fetches pinned third-party code into `vendor/` (not in the repository) |
| `mkscene.py` | puts the other tools' results together as one scene folder (below) |
| `splatpack.py` | packs a splat PLY into the compact form |
| `make_demo.py` | makes the made-up scene |
| `headless.py` | opens a scene in a headless browser and saves pictures, or measures the drawing speed; used by the test |

`serve.py`:

- makes a self-signed certificate on first run and keeps it in `~/.k3d-viewer/` (not in the repository);
- serves only the viewer's own page files and regular files inside the folders named on the
  command line, with a known media extension; no listings, no hidden files, no links leading outside;
- supports range requests (needed to seek in video and sound);
- remembers the folders it was given (in `~/.k3d-viewer/folders.json`) and serves the same ones when started without any;
- answers only clients on this machine or on a private network address (`--allow-public` turns that off);
- sends a content security policy with the page, so the page can load nothing from another site.

Several folders can be served: `python3 viewer/serve.py pilot=/disk/scene room=/disk/splats`.
Each is reachable as `/data/<name>/...`. A scene file may point into another folder with an
address that starts with `/data/`.

### Windows and WSL

Under WSL with its default networking, other devices cannot reach a server inside WSL.
Run `serve.py` with a Python on the Windows side (Cygwin's `python3` is enough; `serve.py`
needs only the standard library and the `openssl` program), and let the port through the
Windows firewall (step 2 of "On a headset").

## The scene file

One JSON file describes everything. Paths are relative to the scene file (or start with
`/data/<name>/`). All positions and lengths are in **room coordinates**, whatever the room
model uses; `frame` says how they map to metres. Times are **event time** in seconds. Each
sound and video file has `offset` and `rate` with `t_event = rate * t_file + offset`, the
form `evsync.py` writes. `time.open_at` (optional) is where the clock stands when the page opens,
for an event whose first minutes have little to see.

```json
{
  "k3d_scene": 1,
  "title": "Talk, meeting room",
  "note": "one line shown on the start page",
  "frame": { "up": [0, 0, 1], "metres_per_unit": 0.5 },
  "time": { "start": 0, "end": 3240, "open_at": 900 },

  "room": {
    "splats": "room.ply",
    "compact": "room.splat",
    "compact_seen": "room.seen",
    "seen_property": "seen",
    "seen_faint_below": 2,
    "seen_solid_from": 2,
    "camera_positions": 240,
    "budget": 400000
  },

  "seats": [
    { "id": "front", "label": "Front row", "eye": [-1.6, 8.4, 2.4], "facing": [0, 1, 0],
      "reach": 1.6, "note": "near the wide camera" },
    { "id": "back", "label": "Back right", "eye": [4.0, 2.4, 2.5], "look_at": [1.2, 15.9, 3.4] }
  ],

  "layers": [
    { "id": "speaker", "label": "Speaker", "video": "speaker.mp4", "matte": "right",
      "offset": 12.48, "rate": 1.0,
      "foot": [-3.2, 13.2, 0], "height": 3.6,
      "recorded_from": [0, 4, 3], "turn": "seat" }
  ],

  "displays": [
    { "id": "screen", "label": "Wall display",
      "corners": [[-1.2, 15.9, 4.75], [3.6, 15.9, 4.75], [3.6, 15.9, 2.05], [-1.2, 15.9, 2.05]],
      "slides": [ { "t": 0, "image": "slides/01.jpg" }, { "t": 95.2, "image": "slides/02.jpg" },
                  { "t": 3100, "image": null } ],
      "clear": 0.12 }
  ],

  "audio": {
    "gain": 1.0,
    "stems": [
      { "id": "speaker", "label": "Speaker", "src": "speaker.m4a", "offset": 0, "follow": "speaker" },
      { "id": "audience", "label": "Audience", "src": "audience.m4a", "pos": [0, 6, 2.4] },
      { "id": "room", "label": "Room tone", "src": "room.m4a", "pos": null }
    ]
  },

  "captions": { "src": "captions.vtt", "offset": 0, "note": "made by speech recognition; may be wrong" }
}
```

`"listed": false` at the top keeps a scene off the start page (it still opens with `?scene=`).
`time` may be left out: the event then runs from 0 to the end of the longest file.

### frame

| Key | |
|---|---|
| `up` | the direction that is up in room coordinates (default `[0, 1, 0]`) |
| `metres_per_unit` | length of one room unit in metres (default 1) |
| `matrix` | instead of both: a 4 x 4 matrix (rows) from room coordinates to metres with Y up |

### room

| Key | |
|---|---|
| `splats` | the standard 3D Gaussian splat PLY (binary little endian; `x y z`, `f_dc_0..2`, `opacity`, `scale_0..2`, `rot_0..3` as trainers write them). Other properties are ignored; only the base colour is used. A plain coloured point cloud (`x y z red green blue`) is shown as dots |
| `compact`, `compact_seen` | the compact form made by `splatpack.py` (below). Used when present; the PLY is then not loaded |
| `seen_property` | name of the PLY property holding, per splat, the number of camera positions that saw it. Found without being named if it is called `seen` |
| `seen_faint_below`, `seen_solid_from` | splats seen from fewer positions than the first are "hardly seen" (default 2); from the second on they are shown in full (default 2; give a higher number for a gentle passage) |
| `camera_positions` | how many camera positions went into the room (only shown to the visitor) |
| `budget` | most splats to draw on a strong machine (a weak one uses its own, lower limit) |
| `point_size` | size of the dots of a point cloud, in room units (default 0.01) |

Without a per-splat count the page says that it cannot tell what was hardly seen.

### seats

`eye` is where the visitor's eyes are; `facing` (a direction) or `look_at` (a point) is
where the seat looks. `reach` is how far the head may move from `eye` before the view
darkens. In a headset the head is placed at `eye` wherever the visitor really is, so a
standing visitor is "seated" too. Offer seats near where cameras stood: the speaker layer
is only right from there.

### layers

A layer is one recorded person: a video with a matte, standing flat in the room.

| Key | |
|---|---|
| `video` | H.264 MP4 (`yuv420p`; a keyframe every second or so makes seeking quick). Its sound is never played |
| `matte` | where the transparency is: `right` (colour in the left half of the picture, matte in the right half, white = keep; the default), `bottom` (colour on top, matte below), `alpha` (a WebM, VP9, with its own transparency), `none` |
| `offset`, `rate` | `t_event = rate * t_file + offset` |
| `foot`, `height` | where the bottom centre of the picture stands, and how tall the picture is |
| `track` | instead of `foot`: a list of `{ "t", "foot", "height" }` over event time; in between it moves in a straight line |
| `view` | instead of both: the camera that recorded the picture, and the viewer works out where it stands (below) |
| `aspect` | width / height of the picture (default: from the video) |
| `turn` | `seat` (default): the picture faces the chosen seat. `camera`: it faces where the camera stood. `head`: it follows the visitor's head. `fixed`: it faces `facing` |
| `recorded_from` | where the camera stood. The page tells the visitor how many degrees the seat is away from it |

`view` takes what a camera solver and a cut-out tool already know:

```json
"view": { "position": [1.0, 4.0, 3.0],
          "rotation": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
          "focal": 2150, "size": [1920, 1080], "centre": [960, 540],
          "crop": [700, 180, 520, 900], "distance": 9.7 }
```

`position` is where the camera stood and `rotation` (3 x 3, rows) turns room coordinates into
camera coordinates, with the camera looking along +z, x to the right and y down (the COLMAP
convention). `focal` is in pixels of the camera picture, `crop` is the window of that picture
the video holds (`[x, y, width, height]`; left out, the whole picture), and `distance` is how
far along the camera's axis the person stood, in room units. The bottom centre of the window,
pushed out to that distance, is where the picture stands; its height follows. `recorded_from`
is then the camera position.

When the window is wider than the person, or the person walks, add a `path`:
`"path": [{ "t": 956.0, "x": 1402.5, "distance": 6.61 }, ...]`, over event time. `x` is the person's
pixel column in the camera picture. The picture then turns towards the seat about the person, who
so stands in the right place from every seat, and moves nearer and further with `distance`.
`mkscene.py` writes it: from the face's place in the room if there is one (`--speaker-place`),
otherwise from the person's outline, at one distance.

The room is drawn in two parts, what is behind the picture and what is in front of it,
so a lectern in front of the speaker hides the legs as it should.

For headsets prefer the H.264 form with the matte in the right half: headsets decode H.264 in
hardware, while a WebM with transparency is decoded in software.

### displays

`corners` are the four corners of the display as seen from the room: top left, top right,
bottom right, bottom left. `slides` is a list of `{ "t", "image" }`: from time `t` the
display shows `image` (JPEG or PNG) until the next entry; `null` means dark. The splats of
the real display within `clear` (room units) of that rectangle are removed so the sharp
slide is not seen through a blurred one. `frame_width` (room units, default 0) draws a dark frame
that wide round the picture and empties the room there too.

### audio

Each stem is one sound file: WAV, AAC in M4A, Opus or MP3, whatever the browser plays.
`pos` places it in the room; `null` plays it unplaced (room tone); `follow` names a layer
and the sound then comes from that person's head. `channel` picks one channel of a file
with several (tested on desktop Chromium only; one file per stem is the safe form).
`ref_distance` (room units, default 2 m) and `rolloff` (default 1) set how fast it gets
quieter with distance. The first file listed leads the clock; the others and the video follow it.

### captions

`src` is a WebVTT file; or give `cues`: `[ { "start", "end", "text" } ]`. `offset` is added to
their times. `note` is shown to the visitor (say where the text comes from).

## Making a scene from the other tools' results

    python3 viewer/mkscene.py -o SCENE_FOLDER --title "Talk" \
        --cameras cameras.json --timeline sync.json --room room.ply --support room.support.u8 \
        --layer speaker.json --slides slides.json \
        --speech mix.wav --speech-start 12.5 --captions words.vtt
    python3 viewer/serve.py SCENE_FOLDER

Every part is optional; what cannot be placed is left out and listed (`left_out` in the scene file;
the page shows the list under "What am I seeing?").

- **Seats** are put where the tripods stood (`cameras.json` from `evcam.py export`), or where a file
  given with `--place` wants them (`{"seats": [...]}`; it may also give the display's dark frame
  and a note for the page). `--timeline` names the event's sync file (`evsync.py`); with it every
  camera view gets its span in event time, which is how a cut-out or a slide measurement finds
  the view it was filmed in.
- **The room** (`evsplat.py train`) is packed into the compact form. `--room-cut "x<-5.5"` leaves
  out what lies there, in room coordinates: reflections behind a glass wall, say.
- **The speaker** (`evpeople.py layer`) is stood in the room by the camera that filmed the cut-out:
  along that camera's line of sight, where the feet meet the floor; when the feet are not in the
  picture, at the distance of the face (`--speaker-place`, from `evcam.py`) or at
  `--layer-distance`. Give `--layer` once for each cut-out; the scene runs from the start of the
  first to the end of the last unless `--start` and `--end` say otherwise.
- **The display** stands where the camera solve has it, if the cameras file says so. If not:
  `evslides.py event` gives its corners in camera pixels, and each corner is put where the sight
  lines from two or more tripod positions meet. The scene file keeps how well they met
  (`placement`: by how much the lines miss each other, and the size and shape found).
- **Speech** comes from the speaker; it is converted to AAC, and only the part within the scene's
  time is kept, because long WAV files are too big to send to a headset. Without a cut-out it
  comes from the display when the display's place was measured, and from nowhere in particular
  (the same in both ears) when it was not.

**A room without a cameras file** (trained from another camera solve, say): `--place PLACE.json` gives,
in the room's own coordinates, the up direction and scale, the seats, the display's corners and the
speaker's place, each with a note that says how it was found. The notes end up on the page. If the
camera that filmed the cut-out is known in that room, give it there too, and the speaker stands as
large as that camera saw it. The keys are listed at the top of `mkscene.py`.

**When the room could not be rebuilt** (one camera, or the camera solve failed), add `--stage`:

    python3 viewer/mkscene.py -o SCENE_FOLDER --title "Talk" --stage \
        --layer speaker.json --slides slides.json --speech mix.wav --speech-start 12.5

What the cameras cannot place goes into a made-up layout: a display 3.2 m wide five metres ahead
of the seat, the speaker to its left, two seats. There is no room around them, only the grid
that means "nothing recorded here", and the notes of the scene, the display and the speaker say
that the layout is made up. The cut-out is scaled so that the person's outline is
`--stage-person` metres tall (1.7) and its lower edge is `--stage-lift` metres above the floor
(0; give the height of the lectern or table if it hides the legs). This is a sit-in with the
real speaker, slides and sound, but not a rebuilt room.

`python3 viewer/mkscene.py --selftest` checks this geometry on made-up numbers, and that the
converted sound starts at the same moment as the file it was made from.

## The compact room format

    python3 viewer/splatpack.py room.ply room.splat [--max 600000] [--seen-property NAME | --seen-file COUNTS.u8]

The camera counts are read from a PLY property (`seen` or `support` are found without being
named) or from a file of one byte per splat in the PLY's order.

`room.splat` is the common 32-byte layout: position (3 x float32), scale (3 x float32, lengths),
colour and opacity (4 x uint8), rotation (4 x uint8: w x y z as 128 + 128 q). The splats are put
in the order in which a thinned room keeps them: a fixed draw in which opaque and large splats
are the likeliest to come early, so **the start of the file is a thinned room** that keeps what
covers most and still has some of everything. A headset asks the server for only as many bytes
as it will draw. `room.seen` holds the camera count of each splat, one byte each, same order.

## Weak headsets

- On a headset or phone by itself the page keeps at most 700 000 splats in memory and draws
  150 000. On a desktop it keeps 4 000 000 and draws 1 500 000 on the screen and 500 000 in a
  headset connected to it. `?load=`, `?budget=` and `?xrbudget=` in the address change this.
- If frames come too slowly it draws less of the room by itself (`?auto=0` turns that off):
  first without the faintest rims of the splats, then with fewer splats. If a third fewer did
  not make frames quicker, they are put back, and the page says that a smaller picture would help.
  **Room −** / **Room +** on the panel, `[` `]` on a keyboard, or the Room slider set it by hand.
- In a thinned room each splat that is drawn stands in for neighbours that are not, and is drawn
  larger by as much. Surfaces stay closed; what is lost is detail.
- **VR picture** on the bottom bar (shown when the browser has VR) draws the headset picture
  at 85%, 70% or 55% of its size: the cheapest way to gain speed. Choose it before **Enter VR**;
  the browser remembers it. `?xrscale=0.7` in the address does the same.
- Sorting the splats runs off the main thread and uses distance from the eye, so turning
  the head needs no new sort.

**Measured** on a desktop graphics card (NVIDIA Quadro GP100, from 2016), not in a headset, with a
real rebuilt room of 321 000 splats, in which 31 to 46 splats lie over each other in every direction.
Milliseconds for drawing one picture of 4128 x 2208 (the pixels of a headset's two eyes), from the
two seats measured:

| | whole room | thinned to 50 000 |
|---|---|---|
| now | 6.8 and 5.2 | 4.4 and 4.0 |
| before splats were drawn only as far as they can be seen | 13.2 and 6.0 | 6.1 and 4.6 |
| nothing of the room visible | 3.6 and 3.9 | 1.2 and 1.4 |

So each 100 000 splats cost about 0.9 ms an eye, and their pixels 1 to 3 ms. A headset shows a
picture every 14 ms (72 a second) or 11 ms (90): reckoned from these numbers, about 500 000 splats
fit into 14 ms on this card. That is where the default for a connected headset comes from. The
150 000 for a headset by itself are a guess: its chip is several times slower, and none was tried.

The frames a second that `headless.py --speed --gpu` prints (11 to 24 at this size, 48 to 70 at
1920 x 1080) say little about the drawing: 42 of 45 ms a frame are still there with nothing of the
room drawn. They are what a browser without a screen needs to hand the picture on. `--times 956`
makes it play from that event time; without it, it plays the scene's first seconds, where there may
be no speaker on show.

Other address parameters: `?scene=` (address of the scene file), `seat=`, `t=` (start time),
`marks=fade|mark|hide|off`, `compact=0` (load the PLY although a compact file exists),
`play=1`, `debug=1` (numbers on screen).

## Pictures without a headset

    python3 viewer/headless.py /folder/with/scene -o /tmp/shots --times 60 600 --seats front back

starts its own server, opens the scene in a headless Chromium (software drawing, slow but
exact) and saves one picture per seat and time, plus what the page reported for each.
`--seats all` takes every seat, `--turn -60 0 60` also turns the head.

    python3 viewer/headless.py /folder/with/scene -o /tmp/speed --speed 100000 300000 0 --gpu

takes no pictures: it plays the scene for five seconds at each splat budget (0 = all that is
loaded) and prints the frames a second, how far video and sound were from the clock, and the
name of what drew the picture. `--gpu` lets the browser use the graphics card; without it the
numbers only describe software drawing. On Windows run it with Cygwin's Python and name the
installed browser with `--browser` (the WSL side has no graphics card for a browser).

## Test

    python3 tests/test_viewer.py --shots /tmp/viewer-shots

makes the made-up scene, serves it over HTTPS and opens it in a headless Chromium. It checks
the server (ranges, nothing outside the folders), the pictures (not blank, seats differ, the
right slide at the right time, the video layer in step with the clock standing still and
playing, the lectern in front of the flat speaker, faded parts, thinning, both room formats),
the sound (in step; left and right ears, measured inside the page), captions, a scene with no
room made by `mkscene.py --stage`, a scene that `mkscene.py` makes from parts in the other
tools' formats (speaker and display must stand where they were), and that the page asked for
nothing outside the machine. It starts with the checks of `mkscene.py --selftest`.
With `sh viewer/get_vendor.sh --dev` it also enters VR
against an emulated headset: two eyes, head placed at the seat, controller buttons, the pointer.

The checks run in parts side by side, each in its own browser; the part that measures timing and
sound runs alone at the end. `--parts playing headset` runs only those named (`pictures`,
`playing`, `unseen`, `made`, `headset`). All of it took 55 to 119 seconds in the last five runs,
on a busy machine with 32 threads, drawing in software.

**Not tested, because it needs a real headset:** speed and how many splats a given headset
can draw, comfort, whether the sound placement is convincing, hand tracking, the certificate
warning in the headset's own browser, and video decoding on the headset. The emulation only
shows that the page drives the WebXR interface correctly.

## Limits

- Splat colour does not change with the viewing direction (only the base colour is used).
- One sort order for both eyes; splats are blended in distance order, which can pop a little when leaning.
- People are flat. From a seat far from the camera that filmed them they look flat and turned.
- Several sound files are kept in step to a few hundredths of a second, which is fine for
  separate sources but not for two microphones on the same voice. Mix those into one stem.

## Third-party code

| | Licence | Used for |
|---|---|---|
| three.js 0.188.0 | MIT | 3D engine, WebXR session handling. Fetched by `get_vendor.sh` |
| IWER 2.10.0 | MIT | headset emulator, test only (`get_vendor.sh --dev`) |

The splat drawing, sorting, file readers and the server are this project's own code.
