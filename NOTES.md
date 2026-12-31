# Picking this up

## Next steps

1. Run `kdsession.py` on the folder of old sessions; note which projects share a room.
2. Pick the room with the most cameras, stills and surviving original files.
3. Run `evsync.py scan` on one talk and compare with the hand alignment in `sessions.json`.
4. First combined audio track from all microphones.
5. Camera solve and static room model.

## Decisions so far

- Fit all frames together, on a grid finer than the video, simulating each camera's
  pixel size, blur and compression. Aim for alignment to about 0.1 pixel.
- Give more weight to keyframes and freshly coded blocks: codecs copy blocks between
  frames, so neighbouring frames are not independent samples.
- Work from original camera files, not edited exports.
- Insert original slide decks as flat images where available.
- Blender 5.3 or later: imports Gaussian splats natively, cannot export them.
  Playback of splats that change every frame has not been checked.

## Tests before paying for large jobs

- Leave one SLR still out of the fit, render from its position, compare.
- Halve the video size, reconstruct, compare with the full-size original.

## GP100

Pascal card. PyTorch dropped Pascal from its CUDA 12.8+ builds, and 2.14 is the last
release with CUDA 12.6 wheels, so pin that build (not yet tried on this card):

    python3 -m venv .venv
    .venv/bin/pip install "torch<2.15" torchvision --index-url https://download.pytorch.org/whl/cu126
    .venv/bin/python -c "import torch; print(torch.cuda.get_device_name(), torch.ones(3).cuda().sum())"

The sync and session tools do not use the GPU.
