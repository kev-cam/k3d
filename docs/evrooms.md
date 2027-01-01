# evrooms.py: which events share a room

`evrooms.py` groups events by room from the pictures alone. It takes a few steady frames from each camera
recording (screen recordings and finished exports are left out), keeps only the features that stay at their
place through the recording (so people and slides drop out), matches frames between events, and rates each
match by how many points fit one flat surface and how widely they are spread over the picture. Events are
joined into a room only on a widely spread match; a match packed into one patch could be one object that was
carried in, and is listed for a person to check, with a side-by-side picture. Needs OpenCV; CPU only.
Test: `python3 tests/test_evrooms.py`.
