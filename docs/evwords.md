# evwords.py: what was said, and when

- `evwords.py` writes down what was said, on this machine, with a time for every word on the event clock. Nothing is sent
  anywhere. It gives captions (`.srt`, `.vtt`), and a list of moments where a video cut is safe: the pauses it measures in
  the sound, best between two sentences.
- It looks for its recogniser's known faults and deals with them: text written without sentences, one phrase written over
  and over while other speech goes by, and words the sound has no time for are done again; what still cannot be right is
  left out and listed.
- `compare` lines up two transcripts of one talk, such as from before and after the sound was processed, so that processing
  cannot quietly change what was said.
- `label` marks each word as the speaker's or the audience's, from the stretches `evmix.py` finds. It is as good as those.
- Names and technical terms are often spelled wrong. Read the captions through before you publish them.
