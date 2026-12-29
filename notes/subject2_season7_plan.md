# Subject 2, season 7: decision rule and hypotheses, written 2026-12-22 16:41 before any result

Same cleaning and same check as subject 1 raw EEG (0.3-8 Hz, alpha 0.1, decoder lag +1.6 s, episodes 19-20 not read).

Decision rule
- Control valid: season 9 pooled z at 1.2-2.0 s above 5, and the right video first of 28 in at least 6 of 8 episodes.
- Season 7 works: pooled z at 1.2-2.0 s above 5 with the season 9 decoder. Below 3: does not work. Between: undecided.
- Known in advance: S09E02 has videoStartTime 4.49 s, so its peak should fall near +4.3 s, outside the window.

If season 7 works in subject 2: compare subject 1 and 2 on markers, durations, videoStartTime, channel order and signal quality.

If season 7 fails while season 9 works, only these, in this order:
1. H1, clips and audio of season 7 are out of step with each other: compare cuts in the video with silences or level jumps in the audio.
2. H2, season 7 audio clips are not consecutive or not in order: level continuity across clip borders, season 7 against season 9.
3. H3, common shift: subjects 1 and 2 share the same non-zero lag in season 7. Correlate the per-episode curves of the two subjects.

## Update 17:09, after the first run, before the second H1 test
- Subject 2: control valid (pooled z 7.4, 6 of 8 first), season 7 fails (z 1.9).
- H2: no repeated or missing sound at clip borders, season 7 like the others. H1 with frame change against spectral change: not informative, season 9 has no peak.
- H3: S07E07 has a shared lag, +3.02 s in both subjects (z 5.6, noise maximum 5.0). The other season 7 episodes have none.
- H1 again with a sharper cue: atom animations between scenes, which come with a jingle. Control: season 9 must give a constant lag.
  Prediction if the audio clips are shifted: in S07E07 the sound comes about 1.3 s before the picture (3.0 minus the usual 1.7 s).

## Update 17:12, before the last test
- H1 with the atom jingles: not conclusive. Season 9 episodes scatter by 0.7 s or more and the halves of an episode disagree.
  S07E07 gives -1.12 s (predicted -1.3 s), but S09E01 gives -1.00 s.
- H4, last test: a linear drift shared by both subjects hides season 7. 13 drifts (-3 to +3 s per episode) x 101 offsets
  (-2 to +8 s). Noise = the same search with the videos of other episodes. An episode counts if it beats the 99th percentile.
  Also: S07E07 lag in the two halves of the episode. Then stop.

## Outcome, 17:18
- Subject 2: control valid, season 7 fails. The problem is not specific to subject 1.
- H4: above the 99th percentile of the noise (4.7) only S07E07 (z 6.1, +2.7 s, drift +0.5 s) and S07E08 (z 5.1, +4.5 s, drift +1.0 s, weak).
  S07E07 holds in both halves (+2.84 and +3.08 s). The other 8 season 7 episodes stay unexplained.
- videoStartTime is not always the true start: S09E02 of subject 2 says 4.49 s, the EEG says about 1.6 s.
