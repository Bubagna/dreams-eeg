# 3. Does the EEG answer to the cuts of the film?

*22 and 23 December 2026, subjects 1, 2 and 6; corrected on 30 December 2026 and 1 January 2027*

**In short. This test is not valid, because of a mistake of ours: the times of the cuts were wrong.** We looked for a response of the visual areas that repeats at every cut of the film, and we did not find it. But we had taken the times of the cuts from the video clips, and the clips follow a different clock from the EEG ([page 1](01-cinebrain-data-check.md)). We had checked the times only with the sound. **The numbers below stay here as a record. They are not evidence that the response is missing.**

**We have repeated the test with the right times ([page 11](11-cinebrain-right-clock.md)), and the EEG does follow the cuts**: p 0.0001 for the response that repeats, in two people of three.

A second analysis on this page had found a minuscule effect, and a new person had confirmed it with a rule fixed before (correlation 0.013). **It came mostly from an error in our code**, explained in the last section.

> **What was wrong.** A cut in clip number `i` was placed about `0.0377 × i` seconds too late. The error is 0.1 seconds after the first 10 seconds or so of the film, 1 second after less than 2 minutes, and about 10 seconds at the end of the episode. The response that we looked for lasts 0.3 seconds. So the times were good enough only for the very first cuts of each episode. The test with the right times is on [page 11](11-cinebrain-right-clock.md).

## The question

When the picture changes suddenly, the EEG at the back of the head normally shows a response after about 0.1 seconds. Is this response visible in CineBrain, at the cuts between two shots? **Because of the wrong times, this page does not answer.**

## Why it matters

Our encoder had failed on the same data (see [page 2](02-cinebrain-encoder.md)). A response to a sudden change of the picture is one of the strongest visual signals in the EEG. We thought that, if it was not there, it was not surprising that finer information was not found. In fact the two tests failed with the same wrong clock, so the second one could not support the first.

## The data

The raw EEG of episodes 1 to 8 of Season 9 for subjects 1, 2 and 6, cleaned by us, with 2618 cuts found automatically in the video. The EEG was recorded inside an MRI scanner. The scanner creates large artefacts, and the heartbeat creates another one, because the electrodes move slightly in the magnetic field. Part of this second artefact is still in the data after cleaning.

## The method

**Main measure.** Six electrodes over the visual areas, from 50 to 350 milliseconds after a cut. We average the EEG after all the cuts of some episodes and compare the shape with the average from the other episodes. If the brain answers in the same way each time, the shapes agree. To know what luck gives, we move all the cuts together by a random time and repeat.

**Second analysis.** A linear model tries to predict from the electrodes on the back half of the head where the cuts are. It was one of several analyses made after the main result, so in subjects 1 and 2 it is exploratory. Then we wrote down one single version and one rule, and we applied them to subject 6.

## The results (not valid as a test of the cuts)

| Measure | Subjects 1 and 2 | Subject 6 |
|---|---|---|
| Main: response that repeats across episodes | p 0.61 (0.36 and 0.76 separately) | p 0.61 |
| Second: model on the back of the head, correlation with the times of the cuts that we used | 0.0124, p 0.0009 (exploratory) | 0.0134, p 0.0019 (rule fixed before) |

A correlation of 0.013 means that the times that we used explain about 0.02 % of the variation of the model's output.

**What the second result means now.** By the rule that we had fixed it was confirmed, and it is still true that a very small correlation appeared in subjects 1 and 2 and again in subject 6. But the rule was about "the cuts", and the times were not the times of the cuts, except in the first moments of each episode. A brain response to a cut, or an eye movement after a cut, would have to follow the real cut. So neither is a good explanation of the number. Later we found that most of it came from an error in our code (see the last section). We do not count it as a result.

## Controls

- **Sensitivity (no longer valid).** We added artificial responses to the real EEG, at the same wrong times that we used in the test. So this control could not see the error, and it made the test look more sensitive than it was. It had said that with exact times we would have seen a response of about 0.5 microvolts in 80 % of the cases, and with realistic errors in the times about 1 microvolt for a slow response. A fast response with an error of 0.1 seconds in the start of the film would not have been seen at the sizes we tried. The real error in the times was up to 100 times larger.
- **Positive control (still valid).** The loudness of the sound can be read from the same electrodes of subject 6 (correlation 0.029, p 0.0009), so the recording is usable. The sound was aligned correctly. But this control tested the clock of the sound, and not the clock of the pictures.
- Another test divides the cuts of the same episode in four groups and compares them. It is negative in subject 6 (p 0.60). It was made to resist an error in the start time of the film. It does not resist this error, which grows during the episode and is the same in the four groups, so it is not valid either.

## What this does not show

- It does not show that the visual areas do not respond to the cuts.
- The small effect does not show that the model reads visual activity or eye movements at the cuts.

## Mistakes and corrections

**The times of the cuts were wrong**, as explained at the beginning of this page. We found it on 30 December 2026. In the first version of this page we presented the main result as a valid negative and the second one as a confirmed small effect that eye movements could explain.

**The small effect was mostly an error in our code.** We found it on 31 December 2026. With the wrong times, 11 cuts fell after the end of the recordings. The code did not drop them: it placed them all on the last sample, as one large false event. Without them the correlation for the three people goes from 0.0127 to 0.0055 (p 0.02), and in subject 6 alone the p goes from 0.0019 to 0.057. So the confirmation in subject 6 does not hold. The code in `scripts/` is the one that gave the old numbers, and it has a warning now.

In the results of the first analysis there is one entry about the sound on the front electrodes that is not a number, because of an error in the computation. It is not valid, and we do not use it.

## Code and rerun

- Protocol: part 1 of [`notes/replication_protocol_2026-12-22.md`](../notes/replication_protocol_2026-12-22.md). The plan of the first analysis is in [`scripts/cut_plan.py`](../scripts/cut_plan.py).
- Code: `find_cuts.py`, `raw_clean200.py`, `cut_response.py` to `cut_response4.py` and `cut_replication.py` in [`scripts/`](../scripts).
- `find_cuts.py` writes the wrong times, and it now has a warning in the first line. The right formula is on [page 1](01-cinebrain-data-check.md).
- Jobs: `raw200`, `cut_response` to `cut_response4`, `cut_replication_s06` in [`jobs/`](../jobs).
- The result files are on our server and are not in this repository.
