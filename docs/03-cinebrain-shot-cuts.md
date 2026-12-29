# 3. Does the EEG answer to the cuts of the film?

*22 and 23 December 2026, subjects 1, 2 and 6*

**In short. The main result is negative.** We looked for a response of the visual areas that repeats at every cut of the film, and we did not find it (p 0.61, both in subjects 1 and 2 together and in subject 6). A second analysis, first found by exploring and then confirmed in a new subject with a rule fixed before, sees something, but it is minuscule (correlation 0.013) and eye movements can explain it.

> These tests used the raw EEG recordings of CineBrain as they were on 22 December 2026. See [page 1](01-cinebrain-data-check.md) for the correction that the authors published the day after.

## The question

When the picture changes suddenly, the EEG at the back of the head normally shows a response after about 0.1 seconds. Is this response visible in CineBrain, at the cuts between two shots?

## Why it matters

Our encoder had failed on the same data (see [page 2](02-cinebrain-encoder.md)). A response to a sudden change of the picture is one of the strongest visual signals in the EEG. If it is not there, it is not surprising that finer information is not found.

## The data

The raw EEG of episodes 1 to 8 of Season 9 for subjects 1, 2 and 6, cleaned by us, with 2618 cuts found automatically in the video. The EEG was recorded inside an MRI scanner. The scanner creates large artefacts, and the heartbeat creates another one, because the electrodes move slightly in the magnetic field. Part of this second artefact is still in the data after cleaning.

## The method

**Main measure.** Six electrodes over the visual areas, from 50 to 350 milliseconds after a cut. We average the EEG after all the cuts of some episodes and compare the shape with the average from the other episodes. If the brain answers in the same way each time, the shapes agree. To know what luck gives, we move all the cuts together by a random time and repeat.

**Second analysis.** A linear model tries to predict from the electrodes on the back half of the head where the cuts are. It was one of several analyses made after the main result, so in subjects 1 and 2 it is exploratory. Then we wrote down one single version and one rule, and we applied them to subject 6.

## The results

| Measure | Subjects 1 and 2 | Subject 6 |
|---|---|---|
| Main: response that repeats across episodes | p 0.61 (0.36 and 0.76 separately) | p 0.61 |
| Second: model on the back of the head, correlation with the true cuts | 0.0124, p 0.0009 (exploratory) | 0.0134, p 0.0019 (rule fixed before) |

By the rule that we had fixed, the second result is confirmed. A correlation of 0.013 means that the cuts explain about 0.02 % of the variation of the model's output.

## Controls

- **Sensitivity.** We added artificial responses to the real EEG. With exact times we would have seen a response of about 0.5 microvolts in 80 % of the cases, and with realistic errors in the times about 1 microvolt for a slow response. A fast response with an error of 0.1 seconds in the start of the film would not have been seen at the sizes we tried.
- **Positive control.** The loudness of the sound can be read from the same electrodes of subject 6 (correlation 0.029, p 0.0009), so the recording is usable.
- A test that does not depend on the start time of the film, which compares quarters of the same episode, is negative in subject 6 (p 0.60).

## What this does not show

- It does not show that the visual areas do not respond. A response that changes from one cut to the next, or that is smaller than our limits, would not be seen.
- The small confirmed effect does not prove that the model reads visual activity. People move their eyes after a cut, and eye movements produce electrical signals.

## Mistakes and corrections

In the results of the first analysis there is one entry about the sound on the front electrodes that is not a number, because of an error in the computation. It is not valid, and we do not use it.

## Code and rerun

- Protocol: part 1 of [`notes/replication_protocol_2026-12-22.md`](../notes/replication_protocol_2026-12-22.md). The plan of the first analysis is in [`scripts/cut_plan.py`](../scripts/cut_plan.py).
- Code: `find_cuts.py`, `raw_clean200.py`, `cut_response.py` to `cut_response4.py` and `cut_replication.py` in [`scripts/`](../scripts).
- Jobs: `raw200`, `cut_response` to `cut_response4`, `cut_replication_s06` in [`jobs/`](../jobs).
- The result files are on our server and are not in this repository.
