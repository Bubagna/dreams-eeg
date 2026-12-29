"""Audio check of check_raw_audio.py on season 9 only (raw EEG of one subject, episodes S09E01-08). SUBJ comes from the environment."""
src = open("scripts/check_raw_audio.py").read()
old = "S7, S9 = list(range(10)), list(range(10, N_TRAIN_EP))"
assert src.count(old) == 1
src = src.replace(old, "S7, S9 = [], list(range(10, N_TRAIN_EP))").split("shifts = np.arange(-500")[0]
old = ', ("season 7, season 9 decoder", S7)'
assert src.count(old) == 1
exec(src.replace(old, ", "))
