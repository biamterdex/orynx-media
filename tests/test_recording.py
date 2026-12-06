import numpy as np

from render import recording as rec

SR = 24000


def tone(seconds, freq=220.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype("float32")


def silence(seconds):
    return np.zeros(int(seconds * SR), dtype="float32")


def test_split_cuts_at_the_pauses_between_lines():
    lines = [tone(3.0), tone(5.0), tone(4.0), tone(2.0)]
    audio = np.concatenate([silence(0.5), lines[0], silence(0.6), lines[1], silence(0.15), silence(0.0),
                            lines[2], silence(0.7), lines[3], silence(0.4)])
    # a breath (0.15 s) inside isn't a cut; the texts' lengths roughly match the lines
    audio = np.concatenate([audio[: int(4.1 * SR)], silence(0.3), audio[int(4.1 * SR):]])  # a short pause mid-line 2
    texts = ["ا" * 30, "ب" * 50, "ج" * 40, "د" * 20]
    pieces = rec.split(audio, SR, texts)
    assert len(pieces) == 4
    durations = [len(p) / SR for p in pieces]
    assert abs(durations[0] - 3.0) < 0.3 and abs(durations[3] - 2.0) < 0.3
    assert abs(sum(durations) - 14.3) < 1.0


def test_split_without_pauses_falls_back_to_text_lengths():
    pieces = rec.split(tone(10.0), SR, ["ا" * 10, "ب" * 30])
    a, b = (len(p) / SR for p in pieces)
    assert abs(a - 2.5) < 0.2 and abs(b - 7.5) < 0.2  # 1:3 by text length
