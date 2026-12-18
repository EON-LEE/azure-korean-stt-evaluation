from kstt.stream import chunks


def test_chunks_clip_then_silence():
    clip = bytes(640 * 3)  # 60 ms at 16 kHz PCM16
    parts, n_clip = chunks(clip, 16000)  # default: 1.5 s of silence
    assert n_clip == 3 and len(parts) == 3 + 75
    parts, n_clip = chunks(clip, 24000, 0.5)  # commit routes: 0.5 s of silence, then commit
    assert n_clip == 2 and len(parts) == 2 + 25 and set(parts[n_clip:]) == {bytes(960)}
