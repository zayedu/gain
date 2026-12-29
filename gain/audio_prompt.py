import base64
from io import BytesIO

import soundfile as sf

from .analysis import resample
from .inkling import SMALL, messages
from .policy import observation


def audio_messages(s, options, mode, model):
    if model != SMALL:
        raise ValueError("Native audio requires thinkingmachines/Inkling-Small")
    from tml_renderers import chat

    obs = observation(s, options)
    if mode == "audio":
        obs = {k: obs[k] for k in ("vibe", "position", "history", "remaining_seconds", "actions")}
    conversation = messages(obs)
    author = chat.Author(chat.AuthorKind.User)
    cues = dict.fromkeys(
        (t, i)
        for a in options
        for t, i in ((s.current.id, a.outgoing_bar), (a.track_id, a.incoming_bar))
    )
    for identity, bar in cues:
        track = s.tracks[identity]
        audio, sr = sf.read(
            track.path,
            start=round(track.time(bar) * track.sample_rate),
            frames=3 * track.sample_rate,
            dtype="float32",
            always_2d=True,
        )
        mono = resample(audio.mean(1), sr, 16000)
        out = BytesIO()
        sf.write(out, mono, 16000, format="WAV", subtype="PCM_16")
        uri = "data:audio/wav;base64," + base64.b64encode(out.getvalue()).decode("ascii")
        pointer = chat.AudioPointer(
            location=uri, format=chat.AudioFormat.Wav, num_frames=len(mono), sample_rate=16000
        )
        conversation.extend(
            [
                chat.Message(content=chat.Text(f"{identity} bar {bar}"), author=author),
                chat.Message(content=pointer, author=author),
            ]
        )
    return conversation
