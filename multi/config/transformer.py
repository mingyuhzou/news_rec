"""Select the recommendation architecture for run.sh and train-transformer."""

ARCHITECTURE = "decoder"  # "t5" or "decoder"

ENTRYPOINTS = {
    "t5": "rec/transformer/GR_T5.py",
    "decoder": "rec/transformer/GR_Decoder.py",
}


def architecture():
    if ARCHITECTURE not in ENTRYPOINTS:
        raise ValueError("ARCHITECTURE 必须是 't5' 或 'decoder'")
    return ARCHITECTURE
