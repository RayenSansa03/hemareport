"""Log-probability of each class name as the model's answer (for abstention).

The model answers "LABEL: <class>". For one image we score the 8 candidate
continuations "LABEL: <class>" by teacher forcing, in ONE batched forward pass,
and sum the log-probabilities of the tokens after "LABEL:". Multi-token class
names (immature_granulocyte) are handled because we sum over all their tokens.

torch is imported inside the functions so that importing src.eval stays cheap.
"""
from src.common import CLASSES


def tail_logprobs(logits, input_ids, n_tail: list) -> list:
    """Sum of log-probabilities of the last n_tail[i] tokens of each row.

    logits:    (B, n, V) logits of the LAST n positions only.
    input_ids: (B, T) left-padded, so every row ends at position T-1.
    n_tail:    number of class tokens at the end of each row; needs n >= max(n_tail) + 1.
    The token at position T-j is predicted by the logits of position T-j-1,
    which is index n-j-1 of the kept window.
    """
    import torch

    n = logits.shape[1]
    if n < max(n_tail) + 1:
        raise ValueError(f"Window of {n} positions is too short for {max(n_tail)} class tokens")
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    out = []
    for row, k in enumerate(n_tail):
        total = 0.0
        for j in range(1, k + 1):
            token = input_ids[row, -j]
            total += float(logprobs[row, n - j - 1, token])
        out.append(total)
    return out


def score_classes(model, tokenizer, image, prompt: str) -> dict:
    """{class: log-probability of 'LABEL: <class>' given the image and the prompt}.

    Same chat template and tokenizer call as notebooks 09/10 (Unsloth model,
    tokenizer(images=..., text=...)). Checked on a GPU in notebook 11: the
    argmax must match the generated class for at least 98 % of validation images.
    """
    import torch

    inner = getattr(tokenizer, "tokenizer", tokenizer)
    previous_side = inner.padding_side
    inner.padding_side = "left"  # keeps the class tokens at the end of every row
    try:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

        prefix = tokenizer(images=[image], text=[text + "LABEL:"], add_special_tokens=False,
                           return_tensors="pt")
        prefix_ids = prefix["input_ids"][0]
        full = tokenizer(images=[image] * len(CLASSES), text=[text + "LABEL: " + c for c in CLASSES],
                         add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
    finally:
        inner.padding_side = previous_side

    input_ids = full["input_ids"]
    lengths = full["attention_mask"].sum(dim=1).tolist()
    n_tail = [int(length) - len(prefix_ids) for length in lengths]
    if min(n_tail) < 1:
        raise RuntimeError("A class name produced no token after 'LABEL:'")
    for row, length in enumerate(lengths):  # the shared prefix must tokenise identically
        if not torch.equal(input_ids[row, -int(length):][: len(prefix_ids)].cpu(), prefix_ids.cpu()):
            raise RuntimeError("The 'LABEL:' prefix tokenises differently in the full text")

    window = max(n_tail) + 1
    with torch.inference_mode():
        try:
            logits = model(**full, logits_to_keep=window).logits
        except TypeError:  # model without logits_to_keep: keep only the end ourselves
            logits = model(**full).logits
    scores = tail_logprobs(logits[:, -window:, :], input_ids, n_tail)
    return dict(zip(CLASSES, scores))
