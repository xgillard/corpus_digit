"""
Un test rapide pour montrer comment utiliser mon adapter qlora.

C'est ce qui donne actuellement les meilleurs résultats
(mieux que la quantisation gguf)
"""

from unsloth import (
    FastLanguageModel,
)
from contextlib import (
    contextmanager,
)
import os
from typing import (
    cast,
)
from torch import (
    cuda,
    Tensor,
)
from transformers import (
    AutoTokenizer,
    GenerationMixin,
    logging as hf_logging,
    TextStreamer,
)
from unsloth.tokenizer_utils import PreTrainedTokenizerFast

hf_logging.set_verbosity_error()

_DEVICE = "cuda" if cuda.is_available() else "cpu"


@contextmanager
def silence():
    """cache tout le brol imprimé par unsloth au début."""

    old_out = os.dup(1)
    old_err = os.dup(2)
    devnull = os.open(os.devnull, os.O_RDWR)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(old_out, 1)
        os.dup2(old_err, 2)
        os.close(devnull)
        os.close(old_out)
        os.close(old_err)


def to_template(tok: AutoTokenizer, convers: list[dict[str, str]]) -> Tensor:
    """Encode la conversation suivant le chat template"""

    encoded: Tensor = tok.apply_chat_template(  # type: ignore
        convers,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    return encoded.to(_DEVICE)


def respond(
    mdl: GenerationMixin,
    tok: PreTrainedTokenizerFast,
    convers: list[dict[str, str]],
) -> str:
    """Répond à la derniere requete sur la conversation qui est donnée."""

    strm = TextStreamer(cast(AutoTokenizer, tok), skip_prompt=True)
    input_ids = to_template(cast(AutoTokenizer, tok), convers)

    output = mdl.generate(
        input_ids=input_ids,
        streamer=strm,
        use_cache=True,
        do_sample=False,  # greedy
        # temperature=0.7,  # pas *toujours* la meme reponse
        min_p=0.1,
    )
    rsp = tok.batch_decode(output)
    inpt = tok.batch_decode(input_ids)

    return rsp[0][len(inpt) :]


if __name__ == "__main__":
    question = """Comment on fait pour retrouver l'acte de naissance de mamy nicole qui est née à oultremont pendant la 2e guerre napoléonienne ? Je pige rien à votre nouveau brol agatha là."""

    with silence():
        m, t = FastLanguageModel.from_pretrained("xaviergillard/digita")
        m = FastLanguageModel.for_inference(m)

    _ = respond(m, t, [{"role": "user", "content": question}])
