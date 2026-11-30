from dataclasses import dataclass, field
from typing import Optional, List
from transformers import TrainingArguments, Seq2SeqTrainingArguments

@dataclass
class SantaArguments:
    l_max_len: int = field(
        default=35,
        metadata={
            "help": "The max length of label"}
    )
    use_generate: bool = field(
        default=True,
        metadata={"help": "Whether to get generate loss"}
    )
    use_contrastive: bool = field(
        default=True,
        metadata={"help": "Whether to include the SDA in-batch contrastive loss. False = MEP-only pretraining "
                          "(needs --use_generate True); keep True for finetuning and every other run."}
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Divides the contrastive scores; use with --normalize True (cosine), e.g. 0.05"}
    )
    similarity: str = field(
        default="dot",
        metadata={"help": "'dot' (inner product; cosine with --normalize True) or 'poincare' (negative Poincare-ball "
                          "distance, after mapping reps into the ball; needs --normalize False). Saved in the checkpoint."}
    )
    poincare_scale: float = field(
        default=0.25,
        metadata={"help": "Reps are multiplied by this before the tanh map into the Poincare ball. Mean-pooled CodeT5 "
                          "reps have norm ~3-4, where tanh saturates (every point on the boundary); 0.25 maps them to "
                          "radius ~0.66-0.76. Saved in the checkpoint."}
    )
    # exp 14: HyperbolicCodeT5 (hyperbolic_t5.py). Only used when the backbone is not already a HypT5 checkpoint, whose
    # saved config keeps its own settings.
    hyperbolic: bool = field(
        default=False,
        metadata={"help": "Build the backbone as HypT5ForConditionalGeneration: attention scores, attention aggregation "
                          "and residual connections computed in a Poincare ball with learnable curvature. Loads plain "
                          "CodeT5 / T5 weights; at curvature 0 it is identical to T5."}
    )
    hyp_kappa_init: float = field(default=0.0, metadata={
        "help": "Initial dimensionless curvature kappa~ <= 0 of every sublayer (0 = flat = CodeT5; -1 puts a typical "
                "input 76% of the way to the ball's edge)."})
    hyp_kappa_learn: bool = field(default=True, metadata={"help": "Train kappa~ (False: fixed at hyp_kappa_init)."})
    hyp_kappa_lr_mult: float = field(default=10.0, metadata={
        "help": "kappa~ is stored divided by this, so Adam moves it this many times faster than the other weights."})
    hyp_attn_score: str = field(default="dist", metadata={
        "help": "'dist': attention logits from the ball's distance (law of cosines); 'dot': T5's q.k (only the "
                "aggregation and residuals are hyperbolic)."})
    hyp_parts: str = field(default="both", metadata={
        "help": "'both': encoder and decoder are hyperbolic; 'encoder': decoder stays T5."})
