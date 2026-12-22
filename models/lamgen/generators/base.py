import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
from transformers.models.gpt2 import GPT2LMHeadModel

from ..layers.attention import CrossSelfAttention
from ..layers.feed_forward import FeedForwardNetwork, ResidualBlock


class LaMGenBase(nn.Module):
    """Shared parameter layout and target-conditioned decoder for LaMGen."""

    def __init__(self, decoder_config, config):
        super().__init__()
        self.mol_model = GPT2LMHeadModel(decoder_config)
        self.CrossSelfAttention = CrossSelfAttention(config=config)
        self.up_sample = nn.Linear(2560, config.n_embd)
        self.dropout = nn.Dropout(0.1)
        self.protein_adapter_ffn = ResidualBlock(
            layer=FeedForwardNetwork(
                config.n_embd,
                config.n_embd // 2,  # NOTE: bottleneck FFN is important
                activation_dropout=0.1
            ),
            layer_norm=nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon),
            dropout=0.1,
        )
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)

        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def _decode(self, x, *proteins):
        molecule = self.mol_model(x, output_hidden_states=True).hidden_states[-1]
        combined = molecule
        # Every target attends to the same molecular prefix, independently.
        for protein in proteins:
            projected = self.ln_1(self.up_sample(protein))
            sequence = self.ln_2(torch.cat((projected, molecule), dim=1))
            update = self.dropout(self.CrossSelfAttention(sequence))
            combined = combined + update[:, protein.size(1):]

        adapted = self.protein_adapter_ffn(combined)
        return CausalLMOutputWithCrossAttentions(logits=self.lm_head(self.ln_f(adapted)))
