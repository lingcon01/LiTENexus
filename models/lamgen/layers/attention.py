from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention


class CustomCrossAttention(nn.Module):
    def __init__(self, d_model_q, d_model_kv, d_k, num_heads, dropout=0.15):
        super(CustomCrossAttention, self).__init__()
        self.num_heads = num_heads
        assert d_k % num_heads == 0
        self.head_dim = d_k // num_heads

        self.d_k = d_k
        self.query_proj = nn.Linear(d_model_q, d_k)
        self.key_proj = nn.Linear(d_model_kv, d_k)
        self.value_proj = nn.Linear(d_model_kv, d_k)
        self.out_proj = nn.Linear(d_k, d_model_q)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)

    def forward(self, prot1, prot2, mask=None):
        batch_size = prot1.size()[0]
        Q_proj = self.query_proj(prot1)
        K_proj = self.key_proj(prot2)
        V_proj = self.value_proj(prot2)

        # Split the projected tensors into attention heads.
        Q_proj = Q_proj.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)  # [batch_size, num_heads, seq_len, head_dim]
        K_proj = K_proj.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)  # [batch_size, num_heads, seq_len, head_dim]
        V_proj = V_proj.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)  # [batch_size, num_heads, seq_len, head_dim]

        attention_scores = torch.matmul(Q_proj, K_proj.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention_weights = torch.softmax(attention_scores, dim=-1)

        # attention_weights = self.dropout(attention_weights)

        attention_output = torch.matmul(attention_weights, V_proj)
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_k)  # [batch_size, seq_len, embed_dim]
        output = self.out_proj(attention_output)

        return output, attention_scores


class CrossSelfAttention(GPT2Attention):
    def __init__(self, config, is_cross_attention=False, layer_idx=None):
        super().__init__(config, is_cross_attention, layer_idx)

    def _split_heads(self, tensor, num_heads, attn_head_size):
        new_shape = tensor.size()[:-1] + (num_heads, attn_head_size)
        tensor = tensor.view(new_shape)
        return tensor.permute(0, 2, 1, 3)

    def _merge_heads(self, tensor, num_heads, attn_head_size):
        tensor = tensor.permute(0, 2, 1, 3).contiguous()
        new_shape = tensor.size()[:-2] + (num_heads * attn_head_size,)
        return tensor.view(new_shape)

    def forward(
            self,
            hidden_states: Optional[Tuple[torch.FloatTensor]],
            layer_past: Optional[Tuple[torch.Tensor]] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            head_mask: Optional[torch.FloatTensor] = None,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            encoder_attention_mask: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = False,
            output_attentions: Optional[bool] = False,
    ) -> torch.Tensor:
        outputs = super().forward(
            hidden_states=hidden_states,
            layer_past=layer_past,
            attention_mask=attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )
        return outputs[0]
