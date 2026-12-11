import math

import torch
from torch import nn


class EmbeddingLayer(nn.Module):
    def __init__(self, code_count, dim):
        super().__init__()
        self.c_embeddings = nn.Embedding(code_count, dim)
        self.n_embeddings = nn.Embedding(code_count, dim)
        self.u_embeddings = nn.Embedding(code_count, dim)

    def forward(self):
        return self.c_embeddings, self.n_embeddings, self.u_embeddings


class SingleHeadAttentionLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dense_q = nn.Linear(dim, dim)
        self.dense_k = nn.Linear(dim, dim)
        self.dense_v = nn.Linear(dim, dim)
        self.scale = math.sqrt(dim)

    def forward(self, q, k, v):
        query = self.dense_q(q)
        key = self.dense_k(k)
        value = self.dense_v(v)
        weights = torch.softmax(query @ key.T / self.scale, dim=-1)
        return (weights.unsqueeze(-1) * value).sum(dim=-2)


class TransitionLayer_sum(nn.Module):
    def __init__(self, code_count, dim):
        super().__init__()
        self.gru = nn.GRUCell(dim, dim)
        self.single_head_attention = SingleHeadAttentionLayer(dim)
        self.code_count = code_count
        self.dim = dim

    def forward(self, visit, core, roles, neighbor, unrelated, previous):
        persistent, emerging, new = (
            torch.where(roles[:, column])[0] for column in range(3)
        )
        state = core.weight.new_zeros(self.code_count, self.dim)
        output = core.weight.new_zeros(self.dim)
        if visit > 0 and persistent.numel():
            hidden = previous[persistent] if previous is not None else None
            state[persistent] = self.gru(core(persistent), hidden)
            output = output + state[persistent].sum(dim=0)
        if emerging.numel() or new.numel():
            query = torch.cat((neighbor(emerging), unrelated(new)))
            values = torch.cat((core(emerging), core(new)))
            updated = self.single_head_attention(query, query, values).tanh()
            state[emerging] = updated[: emerging.numel()]
            state[new] = updated[emerging.numel() :]
            output = output + updated.sum(dim=0)
        return output, state


class FALayer(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        # The main encoder uses a constant edge gate. Retain the original
        # projection parameters in the checkpoint layout.
        self.gate = nn.Linear(2 * dim, 1)
        self.weight = nn.Linear(dim, dim, bias=False)
        nn.init.xavier_normal_(self.gate.weight, gain=1.414)

    def forward(self, features, source, target, edge_norm):
        features = self.weight(features)
        messages = features[source] * self.dropout(edge_norm).unsqueeze(1)
        return torch.zeros_like(features).index_add(0, target, messages)
