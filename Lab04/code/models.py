"""GRU and explicit encoder-decoder Transformer with shared generation interfaces."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from config import DEPTH, DIM, DROPOUT, FF, HEADS, HIDDEN, PAD, RUNS, VOCAB


class Translator(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = nn.Embedding(VOCAB, DIM, padding_idx=PAD)
        self.target = nn.Embedding(VOCAB, DIM, padding_idx=PAD)
        self.bias = nn.Parameter(torch.zeros(VOCAB))
        self.drop = nn.Dropout(DROPOUT)
        for emb in (self.source, self.target):
            nn.init.normal_(emb.weight, std=DIM ** -.5)
            with torch.no_grad():
                emb.weight[PAD].zero_()

    def project(self, features):
        return F.linear(features, self.target.weight, self.bias)

    def forward(self, source, previous):
        encoded = self.encode(source)
        features, _, _ = self.decode(previous, encoded)
        return self.project(features)


def reverse_valid(values, lengths):
    time = torch.arange(values.size(1), device=values.device)[None, :]
    indices = torch.where(time < lengths[:, None], lengths[:, None] - 1 - time, time)
    return values.gather(1, indices[:, :, None].expand_as(values))


class Recurrent(Translator):
    def __init__(self, architecture):
        super().__init__()
        self.attend = architecture != 'fixed'
        bidirectional = architecture == 'bidirectional'
        width = HIDDEN // 2 if bidirectional else HIDDEN
        self.encoder = nn.GRU(DIM, width, batch_first=True)
        self.backward_encoder = nn.GRU(DIM, width, batch_first=True) if bidirectional else None
        self.decoder = nn.GRU(DIM, HIDDEN, batch_first=True)
        self.key = nn.Linear(HIDDEN, HIDDEN, bias=False) if self.attend else None
        self.readout = nn.Linear(HIDDEN * (2 if self.attend else 1), DIM)

    def encode(self, source):
        mask = source.ne(PAD)
        lengths = mask.sum(1)
        embedded = self.drop(self.source(source))
        memory, _ = self.encoder(embedded)
        final = memory[torch.arange(source.size(0)), lengths - 1]
        if self.backward_encoder is not None:
            reverse, _ = self.backward_encoder(reverse_valid(embedded, lengths))
            reverse = reverse_valid(reverse, lengths)
            final = torch.cat((final, reverse[:, 0]), dim=-1)
            memory = torch.cat((memory, reverse), dim=-1)
        keys = self.key(memory) if self.attend else memory
        return memory, mask, final, keys

    def decode(self, tokens, encoded, state=None):
        memory, mask, initial, keys = encoded
        hidden = initial if state is None else state
        out, hidden = self.decoder(self.drop(self.target(tokens)), hidden.unsqueeze(0).contiguous())
        weights = None
        if self.attend:
            scores = out.bmm(keys.transpose(1, 2)).masked_fill(~mask[:, None], -torch.inf)
            weights = scores.softmax(-1)
            out = torch.cat((out, weights.bmm(memory)), -1)
        return self.drop(torch.tanh(self.readout(out))), hidden.squeeze(0), weights

    def step(self, prefix, encoded, state):
        features, state, weights = self.decode(prefix[:, -1:], encoded, state)
        return self.project(features[:, -1]), state, weights


class MultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.out = [nn.Linear(DIM, DIM) for _ in range(4)]
        self.drop = nn.Dropout(DROPOUT)

    def heads(self, x):
        return x.reshape(x.size(0), x.size(1), HEADS, DIM // HEADS).transpose(1, 2)

    def forward(self, query, memory, allowed):
        q, k, v = self.heads(self.q(query)), self.heads(self.k(memory)), self.heads(self.v(memory))
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(DIM // HEADS)
        weights = logits.masked_fill(~allowed, -torch.inf).softmax(-1)
        mixed = torch.matmul(self.drop(weights), v).transpose(1, 2).reshape_as(query)
        return self.out(mixed), weights


class Block(nn.Module):
    def __init__(self, decoder, pre):
        super().__init__()
        self.pre = pre
        self.self_attention = MultiHead()
        self.cross_attention = MultiHead() if decoder else None
        self.ff = nn.Sequential(nn.Linear(DIM, FF), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(FF, DIM))
        self.norms = nn.ModuleList(nn.LayerNorm(DIM) for _ in range(3 if decoder else 2))
        self.drop = nn.Dropout(DROPOUT)

    def before(self, x, norm):
        return norm(x) if self.pre else x

    def after(self, x, update, norm):
        x = x + self.drop(update)
        return x if self.pre else norm(x)

    def forward(self, x, allowed, memory=None, src_allowed=None):
        query = self.before(x, self.norms[0])
        update, _ = self.self_attention(query, query, allowed)
        x = self.after(x, update, self.norms[0])
        alignment = None
        if self.cross_attention is not None:
            query = self.before(x, self.norms[1])
            update, alignment = self.cross_attention(query, memory, src_allowed)
            x = self.after(x, update, self.norms[1])
        norm = self.norms[-1]
        x = self.after(x, self.ff(self.before(x, norm)), norm)
        return x, alignment


class Transformer(Translator):
    def __init__(self, pre):
        super().__init__()
        position = torch.arange(512)[:, None]
        frequencies = torch.exp(torch.arange(0, DIM, 2) * (-math.log(10000.) / DIM))
        encoding = torch.zeros(512, DIM)
        encoding[:, 0::2] = (position * frequencies).sin()
        encoding[:, 1::2] = (position * frequencies).cos()
        self.register_buffer('position', encoding, persistent=False)
        self.enc = nn.ModuleList(Block(False, pre) for _ in range(DEPTH))
        self.dec = nn.ModuleList(Block(True, pre) for _ in range(DEPTH))
        self.enc_norm = nn.LayerNorm(DIM) if pre else nn.Identity()
        self.dec_norm = nn.LayerNorm(DIM) if pre else nn.Identity()

    def embed(self, x, embedding):
        return self.drop(embedding(x) * math.sqrt(DIM) + self.position[:x.size(1)])

    def encode(self, source):
        allowed = source.ne(PAD)[:, None, None, :]
        x = self.embed(source, self.source)
        for block in self.enc:
            x, _ = block(x, allowed)
        return self.enc_norm(x), allowed

    def decode(self, tokens, encoded):
        memory, src_allowed = encoded
        x = self.embed(tokens, self.target)
        causal = torch.ones(tokens.size(1), tokens.size(1), dtype=torch.bool, device=tokens.device).tril()
        allowed = tokens.ne(PAD)[:, None, None, :] & causal
        for block in self.dec:
            x, weights = block(x, allowed, memory, src_allowed)
        return self.dec_norm(x), None, weights.mean(1)

    def step(self, prefix, encoded, state):
        features, _, weights = self.decode(prefix, encoded)
        return self.project(features[:, -1]), None, weights[:, -1:]


def model_for(key):
    architecture, _ = RUNS[key]
    return Transformer(architecture == 'pre') if key.startswith('T') else Recurrent(architecture)
