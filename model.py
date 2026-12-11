import torch
from torch import nn
from torch.nn import functional as F

from layers import EmbeddingLayer, FALayer, TransitionLayer_sum


class Fagcn_main(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.ModuleList([FALayer(dim, dropout=0.5) for _ in range(2)])
        self.t0 = nn.Linear(dim, dim)
        self.t1 = nn.Linear(dim, dim)
        self.context_attn = nn.Linear(dim, dim)
        for projection in (self.t0, self.t1, self.context_attn):
            nn.init.xavier_normal_(projection.weight, gain=1.414)

    def forward(self, features, context, source, target, edge_norm):
        for layer in self.layers:
            messages = layer(features, source, target, edge_norm)
            attention = self.context_attn(context).tanh()
            features = (0.3 * features + attention * messages).relu()
        return features


class MolecularGraphNeuralNetwork_record(nn.Module):
    def __init__(self, atom_count, dim, fingerprints, edges, average_projection):
        super().__init__()
        self.embed_fingerprint = nn.Embedding(atom_count + 1, dim, padding_idx=atom_count)
        self.W_fingerprint = nn.ModuleList([nn.Linear(dim, dim) for _ in range(2)])
        self.encoder = Fagcn_main(dim)
        self.viewcat = nn.Linear(2 * dim, dim)
        self.fc_selector_ehr = nn.Linear(dim, dim)
        self.fc_selector_ddi = nn.Linear(dim, dim)

        source, target = edges
        degree = torch.bincount(target, minlength=fingerprints.numel())
        inverse_degree = degree.float().clamp_min(1).rsqrt()
        self.register_buffer("source", source, persistent=False)
        self.register_buffer("target", target, persistent=False)
        self.register_buffer("edge_norm", inverse_degree[source] * inverse_degree[target], persistent=False)
        self.register_buffer("fingerprints", fingerprints, persistent=False)
        self.register_buffer("avg_projection", average_projection, persistent=False)

    def forward(self, diag, proc, med_to_diag, med_to_proc, ehr, ddi):
        context = self.viewcat(torch.cat((med_to_diag @ diag, med_to_proc @ proc), dim=1))
        from_ehr = self.fc_selector_ehr(context).tanh() * (ehr @ context)
        from_ddi = self.fc_selector_ddi(context).tanh() * (ddi @ context)
        atom_context = (context + from_ehr - from_ddi).repeat_interleave(
            self.fingerprints.shape[1], dim=0
        )
        atoms = self.embed_fingerprint(self.fingerprints.flatten())
        atoms = self.encoder(atoms, atom_context, self.source, self.target, self.edge_norm)
        molecules = atoms.reshape(*self.fingerprints.shape, -1).sum(dim=1)
        return self.avg_projection @ molecules


class CAREMed(nn.Module):
    def __init__(self, encoder, vocab_size, dim, ddi, ehr, med_to_diag, med_to_proc, ffn_multiple):
        super().__init__()
        self.embedding_layer_d = EmbeddingLayer(vocab_size[0], dim)
        self.transition_layer_d = TransitionLayer_sum(vocab_size[0], dim)
        self.embedding_layer_p = EmbeddingLayer(vocab_size[1], dim)
        self.transition_layer_p = TransitionLayer_sum(vocab_size[1], dim)
        self.embedding_layer_m = EmbeddingLayer(vocab_size[2], dim)
        self.transition_layer_m = TransitionLayer_sum(vocab_size[2], dim)

        self.query = nn.Sequential(
            nn.Linear(6 * dim, 6 * ffn_multiple * dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(6 * ffn_multiple * dim, vocab_size[2]),
        )
        self.molecular_network = encoder
        self.inter = nn.Parameter(torch.zeros(1))
        self.register_buffer("tensor_ddi_adj", ddi, persistent=False)
        self.register_buffer("ehr_adj", ehr, persistent=False)
        self.register_buffer("med2diag", med_to_diag, persistent=False)
        self.register_buffer("med2pro", med_to_proc, persistent=False)

    @staticmethod
    def encode_view(roles, lengths, embeddings, transition, start=0):
        core, neighbor, unrelated = embeddings
        outputs = []
        for patient_roles, length in zip(roles, lengths):
            state = None
            output = core.weight.new_zeros(transition.dim)
            for visit in range(start, length):
                output, state = transition(visit, core, patient_roles[visit], neighbor, unrelated, state)
            outputs.append(output)
        return torch.stack(outputs)

    def forward(self, roles, lengths):
        diag = self.embedding_layer_d()
        proc = self.embedding_layer_p()
        med = self.embedding_layer_m()
        patients = torch.cat(
            (
                self.encode_view(roles[0], lengths, diag, self.transition_layer_d),
                self.encode_view(roles[1], lengths, proc, self.transition_layer_p),
                self.encode_view(roles[2], lengths, med, self.transition_layer_m, start=1),
            ),
            dim=1,
        )

        diag_context = torch.cat([embedding.weight.detach() for embedding in diag], dim=1)
        proc_context = torch.cat([embedding.weight.detach() for embedding in proc], dim=1)
        medications = F.normalize(
            self.molecular_network(
                diag_context, proc_context, self.med2diag, self.med2pro,
                self.ehr_adj, self.tensor_ddi_adj,
            ),
            dim=1,
        )
        drug_context = (patients @ medications.T).sigmoid() @ medications
        logits = self.query(torch.cat((patients, drug_context), dim=1))
        probability = logits.sigmoid()
        pair_probability = probability.unsqueeze(2) * probability.unsqueeze(1)
        ddi_loss = 0.0005 * (pair_probability * self.tensor_ddi_adj).sum()
        return logits, ddi_loss
