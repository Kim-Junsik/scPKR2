"""The drug encoder (model.drug_encoder) and the drug pair interaction
(model.drug_interaction), for perturbations that are drugs (ComboSciPlex, Table 3).

    f_a    Morgan fingerprint bits of drug a (assets/drugs/fingerprints_<kind>.npz,
           written by scripts/drug_similarity.py; scDFM's setting is morgan_r4_1024,
           radius 4 and 1,024 bits)
    z_a    = MLP(f_a)                                    [drug_dim]
    c_a    = c_bar + M_d z_a + delta_a                   (models/operator.py; M_d at ZERO)

  and, for a combination S of two or more drugs, attention over its members:

    q_a, k_a, v_a = W_q z_a, W_k z_a, W_v z_a
    alpha_ab      = softmax over b in S of q_a . k_b / sqrt(d)
    h_a(S)        = sum_b alpha_ab v_b - v_a = sum_{b != a} alpha_ab (v_b - v_a)
    B_S          += U diag(M_x sum_a h_a(S)) V           (M_x at ZERO)

  h_a({a}) = 0, so a single drug is never changed by the interaction, and with M_d and
  M_x at zero the model starts as the model without either, exactly.

WHY THE ENCODER. Table 3's MSE and Pearson delta are lost on two conditions:
Alvespimycin alone and SRT2104 + Alvespimycin (predicted changes at cosine 0.26 and
0.16 with the real ones). Alvespimycin is never trained alone. Its two training
conditions are Alvespimycin + Pirarubicin, which looks like Alvespimycin, and
Panobinostat + Alvespimycin, which looks like Panobinostat alone, so a free per-drug
table learns a weak Alvespimycin. Tanespimycin is the same drug class (both HSP90
inhibitors, geldanamycin analogues) at Tanimoto 0.82, and it is trained beside
Givinostat, whose own single is trained, so its effect is identifiable. Nothing in the
table links the two. Likewise Dacinostat (a test single) is nearest to Panobinostat at
0.34, and SRT1720 (in a test combination) to SRT2104 at 0.43. scDFM encodes every drug
by exactly these fingerprints. Here the fingerprint feeds the same shared-mode
coefficients the knowledge and co-expression encoders feed, and perturbation dropout
switches delta_a off so that the fingerprint path has to predict on its own.

WHY THE INTERACTION. A plain sum says a combination does what both members do.
ComboSciPlex often does what one member does: Panobinostat + Alvespimycin is
Panobinostat alone. That is a property of the PAIR. The dominance gate
(model.generator_dominance) learned one number per drug, which nothing ties to an
unseen pair and which inflated drugs never measured alone (validation, 2026-12-07). The
interaction reads the pair from the two drugs' structures instead, so what training
says about Panobinostat beside one partner carries to a structurally similar partner
it was never trained with. Attention over the members (rather than an MLP on the
concatenation) keeps it symmetric under exchange and defined for any number of drugs.

No parameter is indexed by a pair, so an unseen combination is expressible
(models/operator.py, the structural rule).
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn

KINDS = ("none", "morgan_r4_1024", "ecfp4_2048")
DRUG_DIR = os.path.join("assets", "drugs")


def load_fingerprints(kind: str, names: list[str],
                      directory: str = DRUG_DIR) -> np.ndarray:
    """[len(names), bits] float32, one row per perturbation in `names`' order.

    Every name must have a fingerprint: a gene perturbation, or a drug missing from the
    file, is refused rather than given a zero row that would read as "no structure".
    """
    if kind not in KINDS or kind == "none":
        raise ValueError(f"model.drug_encoder must be one of {' | '.join(KINDS[1:])}, "
                         f"got {kind!r}")
    path = os.path.join(directory, f"fingerprints_{kind}.npz")
    with np.load(path, allow_pickle=False) as archive:
        drugs = [str(n) for n in archive["drugs"]]
        bits = archive["bits"].astype(np.float32)
    row = {drug: i for i, drug in enumerate(drugs)}
    missing = [name for name in names if name not in row]
    if missing:
        raise ValueError(f"model.drug_encoder: no fingerprint for {missing[:5]} "
                         f"({len(missing)} of {len(names)} perturbations); it encodes "
                         f"drugs, and {path} holds {len(drugs)}")
    return bits[[row[name] for name in names]]


class DrugEncoder(nn.Module):
    """z_a = MLP(f_a), [dim] per drug. The fingerprints are a persistent buffer, so a
    scored run uses the bits it was trained with."""

    def __init__(self, fingerprints, dim: int = 64, hidden: int = 256):
        super().__init__()
        fingerprints = torch.as_tensor(np.asarray(fingerprints), dtype=torch.float32)
        if fingerprints.ndim != 2 or fingerprints.shape[0] < 1:
            raise ValueError(f"fingerprints must be [drugs, bits], got "
                             f"{tuple(fingerprints.shape)}")
        if dim < 1 or hidden < 1:
            raise ValueError(f"drug_dim and drug_hidden must be >= 1, got {dim}, {hidden}")
        self.register_buffer("fingerprints", fingerprints.clone(), persistent=True)
        self.dim = int(dim)
        self.net = nn.Sequential(nn.Linear(fingerprints.shape[1], hidden), nn.GELU(),
                                 nn.Linear(hidden, dim))

    @property
    def n_perturbations(self) -> int:
        return int(self.fingerprints.shape[0])

    def forward(self, pert: int) -> torch.Tensor:
        return self.net(self.fingerprints[pert])

    def embed(self, perturbations: list[int]) -> torch.Tensor:
        """[len(perturbations), dim]."""
        index = torch.as_tensor(perturbations, dtype=torch.long,
                                device=self.fingerprints.device)
        return self.net(self.fingerprints[index])

    def extra_repr(self) -> str:
        return (f"drugs={self.n_perturbations}, bits={self.fingerprints.shape[1]}, "
                f"dim={self.dim}")


class DrugInteraction(nn.Module):
    """e_S = M_x sum_a h_a(S), [shared_rank]: the shared-mode coefficients a combination
    adds to B_S. Zero for fewer than two drugs, and zero everywhere at the start."""

    def __init__(self, drug_dim: int, shared_rank: int, dim: int = 32):
        super().__init__()
        if shared_rank < 1:
            raise ValueError("model.drug_interaction adds shared-mode coefficients and "
                             "needs shared_rank > 0")
        if dim < 1:
            raise ValueError(f"drug_interaction_dim must be >= 1, got {dim}")
        self.dim = int(dim)
        self.query = nn.Linear(drug_dim, dim, bias=False)
        self.key = nn.Linear(drug_dim, dim, bias=False)
        self.value = nn.Linear(drug_dim, dim, bias=False)
        self.out = nn.Linear(dim, shared_rank, bias=False)
        nn.init.zeros_(self.out.weight)

    def members(self, z: torch.Tensor) -> torch.Tensor:
        """h_a(S) for every member, [n, dim]; z is the members' embeddings [n, drug_dim]."""
        q, k, v = self.query(z), self.key(z), self.value(z)
        alpha = torch.softmax(q @ k.T / math.sqrt(self.dim), dim=1)
        return alpha @ v - v

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.shape[0] < 2:
            return torch.zeros(self.out.out_features, device=z.device, dtype=z.dtype)
        return self.out(self.members(z).sum(dim=0))


def build_drug_encoder(config: dict, names: list[str]) -> tuple[DrugEncoder, dict]:
    """The encoder for `names` (data.perturbations, in order), and a summary to log."""
    cfg = config["model"]
    kind = str(cfg.get("drug_encoder", "none"))
    if int(cfg.get("latent_dim", 0)) > 0:
        raise ValueError("model.drug_encoder feeds the generators' shared modes; with "
                         "model.latent_dim it is not defined")
    bits = load_fingerprints(kind, list(names))
    encoder = DrugEncoder(bits, dim=int(cfg.get("drug_dim", 64)),
                          hidden=int(cfg.get("drug_hidden", 256)))
    # The nearest other drug by Tanimoto on these bits, so the log says what the
    # encoder can share between drugs.
    on = bits > 0.5
    inter = on.astype(np.float32) @ on.astype(np.float32).T
    count = on.sum(axis=1).astype(np.float32)
    union = count[:, None] + count[None, :] - inter
    tanimoto = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)
    np.fill_diagonal(tanimoto, -1.0)
    nearest = {names[i]: f"{names[int(j)]} {tanimoto[i, j]:.2f}"
               for i, j in enumerate(tanimoto.argmax(axis=1))} if len(names) > 1 else {}
    summary = {"kind": kind, "drugs": len(names), "bits": int(bits.shape[1]),
               "dim": encoder.dim, "hidden": int(cfg.get("drug_hidden", 256)),
               "interaction": bool(cfg.get("drug_interaction", False)),
               "interaction dim": int(cfg.get("drug_interaction_dim", 32)),
               "parameters": sum(p.numel() for p in encoder.parameters()),
               "nearest": nearest}
    return encoder, summary
