# graphormer_LayerModify.py
import torch.nn as nn
from GP.modules_All.graphormer_graph_encoder import GraphormerGraphEncoder

def init_graphormer_params(module):
    """weight init"""
    def normal_(data):
        data.copy_(data.cpu().normal_(mean=0.0, std=0.02).to(data.device))
    if isinstance(module, nn.Linear):
        normal_(module.weight.data)
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        normal_(module.weight.data)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()

def _init_linear_identity(linear: nn.Linear):
    """Initialize nn.Linear with a near-identity (orthogonal-like) matrix.
        Rectangular matrices are also supported."""
    with torch.no_grad():
        linear.weight.zero_()
        n = min(linear.out_features, linear.in_features)
        linear.weight[:n, :n].copy_(torch.eye(n, device=linear.weight.device))
        if linear.bias is not None:
            linear.bias.zero_()

def _init_linear_constant(linear: nn.Linear, value: float = 0.0):
    with torch.no_grad():
        linear.weight.fill_(value)
        if linear.bias is not None:
            linear.bias.fill_(0.0)

def _make_activation(name: str) -> nn.Module:
    if name is None:
        return nn.Identity()
    name = str(name).lower()
    if name in ("none", "identity"):
        return nn.Identity()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "softplus":
        return nn.Softplus()
    if name == "softmax":
        # Normalize over the last dimension of the spectrum vector
        return nn.Softmax(dim=-1)
    raise ValueError(f"Unknown activation: {name}")

class GraphormerModel(nn.Module):
    """
    출력 헤드(마지막 레이어) 구성 가능 버전.
    config에서 제어할 키(예):

    # Common settings
    embedding_dim: int
    num_attention_heads: int
    mode: "cls_only" | "cls_global_data" | "cls_global_model"
    output_size: int = 601

    # Output head configuration
    out_num_layers: int = 1
    out_hidden_dims: list[int] = []      # [512, 512]
    out_activation: str = "relu"         # Activation for intermediate layers
    out_final_activation: str = "softplus"  # Final activation(ex: "softplus", "softmax", "none")
    out_bias: bool = True
    out_dropout: float = 0.0

    # Creation timing and training / initialization options
    out_build_in_forward: bool = False   # If True, build the head at first forward() instead of __init__
    out_freeze: bool = False             # If True, freeze output head parameters
    out_init: str = "random"             # "random" | "identity" | "constant"
    out_const_value: float = 0.0         # Constant weight value when out_init == "constant"
    """
    def __init__(self, config, target_type: str = "default", mode: str = "cls_only"):
        super().__init__()

        H = config["embedding_dim"]
        nhead = config["num_attention_heads"]
        assert isinstance(H, int) and H > 0
        assert H % nhead == 0, f"embedding_dim({H}) must be divisible by num_attention_heads({nhead})"
        print(f"[DEBUG] embedding_dim={H}, num_heads={nhead}")

        self.target_type = target_type
        self.embedding_dim = H
        self.mode = config.get("mode", mode)
        print("GraphormerModel self.mode", self.mode)

        # ===== Encoder =====
        self.encoder = GraphormerGraphEncoder(
            num_atoms=config["num_atoms"],
            num_in_degree=config["num_in_degree"],
            num_out_degree=config["num_out_degree"],
            num_edges=config["num_edges"],
            num_spatial=config["num_spatial"],
            num_edge_dis=config["num_edge_dis"],
            edge_type=config["edge_type"],
            multi_hop_max_dist=config["multi_hop_max_dist"],
            num_encoder_layers=config["num_encoder_layers"],
            embedding_dim=config["embedding_dim"],
            ffn_embedding_dim=config["ffn_embedding_dim"],
            num_attention_heads=config["num_attention_heads"],
            dropout=config["dropout"],
            attention_dropout=config["attention_dropout"],
            activation_dropout=config["activation_dropout"],
            activation_fn=config["activation_fn"],
            pre_layernorm=config.get("pre_layernorm", False),
            q_noise=config.get("q_noise", 0.0),
            qn_block_size=config.get("qn_block_size", 8),
            global_cat_dim=config.get("global_cat_dim", 0),
            global_cont_dim=config.get("global_cont_dim", 0),
            num_categorical_features=config.get("num_categorical_features", 7),
            num_continuous_features=config.get("num_continuous_features", 2),
            mode=self.mode,
        )

        self.output_size = int(config.get("output_size", 601))
        self.out_num_layers = int(config.get("out_num_layers", 1))

        ohd = config.get("out_hidden_dims", [])
        if isinstance(ohd, int):
            ohd = [ohd]
        self.out_hidden_dims = ohd

        self.out_activation = config.get("out_activation", "relu")
        print("self.out_activation",self.out_activation)
        self.out_final_activation = config.get("out_final_activation", None)
        self.out_bias = bool(config.get("out_bias", True))
        self.out_dropout = float(config.get("out_dropout", 0.0))

        self.out_build_in_forward = bool(config.get("out_build_in_forward", False))
        self.out_freeze = bool(config.get("out_freeze", False))
        self.out_init = str(config.get("out_init", "random")).lower()  # random | identity | constant
        self.out_const_value = float(config.get("out_const_value", 0.0))

        # Build output head
        if self.out_build_in_forward:
            self.output_layer = None
            print("[INFO] output head will be built at first forward() "
                  f"(freeze={self.out_freeze}, init={self.out_init}).")
        else:
            self.output_layer = self._build_output_head(
                in_dim=self.embedding_dim,
                out_dim=self.output_size,
                trainable=not self.out_freeze,
                init_scheme=self.out_init,
                const_value=self.out_const_value,
            )
        self.apply(init_graphormer_params) #

        # Reinitialize only the output head with the specified scheme
        def _reinit_output_head(head: nn.Sequential, scheme: str, const_value: float):
            # Find the last Linear layer inside the output head
            final_linear = None
            for mod in reversed(head):
                if isinstance(mod, nn.Linear):
                    final_linear = mod
                    break
            if final_linear is None:
                return

            if scheme == "identity":
                _init_linear_identity(final_linear)
            elif scheme == "constant":
                _init_linear_constant(final_linear, value=const_value)
            # Keeping the bias at zero is generally safer
            if final_linear.bias is not None:
                with torch.no_grad():
                    final_linear.bias.zero_()

        if self.output_layer is not None:
            _reinit_output_head(
                self.output_layer,
                scheme=self.out_init,  # "identity" 또는 "constant"
                const_value=self.out_const_value
            )

        nf = self.encoder.graph_node_feature
        print("[DEBUG] NodeFeature.hidden_dim =", getattr(nf, "hidden_dim", None))
        if hasattr(nf, "continuous_proj"):
            print("[DEBUG] continuous_proj.weight.shape =", tuple(nf.continuous_proj.weight.shape))

    # Output head builder
    def _build_output_head(
        self,
        in_dim: int,
        out_dim: int,
        trainable: bool,
        init_scheme: str = "random",
        const_value: float = 0.0,
    ) -> nn.Sequential:
        layers = []
        last = in_dim

        # Build hidden layers
        num_hidden_layers = max(0, self.out_num_layers - 1)
        hidden_dims = self.out_hidden_dims
        if len(hidden_dims) < num_hidden_layers:
            # If hidden dimensions are insufficient, fill with embedding_dim
            hidden_dims = hidden_dims + [self.embedding_dim] * (num_hidden_layers - len(hidden_dims))

        for i in range(num_hidden_layers):
            hd = int(hidden_dims[i])
            layers.append(nn.Linear(last, hd, bias=self.out_bias))
            if self.out_dropout > 1e-7:
                layers.append(nn.Dropout(self.out_dropout))
            layers.append(_make_activation(self.out_activation))
            last = hd

        # Final Linear layer
        final_linear = nn.Linear(last, out_dim, bias=self.out_bias)
        layers.append(final_linear)

        # Final activation
        if self.out_final_activation not in (None, "none"):
            layers.append(_make_activation(self.out_final_activation))

        head = nn.Sequential(*layers)

        # Apply initialization scheme
        if init_scheme == "identity":
            # Identity initialization is most meaningful for a single linear head
            if self.out_num_layers == 1:
                _init_linear_identity(final_linear)
            else:
                print("[WARN] identity init requested but out_num_layers>1. "
                      "Applying identity only to the final Linear block.")
                _init_linear_identity(final_linear)
        elif init_scheme == "constant":
            _init_linear_constant(final_linear, value=const_value)
        elif init_scheme == "random":
            pass  # 기본 init_graphormer_params에 의해 초기화됨
        else:
            print(f"[WARN] unknown out_init={init_scheme}; using default init.")

        # Freeze option
        if not trainable:
            for p in head.parameters():
                p.requires_grad_(False)

        return head

    def forward(self, batched_data, targets=None, target_type=None):
        target_type = target_type if target_type is not None else self.target_type

        node_embeddings, _ = self.encoder(batched_data)
        if node_embeddings.dim() == 3:
            # [T, B, H] → CLS([0])
            cls_repr = node_embeddings[0]
        else:
            cls_repr = node_embeddings  # [B, H]

        # Build the output head during forward() if required
        if self.output_layer is None:
            if (targets is None) and self.out_freeze:
                # Frozen heads can be created even without targets
                pass
            # Warning: if a trainable head is created during forward(),
            # it will not be registered in the optimizer
            trainable = not self.out_freeze
            if trainable:
                print("[WARN] output head is being created during forward() with trainable=True. "
                      "Unless you recreate the optimizer afterwards, these params won't be optimized.")
            self.output_layer = self._build_output_head(
                in_dim=self.embedding_dim,
                out_dim=self.output_size,
                trainable=trainable,
                init_scheme=self.out_init,
                const_value=self.out_const_value,
            ).to(cls_repr.device)

        # Forward output
        output = self.output_layer(cls_repr)

        # For ex_prob mode, reshape to [B, n_pairs, 2]
        # (output_size must be divisible by 2)
        if (target_type == "ex_prob") and (output.dim() == 2):
            if self.output_size % 2 != 0:
                raise ValueError(f"output_size({self.output_size}) must be divisible by 2 for 'ex_prob' mode.")
            output = output.view(output.size(0), -1, 2)

        return output

if __name__ == "__main__":
    import torch
    import torch.nn as nn

    def main():
        # Demo Configs
        cfg = {
            "embedding_dim": 8,
            "num_attention_heads": 2,

            # GraphormerGraphEncoder Keys
            "num_atoms": 10,
            "num_in_degree": 5,
            "num_out_degree": 5,
            "num_edges": 10,
            "num_spatial": 10,
            "num_edge_dis": 10,
            "edge_type": 4,
            "multi_hop_max_dist": 5,
            "num_encoder_layers": 1,
            "ffn_embedding_dim": 32,
            "dropout": 0.0,
            "attention_dropout": 0.0,
            "activation_dropout": 0.0,
            "activation_fn": "relu",
            "pre_layernorm": False,
            "q_noise": 0.0,
            "qn_block_size": 8,
            "global_cat_dim": 0,
            "global_cont_dim": 0,
            "num_categorical_features": 7,
            "num_continuous_features": 2,
            "mode": "cls_only",

            # 출력 헤드 설정: 단일 선형 + identity 초기화
            "output_size": 8,
            "out_num_layers": 1,
            "out_hidden_dims": [],
            "out_activation": "relu",
            "out_final_activation": "none",
            "out_bias": True,
            "out_dropout": 0.0,
            "out_build_in_forward": False,
            "out_freeze": False,
            "out_init": "identity",
            "out_const_value": 0.0,
        }

        # Generate Models
        model = GraphormerModel(cfg, target_type="exp_spectrum", mode="cls_only")

        # Find Final Linear Output Layer
        head = model.output_layer
        final_linear = None
        for mod in reversed(head):
            if isinstance(mod, nn.Linear):
                final_linear = mod
                break

        if final_linear is None:
            print("[ERROR] Final Linear layer not found in output head.")
            return

        W = final_linear.weight.detach().cpu()
        b = final_linear.bias.detach().cpu() if final_linear.bias is not None else None

        print("[TEST] Final Linear weight shape:", tuple(W.shape))
        print(W)
        if b is not None:
            print("[TEST] Final Linear bias shape:", tuple(b.shape))
            print(b)

        # 좌상단 m×m 블록이 단위행렬인지 확인
        m = min(final_linear.out_features, final_linear.in_features)
        eye = torch.eye(m)
        is_identity = torch.allclose(W[:m, :m], eye, atol=1e-6)
        print("[TEST] Top-left m×m block is identity:", bool(is_identity))

    main()
