#from Graphormer.GP.Custom_Loss.sdtw_cuda_loss import SoftDTW
from GP.Custom_Loss.SID_loss import sid_loss
import torch.optim as optim
#from tslearn.metrics import SoftDTWLossPyTorch
from GP.Custom_Loss.soft_dtw_cuda import SoftDTW
import torch
import torch.nn as nn

class GradNorm:
    """
    단순화 GradNorm임
    원본 논문과 차이있음
    제대로 읽고 논문과 연관된 코드를 보고 만들었어야 하는데...

    차이들
    1. loss weight (lambda)는 별도의 GradNorm loss를 통해 gradient descent로 학습되지 않음
    2. gradient norm은 특정 shared layer가 아니라, 모델의 모든 trainable parameter에 대해 계산
    3. initial loss는 학습 시작 시점의 고정된 L(0)이 아니라, 첫 forward pass 시점의 loss를 기준값으로 사용
    """
    def __init__(self, num_losses, alpha=0.12):
        self.num_losses = num_losses  # Number of different loss functions
        self.alpha = alpha  # Scaling factor for GradNorm
        self.lambdas = nn.Parameter(torch.ones(self.num_losses, dtype=torch.float32, device="cuda"))  # Initialize loss weights
        self.initial_losses = None  # To store initial loss values

    def compute_weights(self, losses, model):
        """
        Compute dynamic weights for each loss based on gradient norms.

        Args:
            losses (list of torch.Tensor): List containing individual loss values.
            model (torch.nn.Module): The neural network model being trained.

        Returns:
            torch.Tensor: Adjusted weights for each loss.
        """
        #device = self.lambdas.device
        #print("device",device)
        # print("losses",losses)
        # losses: Tensor([L1, L2, ...]) or list of scalars
        if isinstance(losses, list):
            losses = torch.stack([l if torch.is_tensor(l) else torch.tensor(l, device=self.lambdas.device)
                                  for l in losses])

        # 🔧 1) trainable params만 사용
        params = [p for p in model.parameters() if p.requires_grad]
        if len(params) == 0:
            # 학습 가능한 파라미터가 없으면 균등가중치로 리턴
            return torch.ones_like(self.lambdas) / self.num_losses

        grads = []
        for i, loss in enumerate(losses):
            # 🔧 2) 해당 loss가 grad 트랙 안 타면 0으로 대체
            if not torch.is_tensor(loss) or not loss.requires_grad:
                grads.append(torch.zeros((), device=self.lambdas.device))
                continue

            g = torch.autograd.grad(
                loss, params,
                retain_graph=True, create_graph=False, allow_unused=True
            )
            g = [gi for gi in g if gi is not None]
            if len(g) == 0:
                grads.append(torch.zeros((), device=self.lambdas.device))
            else:
                grads.append(torch.norm(torch.stack([gi.norm() for gi in g])))

        grads1 = torch.stack(grads).clamp_min(1e-8)

        #print("grads1", grads1.tolist())
        if 0 in grads1.tolist():
            print("0 in grads list ",grads1, grads)

        # Initialize initial losses during the first call
        if self.initial_losses is None:
            self.initial_losses = losses.detach()
        #else:
        #    # 초기 손실보다 클 경우 업데이트
        #    self.initial_losses = torch.where(losses > self.initial_losses, losses.detach(), self.initial_losses)

        # Compute relative losses
        relative_losses = losses / (self.initial_losses + 1e-8)
        r_i = relative_losses / relative_losses.mean()

        # Compute adjusted loss weights
        adjusted_factor = (grads1 / grads1.mean()) * r_i
        loss_weights = self.lambdas * (adjusted_factor ** self.alpha)

        # Normalize weights to maintain the sum to num_losses
        loss_weights = (self.num_losses * loss_weights) / loss_weights.sum()
        loss_weights = torch.clamp(loss_weights, min=1e-3, max=5.0)
        #print("loss_weights",loss_weights)

        #print(loss_weights)
        return loss_weights

    def update_lambdas(self, loss_weights):
        """
        Update the internal lambda parameters with the new loss weights.

        Args:
            loss_weights (torch.Tensor): The newly computed loss weights.
        """
        with torch.no_grad():
            self.lambdas.copy_(loss_weights.detach())
            #self.lambdas = loss_weights.clone().detach()

if __name__ == '__main__':
    #  간단한 모델 정의 (입력 1개 -> 출력 10개)
    #  실행 설정
    a = "GradNorm"  # "DWA", "DWAWithNormalization", "Uncertainty", "GradNorm", "GradNormWithNormalization" "FirstLossNormalization"중 선택

    # 모델 정의
    class SimpleModel(nn.Module):
        def __init__(self):
            super(SimpleModel, self).__init__()
            self.fc = nn.Linear(1, 10)
            self.activation = nn.Softplus()  # 항상 양수 출력

        def forward(self, x):
            return self.activation(self.fc(x))  # 활성화 함수 적용


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 손실 함수 정의
    SoftDTWLoss = SoftDTW(use_cuda=True, gamma=0.2, bandwidth=None, normalize=True)
    mse_loss = nn.MSELoss()
    mae_loss = nn.L1Loss()
    huber_loss = nn.SmoothL1Loss()


    #def sid_loss_wrapper(model_spectra, target_spectra):
    #    mask = torch.ones_like(model_spectra, dtype=torch.bool).to(device)
    #    SID_LOSS = sid_loss(model_spectra, target_spectra, mask, threshold=1e-6)
    #    return SID_LOSS
    def sid_loss_wrapper(model_spectra, target_spectra):
        mask = torch.ones_like(model_spectra, dtype=torch.bool, device=device)
        # reduction="mean_valid" → 샘플별 유효길이로 나눈 뒤 배치 평균(가변 길이 공정성)
        SID_LOSS = sid_loss(
            model_spectra,
            target_spectra,
            mask,
            eps=1e-6,
            reduction="mean_valid",
        )
        return SID_LOSS


    # Loss Weighting 설정
    if a == "GradNorm":
        loss_modifier = GradNorm(num_losses=5, alpha=0.12)


    # 학습 과정
    num_epochs = 100
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()

        x = torch.randn(1, 1).to(device)
        y_true = torch.abs(torch.randn(1, 10).to(device))
        y_pred = model(x)

        losses = [
            mse_loss(y_pred, y_true),
            mae_loss(y_pred, y_true),
            huber_loss(y_pred, y_true),
            sid_loss_wrapper(y_pred, y_true).mean(),
            SoftDTWLoss(y_pred.unsqueeze(-1), y_true.unsqueeze(-1)).mean()
        ]
        #print("losses4", losses[4])

        if a in ["GradNorm", "GradNormWithNormalization"]:
            weights = loss_modifier.compute_weights(losses, model)


        if a in ["GradNorm", "GradNormWithNormalization"]:
            L_new = sum(weights[i] * losses[i] for i in range(len(losses)))
            L_new.backward()
            optimizer.step()
            print(f"Epoch {epoch}, Loss: {L_new.item()}, Weights: {weights.cpu().detach().numpy()}")
        elif a == "FirstLossNormalization":
            L_new = loss_modifier.update_weights(losses)
            L_new.sum().backward()
            optimizer.step()