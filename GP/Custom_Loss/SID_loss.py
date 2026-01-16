import torch

# chemprop의 sid_loss 사용 중 masking 할때 오류가 발생하여
# chemprop의 sid loss 기반으로 재작성

def sid_loss(
    model_spectra: torch.Tensor,   # (B, L)
    target_spectra: torch.Tensor,  # (B, L)  (각 스펙트럼 합=1을 '가정'하지만 안전하게 재정규화함)
    mask: torch.Tensor,            # (B, L)  bool
    threshold: float = 1e-12,      # 값 하한(모델/타깃 모두)
    eps: float = 1e-12,
    reduction: str = "mean_valid",
) -> torch.Tensor:
    device = model_spectra.device
    m = mask.bool().to(device)

    # 1) NaN/Inf 정리
    model = torch.nan_to_num(model_spectra, nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target_spectra, nan=0.0, posinf=0.0, neginf=0.0)

    # 2) 마스크 밖은 중립값으로 처리(손실 0이 되도록)
    zero = torch.zeros_like(model, device=device)
    one  = torch.ones_like(model, device=device)

    # 정규화 : 특정 nm 의 intensity를 intensity 전체 합으로 나눔 -> 확률 분포 취급
    # 모델 정규화는 마스크 안에서만
    model_in = torch.where(m, model, zero)
    # 분모 0 방지
    denom = model_in.sum(dim=1, keepdim=True).clamp_min(eps)
    p = (model_in / denom).clamp_min(eps)

    # 타깃도 마스크 안에서만 사용, 너무 작은 값은 threshold로 끌어올림
    target_in = torch.where(m, target, zero)
    target_in = torch.clamp(target_in, min=threshold)
    q_denom = target_in.sum(dim=1, keepdim=True).clamp_min(eps)
    q = (target_in / q_denom).clamp_min(eps)

    # 마스크 밖은 중립값 1로 세팅 → 손실 0
    p = torch.where(m, p, one)
    q = torch.where(m, q, one)

    # 3) SID = KL(p||q) + KL(q||p)
    logp = torch.log(p)
    logq = torch.log(q)
    loss = p * (logp - logq) + q * (logq - logp)  # (B, L)

    # ---- reduction ----
    if reduction == "none":
        return loss
    if reduction == "sum":
        return (loss * m).sum()
    if reduction == "mean":
        B, L = loss.shape
        return (loss * m).sum() / (B * L)
    if reduction == "mean_valid":
        valid_counts = m.sum(dim=1).clamp_min(1)  # (B,)
        per_sample = (loss * m).sum(dim=1) / valid_counts
        # all-False 샘플은 평균에서 제외
        weights = (m.sum(dim=1) > 0).float()
        return (per_sample * weights).sum() / weights.sum().clamp_min(1)
    raise ValueError(f"unknown reduction: {reduction}")

    #return loss  # 필요하면 .mean()/.sum() 등 reduction 추가

