"""Segmentation, feature-alignment, and evidential learning objectives."""

from .common import *

def scores_from_confusion(confusion, task):
    cm = confusion.double().cpu()
    if cm.shape != (task, task) or cm.sum() == 0:
        raise ValueError("Empty or incorrectly shaped confusion matrix.")
    tp, fp, fn = cm.diag(), cm.sum(0) - cm.diag(), cm.sum(1) - cm.diag()

    def ratio(a, b):
        return torch.where(b > 0, a / b.clamp_min(1), 0.)
    iou, f1 = ratio(tp, tp + fp + fn), ratio(2 * tp, 2 * tp + fp + fn)
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    macro_ids = [0, 1] if task == 2 else [1, 2]
    result = {"macro_iou": float(iou[macro_ids].mean()), "macro_f1": float(f1[macro_ids].mean()),
              "accuracy": float(tp.sum() / cm.sum())}
    for i, name in enumerate(CLASS_NAMES[task]):
        for key, values in (("iou", iou), ("f1", f1), ("precision", precision), ("recall", recall)):
            result[f"{name}_{key}"] = float(values[i])
    water_tp, water_fp, water_fn = cm[1:, 1:].sum(), cm[0, 1:].sum(), cm[1:, 0].sum()
    result.update(water_iou=float(ratio(water_tp, water_tp + water_fp + water_fn)),
                  water_f1=float(ratio(2 * water_tp, 2 * water_tp + water_fp + water_fn)),
                  water_precision=float(ratio(water_tp, water_tp + water_fp)),
                  water_recall=float(ratio(water_tp, water_tp + water_fn)))
    return result

def _rbf_kernel_1d(values, eps=1e-6):
    distances = (values[:, None] - values[None, :]).square()
    nonzero = distances.detach()[distances.detach() > eps]
    bandwidth = nonzero.median().clamp_min(eps) if nonzero.numel() else distances.new_tensor(1.)
    return torch.exp(-distances / (2.0 * bandwidth))

def masked_nonlinear_cka_loss(image, four, valid, mean, std):
    """Per-channel RBF-kernel CKA; bounded valid-pixel sample per image."""
    reference = torch.cat([image[:, :3], torch.log1p(image[:, 3:4].clamp_min(0.0))], dim=1)
    x = (reference - mean.view(1, 4, 1, 1)) / std.view(1, 4, 1, 1)
    z = torch.cat([four[:, :3],
                   (torch.log1p(four[:, 3:4]) - mean[3]) / std[3]], dim=1)
    penalties = []
    for b in range(x.shape[0]):
        indices = torch.nonzero(valid[b, 0].reshape(-1), as_tuple=False).flatten()
        if indices.numel() < 8:
            continue
        if indices.numel() > RBF_SAMPLE_PIXELS:
            indices = indices[torch.linspace(0, indices.numel() - 1,
                              RBF_SAMPLE_PIXELS, device=indices.device).long()]
        for c in range(4):
            a = x[b, c].reshape(-1)[indices]
            v = z[b, c].reshape(-1)[indices]
            if a.detach().var(unbiased=False) < 1e-8 or v.detach().var(unbiased=False) < 1e-8:
                continue
            ka = _rbf_kernel_1d(a)
            kv = _rbf_kernel_1d(v)
            ka = ka - ka.mean(0, keepdim=True) - ka.mean(1, keepdim=True) + ka.mean()
            kv = kv - kv.mean(0, keepdim=True) - kv.mean(1, keepdim=True) + kv.mean()
            cka = (ka * kv).sum() / (ka.square().sum().sqrt() * kv.square().sum().sqrt()).clamp_min(1e-8)
            penalties.append(1.0 - cka.clamp(0, 1))
    return torch.stack(penalties).mean() if penalties else four.sum() * 0

def physical_feature_fidelity_loss(image, four, valid):
    """Direct-value constraints: binary JRC fidelity and original log-domain HAND fidelity."""
    mask = valid[:, 0].bool()
    if not mask.any():
        return four.sum() * 0, four.sum() * 0
    jrc_loss = F.mse_loss(four[:, 2][mask], image[:, 2][mask])
    hand_loss = F.smooth_l1_loss(torch.log1p(four[:, 3][mask]), torch.log1p(image[:, 3][mask].clamp_min(0.0)))
    return jrc_loss, hand_loss

def tversky_losses_from_rows(probabilities, one_hot, alpha=None, beta=None,
                             gamma=None, class_ids=None, smooth=None):
    """Return (Tversky, Focal Tversky) on valid [N,C] probability/one-hot rows.

    TI=(TP+s)/(TP+alpha_FP*FP+beta_FN*FN+s).
    Focal uses power 1/gamma, with an epsilon offset for finite gradients at TI=1:
    ((1-TI+eps)**(1/gamma) - eps**(1/gamma)).
    No softmax is applied here: callers supply actual class probabilities.
    """
    alpha = TVERSKY_ALPHA_FP if alpha is None else float(alpha)
    beta = TVERSKY_BETA_FN if beta is None else float(beta)
    gamma = TVERSKY_GAMMA if gamma is None else float(gamma)
    smooth = TVERSKY_SMOOTH if smooth is None else float(smooth)
    ids = tuple(TVERSKY_CLASS_IDS if class_ids is None else class_ids)
    if alpha < 0 or beta < 0 or alpha+beta <= 0 or gamma <= 0 or smooth <= 0:
        raise ValueError('Invalid Tversky coefficients, focal gamma, or smoothing.')
    if probabilities.ndim != 2 or probabilities.shape != one_hot.shape:
        raise ValueError('Expected matching [N,C] probability and one-hot arrays.')
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(i, int) or i < 0 or i >= probabilities.shape[1] for i in ids):
        raise ValueError('TVERSKY_CLASS_IDS must contain unique valid class indices.')
    if probabilities.shape[0] == 0:
        zero = probabilities.sum()
        return zero, zero
    p = probabilities.float(); t = one_hot.to(p.dtype)
    tp = (p*t).sum(0)
    fp = (p*(1-t)).sum(0)
    fn = ((1-p)*t).sum(0)
    index = torch.tensor(ids, device=p.device, dtype=torch.long)
    score = ((tp+smooth)/(tp+alpha*fp+beta*fn+smooth)).index_select(0,index)
    error = (1-score).clamp(0,1)
    tversky = error.mean()
    power = 1.0/gamma
    eps = TVERSKY_FOCAL_EPS
    focal = ((error+eps).pow(power)-eps**power).clamp_min(0).mean()
    return tversky, focal

def _valid_segmentation_rows(probabilities, target, valid):
    """Accept [B,C,H,W] probabilities and [B,1,H,W] target/valid tensors."""
    if probabilities.ndim != 4 or target.shape != valid.shape or target.shape != (probabilities.shape[0],1,*probabilities.shape[-2:]):
        raise ValueError('Expected probabilities [B,C,H,W], target/valid [B,1,H,W].')
    keep = valid[:,0].bool()
    rows = probabilities.permute(0,2,3,1)[keep]
    labels = target[:,0][keep].long()
    truth = F.one_hot(labels, probabilities.shape[1]).to(rows.dtype)
    return rows, truth

def tversky_loss(probabilities, target, valid, **kwargs):
    rows, truth = _valid_segmentation_rows(probabilities, target, valid)
    return tversky_losses_from_rows(rows, truth, **kwargs)[0]

def focal_tversky_loss(probabilities, target, valid, **kwargs):
    rows, truth = _valid_segmentation_rows(probabilities, target, valid)
    return tversky_losses_from_rows(rows, truth, **kwargs)[1]

def multiclass_dice_ce(logits, target, valid, smooth=1.0):
    """Valid-pixel CE + 3-class Dice + water-class Tversky and Focal Tversky."""
    if not valid.any():
        return logits.sum() * 0
    mask = valid[:, 0].bool()
    y = target[:, 0].long()
    ce = F.cross_entropy(logits.permute(0, 2, 3, 1)[mask], y[mask])
    probs = logits.softmax(dim=1).permute(0, 2, 3, 1)[mask]
    truth = F.one_hot(y[mask], num_classes=3).to(probs.dtype)
    intersection = (probs * truth).sum(dim=0)
    denom = probs.sum(dim=0) + truth.sum(dim=0)
    dice = 1.0 - ((2 * intersection + smooth) / (denom + smooth)).mean()
    tversky, focal = tversky_losses_from_rows(probs, truth)
    return ce + dice + TVERSKY_WEIGHT*tversky + FOCAL_TVERSKY_WEIGHT*focal

def dirichlet_maps(evidence):
    alpha = evidence + 1.0
    strength = alpha.sum(dim=1, keepdim=True)
    return alpha / strength, 3.0 / strength

def class_weights_from_counts(counts, power=CLASS_WEIGHT_POWER):
    """Inverse-frequency^power weights, normalised so the pixel-average weight is 1."""
    counts = counts.double().clamp_min(1)
    if power <= 0:
        return torch.ones(len(counts), dtype=torch.float32)
    w = counts.pow(-power)
    freq = counts / counts.sum()
    w = w / (w * freq).sum()
    return w.float()

def evidential_loss(evidence, target, valid, class_weights=None):
    mask = valid[:, 0].bool()
    if not mask.any():
        return evidence.sum() * 0
    y = target[:, 0][mask].long()
    e = evidence.permute(0, 2, 3, 1)[mask]
    alpha = e + 1.0
    strength = alpha.sum(dim=-1, keepdim=True)
    truth = F.one_hot(y, 3).float()
    ce_each = (truth * (torch.digamma(strength) - torch.digamma(alpha))).sum(-1)
    if class_weights is None:
        expected_ce = ce_each.mean()
    else:
        w = class_weights.to(ce_each.device)[y]
        expected_ce = (w * ce_each).sum() / w.sum()
    probs = alpha / strength
    intersection = (probs * truth).sum(0)
    dice = 1.0 - ((2 * intersection + SMOOTH) /
                  (probs.sum(0) + truth.sum(0) + SMOOTH)).mean()
    wrong = ((1.0 - truth) * e).sum(-1).mean()
    tversky, focal = tversky_losses_from_rows(probs, truth)
    return (expected_ce + EDL_DICE_WEIGHT*dice + EDL_WRONG_EVIDENCE_WEIGHT*wrong
            + TVERSKY_WEIGHT*tversky + FOCAL_TVERSKY_WEIGHT*focal)

def segmentation_loss_configuration():
    return {'schema': SEGMENTATION_LOSS_SCHEMA, 'tversky_weight': TVERSKY_WEIGHT,
            'focal_tversky_weight': FOCAL_TVERSKY_WEIGHT, 'alpha_FP': TVERSKY_ALPHA_FP,
            'beta_FN': TVERSKY_BETA_FN, 'gamma': TVERSKY_GAMMA, 'focal_power': 1.0/TVERSKY_GAMMA,
            'class_ids': list(TVERSKY_CLASS_IDS), 'smooth': TVERSKY_SMOOTH,
            'focal_numerical_offset': TVERSKY_FOCAL_EPS, 'pearson_loss': False}
