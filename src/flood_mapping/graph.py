"""Differentiable rule graph, evidential inference, and explanation exports."""

from .common import *

from .data import *

from .models import *

from .losses import *

class DynamicRuleGraph(nn.Module):
    """Bounded rule DAG: 4 features + 6 pair rules + 3 four-feature rules + 3 classes.

    Fixed topology, input-dependent edge weights.
    Each pair rule is the PRODUCT of two single-feature sigmoid predicates.
    Each four-feature rule combines two disjoint pair rules, reusing nodes.
        e_k(x) = softplus(prior_k) + sum_r a_r(x)*sigmoid(rho_r)*softplus(v_rk).
    Learned conditions refer to the CNN's aligned Z features, not raw inputs.
    """
    def __init__(self):
        super().__init__()
        self.n_features = 4; self.n_pair_rules = 6; self.n_fourway_rules = 3
        self.n_rules = 9; self.n_classes = 3; self.n_nodes = 16
        self.register_buffer('pair_features', torch.tensor(
            [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=torch.long))
        self.register_buffer('fourway_parents', torch.tensor([[0, 5], [1, 4], [2, 3]], dtype=torch.long))
        self.raw_thresholds = nn.Parameter(torch.zeros(6, 2))
        directions = torch.tensor([[-1., -1.], [-1., 1.], [1., 1.], [-1., -1.], [-1., -1.], [1., -1.]])
        self.raw_signed_slopes = nn.Parameter(
            torch.atanh(directions * RULE_GRAPH_INITIAL_SLOPE / RULE_GRAPH_MAX_SLOPE))
        self.reliability_logits = nn.Parameter(torch.full((9,), RULE_GRAPH_INITIAL_GAIN_LOGIT))
        self.rule_raw_evidence = nn.Parameter(torch.randn(9, 3) * RULE_GRAPH_EVIDENCE_INIT_STD)
        self.prior_raw_evidence = nn.Parameter(torch.full((3,), math.log(math.expm1(.1))))
        with torch.no_grad():
            hand_t = math.log1p(RULE_GRAPH_INITIAL_HAND_METRES) / 3.
            self.raw_thresholds[self.pair_features == 3] = math.log(math.expm1(hand_t))

    def parameter_groups(self):
        """(evidence-side params, logic-side params) for separate learning rates."""
        evidence = [self.rule_raw_evidence, self.prior_raw_evidence, self.reliability_logits]
        logic = [self.raw_thresholds, self.raw_signed_slopes]
        return evidence, logic

    def configuration(self):
        return {'type': 'bounded_dynamic_rule_graph_v1', 'n_features': 4, 'n_pair_rules': 6,
                'n_fourway_rules': 3, 'n_rules': 9, 'n_classes': 3, 'n_nodes': 16,
                'pair_features': self.pair_features.detach().cpu().tolist(),
                'fourway_parents': self.fourway_parents.detach().cpu().tolist(),
                'max_abs_slope': RULE_GRAPH_MAX_SLOPE,
                'feature_order': list(FEATURE_NAMES),
                'topology': 'fixed DAG; activations and effective edge weights depend on each pixel'}

    @staticmethod
    def standardize_features(z):
        return torch.stack((z[:, 0], z[:, 1], 2 * z[:, 2] - 1, torch.log1p(z[:, 3]) / 3), dim=1)

    def thresholds(self):
        t = torch.where(self.pair_features == 2, torch.tanh(self.raw_thresholds), self.raw_thresholds)
        return torch.where(self.pair_features == 3, F.softplus(self.raw_thresholds), t)

    def signed_slopes(self):
        return RULE_GRAPH_MAX_SLOPE * torch.tanh(self.raw_signed_slopes)

    def forward_pixels(self, pixels, details=False):
        x = self.standardize_features(pixels)
        gates = torch.sigmoid((x[:, self.pair_features] - self.thresholds()) * self.signed_slopes())
        pairs = gates.prod(dim=-1)
        fourway = pairs[:, self.fourway_parents].prod(-1)
        activations = torch.cat([pairs, fourway], dim=-1)
        weights = activations * self.reliability_logits.sigmoid()[None]
        evidence = F.softplus(self.prior_raw_evidence)[None] + weights @ F.softplus(self.rule_raw_evidence)
        if details:
            return evidence, {'predicate_gates': gates, 'rule_activations': activations, 'rule_weights': weights}
        return evidence

    def forward(self, four, return_details=False):
        if four.ndim != 4 or four.shape[1] != 4:
            raise ValueError('Rule graph expects four aligned feature maps [B,4,H,W].')
        b, _, h, w = four.shape; pixels = four.permute(0, 2, 3, 1).reshape(-1, 4)
        evidence_parts = []; parts = {'predicate_gates': [], 'rule_activations': [], 'rule_weights': []}
        for chunk in pixels.split(RULE_GRAPH_PIXEL_CHUNK):
            if return_details:
                e, d = self.forward_pixels(chunk, True)
                for key in parts:
                    parts[key].append(d[key])
            else:
                e = self.forward_pixels(chunk)
            evidence_parts.append(e)
        evidence = torch.cat(evidence_parts).reshape(b, h, w, 3).permute(0, 3, 1, 2).contiguous()
        if not return_details:
            return evidence
        data = {}
        for key, values in parts.items():
            v = torch.cat(values)
            if key == 'predicate_gates':
                v = v.reshape(-1, 12)
            data[key] = v.reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()
        return evidence, data

def rule_graph_conditions(graph):
    """Exact soft expressions and readable threshold counterparts, never hard replacements."""
    t = graph.thresholds().detach().cpu().numpy()
    slopes = graph.signed_slopes().detach().cpu().numpy()
    ids = graph.pair_features.cpu().numpy()
    transform = ('Z_VV', 'Z_VH', '(2*Z_JRC-1)', '(log1p(Z_HAND_m)/3)')
    pairs = []; predicate_rows = []
    for r in range(6):
        hard = []; soft = []
        for j in range(2):
            f = int(ids[r, j]); threshold = float(t[r, j]); slope = float(slopes[r, j])
            value = threshold; name = ('Z_VV', 'Z_VH', 'Z_JRC', 'Z_HAND_m')[f]
            if f == 2:
                value = (threshold + 1) / 2
            if f == 3:
                try:
                    value = math.expm1(3 * threshold)
                except OverflowError:
                    name = transform[f]; value = threshold
            condition = (f'{name} {">=" if slope >= 0 else "<="} {value:.6g}'
                         if abs(slope) > 1e-3 else f'{name}: nearly flat predicate (gate ~0.5)')
            exact = f'sigmoid({slope:.9g}*({transform[f]}-{threshold:.9g}))'
            hard.append(condition); soft.append(exact)
            predicate_rows.append({'pair_rule': f'P{r+1}', 'feature': FEATURE_NAMES[f],
                                   'feature_index': f, 'routing_threshold': threshold, 'display_feature': name,
                                   'display_threshold': value, 'signed_slope': slope, 'soft_gate': exact,
                                   'boundary_counterpart': condition})
        pairs.append({'rule_id': f'P{r+1}', 'kind': 'pair', 'feature_indices': ids[r].tolist(),
                      'boundary_counterpart': ' AND '.join(hard), 'exact_activation': ' * '.join(soft),
                      'conditions': hard})
    rules = list(pairs)
    for i, (a, b) in enumerate(graph.fourway_parents.cpu().tolist()):
        rules.append({'rule_id': f'Q{i+1}', 'kind': 'four_feature',
                      'feature_indices': pairs[a]['feature_indices'] + pairs[b]['feature_indices'],
                      'boundary_counterpart': pairs[a]['boundary_counterpart'] + ' AND ' + pairs[b]['boundary_counterpart'],
                      'exact_activation': f'a_P{a+1} * a_P{b+1}',
                      'parents': [f'P{a+1}', f'P{b+1}'],
                      'conditions': pairs[a]['conditions'] + pairs[b]['conditions']})
    return predicate_rows, rules

def export_dynamic_rule_graph(graph, output_dir, usage=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    predicates, rules = rule_graph_conditions(graph)
    rule_e = F.softplus(graph.rule_raw_evidence).detach().cpu().numpy()
    prior = F.softplus(graph.prior_raw_evidence).detach().cpu().numpy()
    reliability = graph.reliability_logits.sigmoid().detach().cpu().numpy()
    mean_a = np.asarray(usage['mean_rule_activations']) if usage else None
    mean_w = np.asarray(usage['mean_rule_weights']) if usage else None
    rows = []; edges = []
    for i, rule in enumerate(rules):
        row = {k: v for k, v in rule.items() if k not in ('conditions', 'feature_indices', 'parents')}
        row.update(n_conditions=len(rule['conditions']), reliability=float(reliability[i]))
        if usage:
            row.update(mean_activation=float(mean_a[i]), mean_effective_weight=float(mean_w[i]))
        for k, name in enumerate(CLASS_NAMES[3]):
            row[f'evidence_{name}'] = float(rule_e[i, k])
            if usage:
                row[f'mean_contribution_{name}'] = float(mean_w[i] * rule_e[i, k])
            edges.append({'source': rule['rule_id'], 'target': name,
                          'coefficient': float(rule_e[i, k]),
                          'dynamic_weight': f'a_{rule["rule_id"]}(x)*rho_{rule["rule_id"]}'})
        if rule['kind'] == 'pair':
            edges.extend({'source': FEATURE_NAMES[f], 'target': rule['rule_id'],
                          'role': 'single-feature predicate'} for f in rule['feature_indices'])
        else:
            edges.extend({'source': p, 'target': rule['rule_id'],
                          'role': 'product conjunction'} for p in rule['parents'])
        rows.append(row)
    pd.DataFrame(predicates).to_csv(out / 'single_feature_predicates.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'rule_conditions_and_evidence.csv', index=False)
    pd.DataFrame({'class': CLASS_NAMES[3], 'prior_evidence': prior}).to_csv(out / 'class_prior_evidence.csv', index=False)
    nodes = [{'id': n, 'kind': 'aligned_feature'} for n in FEATURE_NAMES] + [
        {'id': r['rule_id'], 'kind': r['kind']} for r in rules] + [{'id': n, 'kind': 'class_output'} for n in CLASS_NAMES[3]]
    atomic_json(out / 'rule_graph.json', {
        'configuration': graph.configuration(), 'nodes': nodes, 'edges': edges,
        'predicates': predicates, 'rules': rules, 'class_prior_evidence': prior.tolist(),
        'rule_class_evidence': rule_e.tolist(), 'rule_reliabilities': reliability.tolist(),
        'usage': usage,
        'formula': 'e_k(x)=softplus(prior_k)+sum_r activation_r(x)*sigmoid(reliability_r)*softplus(rule_evidence_rk)',
        'semantics': 'Shared differentiable rule DAG. Rounded hard threshold conditions are explanatory boundaries, not an equivalent hard classifier. No leaves or tree traversal.'})
    lines = ['BOUNDED DYNAMIC RULE GRAPH: 16 nodes, 9 rule nodes, maximum 4 conditions per rule.',
             'Four aligned CNN features -> six pair conjunctions -> three four-feature conjunctions -> three classes.',
             'All nine rules also contribute directly to class evidence. Edge activity changes per pixel.',
             'Conditions describe learned aligned Z features; rules use continuous sigmoid gates.',
             'Class evidence = prior + sum(activation * learned rule gain * rule-class evidence).',
             'The parameter named reliability is a learned bounded gain, not a calibrated probability.', '']
    for row in rows:
        lines.extend([f"{row['rule_id']}: {row['boundary_counterpart']}",
                      f"  Actual activation: {row['exact_activation']}",
                      f"  Learned rule gain={row['reliability']:.6f}; class evidence=" +
                      ', '.join(f'{n}={row[f"evidence_{n}"]:.5f}' for n in CLASS_NAMES[3])])
    (out / 'rule_graph_rules.txt').write_text('\n'.join(lines))
    positions = {name: (0, y) for name, y in zip(FEATURE_NAMES, (5.7, 3.9, 2.1, .3))}
    positions.update({f'P{i+1}': (2, y) for i, y in enumerate(np.linspace(6, 0, 6))})
    positions.update({f'Q{i+1}': (4, y) for i, y in enumerate((5., 3., 1.))})
    positions.update({name: (6, y) for name, y in zip(CLASS_NAMES[3], (5., 3., 1.))})
    fig, ax = plt.subplots(figsize=(19, 11))
    for edge in edges:
        a = positions[edge['source']]; b = positions[edge['target']]
        is_output = edge['target'] in CLASS_NAMES[3]
        style = 'arc3,rad=0.10' if is_output and edge['source'].startswith('P') else 'arc3,rad=0'
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8,
                                     connectionstyle=style, color='#567080' if not is_output else '#a68668',
                                     linewidth=.8, alpha=.25 if is_output else .45, zorder=0, shrinkA=28, shrinkB=35))
    for name, pos in positions.items():
        if name in FEATURE_NAMES:
            label = 'Z_' + name + (' (m)' if name == 'HAND' else '')
            colour = '#d8eaf2'
        elif name.startswith('P'):
            i = int(name[1:]) - 1; rule = rules[i]
            label = name + '\n' + '\nAND '.join(rule['conditions'])
            if usage:
                label += f'\nmean activation={mean_a[i]:.3f}'
            colour = '#e8efd4'
        elif name.startswith('Q'):
            i = int(name[1:]) - 1; rule = rules[6 + i]
            label = name + ': ' + ' AND '.join(rule['parents']) + '\n(all four features)'
            if usage:
                label += f'\nmean activation={mean_a[6+i]:.3f}'
            colour = '#f4dfc5'
        else:
            i = CLASS_NAMES[3].index(name); label = name.replace('_', ' ') + '\nEvidence + prior'
            colour = ('#eeeeee', '#c4dfef', '#f5d3b7')[i]
        ax.text(*pos, label, ha='center', va='center', fontsize=8.2,
                bbox=dict(boxstyle='round,pad=.5', facecolor=colour, edgecolor='#61737b'), zorder=2)
    ax.set(xlim=(-.8, 6.8), ylim=(-.7, 6.7)); ax.axis('off')
    fig.suptitle('Bounded dynamic rule graph: 16 nodes, 9 interpretable rules', fontsize=16)
    fig.text(.5, .025, 'Topology is fixed. Sigmoid predicates, rule activations and effective contribution weights vary with the pixel.\n'
             'P: two-feature soft AND; Q: four-feature soft AND. Every P and Q contributes to each class. Rules use learned Z features.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.02, right=.98, bottom=.1, top=.93)
    for fmt in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'rule_graph.{fmt}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    if usage:
        contributions = mean_w[:, None] * rule_e
        fig, ax = plt.subplots(figsize=(7, 7))
        shown = np.vstack([prior, contributions])
        im = ax.imshow(shown, cmap='viridis', aspect='auto')
        ax.set(xticks=range(3), xticklabels=CLASS_NAMES[3], yticks=range(10),
               yticklabels=['class prior'] + [r['rule_id'] for r in rules],
               title='Mean validation evidence contributions (exact additive terms)')
        for i in range(10):
            for j in range(3):
                ax.text(j, i, f'{shown[i,j]:.3f}', ha='center', va='center', color='white', fontsize=9)
        fig.colorbar(im, ax=ax, label='Mean evidence contribution'); fig.tight_layout()
        for fmt in ('png', 'pdf', 'svg'):
            fig.savefig(out / f'validation_rule_contributions.{fmt}', dpi=200)
        plt.close(fig)
    print(f'Exported rule DAG: {len(nodes)} nodes, {len(edges)} edges, 9 rules -> {out}', flush=True)
    return {'nodes': nodes, 'edges': edges, 'rules': rows}

def evaluate_rule_graph(dataset, cnn, graph, save_maps_dir=None, class_weights=None):
    cnn.eval(); graph.eval()
    cm = torch.zeros(3, 3, dtype=torch.long); losses = []; n_pixels = 0; skipped = 0
    totals = {'predicate_gates': torch.zeros(12, dtype=torch.float64),
              'rule_activations': torch.zeros(9, dtype=torch.float64),
              'rule_weights': torch.zeros(9, dtype=torch.float64)}
    total_evidence = torch.zeros(3, dtype=torch.float64)
    for index, (image, target, valid) in enumerate(DataLoader(dataset, batch_size=1, num_workers=0)):
        image, target, valid = image.to(DEVICE), target.to(DEVICE), valid.to(DEVICE)
        if not valid.any():
            skipped += 1; continue
        four = cnn.extract_features(image); evidence, details = graph(four, return_details=True)
        if not torch.isfinite(evidence).all():
            raise FloatingPointError('Nonfinite graph evidence.')
        probs, vacuity = dirichlet_maps(evidence)
        losses.append(float(evidential_loss(evidence, target, valid, class_weights)))
        keep = valid[:, 0].bool(); pred = probs.argmax(1); truth = target[:, 0]
        cm += torch.bincount((truth[keep] * 3 + pred[keep]).cpu(), minlength=9).reshape(3, 3)
        n_pixels += int(keep.sum())
        for key in totals:
            totals[key] += details[key].permute(0, 2, 3, 1)[keep].double().sum(0).cpu()
        total_evidence += evidence.permute(0, 2, 3, 1)[keep].double().sum(0).cpu()
        if save_maps_dir is not None:
            row = dataset.bank.records[index]; tile = row['tile_id']
            safe = ''.join(c if c.isalnum() or c in '_-' else '_' for c in tile)
            folder = Path(save_maps_dir) / f'{index:04d}_{safe}'; folder.mkdir(parents=True, exist_ok=True)
            v = keep[0].cpu().numpy().astype(bool)
            arrays = {'valid': v, 'ground_truth': truth[0].cpu().numpy().astype(np.uint8),
                      'prediction': pred[0].cpu().numpy().astype(np.uint8),
                      'input_canonical': image[0].cpu().numpy().copy(), 'learned_features': four[0].cpu().numpy().copy(),
                      'evidence': evidence[0].cpu().numpy().copy(), 'probabilities': probs[0].cpu().numpy().copy(),
                      'vacuity': vacuity[0, 0].cpu().numpy().copy(),
                      'strength': (evidence[0] + 1).sum(0).cpu().numpy(),
                      'total_evidence': evidence[0].sum(0).cpu().numpy(),
                      'hand_metres': image[0, 3].cpu().numpy().copy(),
                      'hand_input_representation': np.asarray(HAND_INPUT_REPRESENTATION),
                      'rule_activations': details['rule_activations'][0].cpu().numpy().copy(),
                      'rule_weights': details['rule_weights'][0].cpu().numpy().copy(),
                      'rule_class_evidence': F.softplus(graph.rule_raw_evidence).cpu().numpy(),
                      'class_prior_evidence': F.softplus(graph.prior_raw_evidence).cpu().numpy(),
                      'mean_rule_weights': details['rule_weights'].permute(0, 2, 3, 1)[keep].mean(0).cpu().numpy()}
            for key in ('ground_truth', 'prediction'):
                arrays[key][~v] = 255
            for key in ('input_canonical', 'learned_features', 'evidence', 'probabilities', 'rule_activations', 'rule_weights'):
                arrays[key][:, ~v] = np.nan
            for key in ('vacuity', 'strength', 'total_evidence', 'hand_metres'):
                arrays[key][~v] = np.nan
            np.savez_compressed(folder / 'evidence_maps.npz', **arrays)
    metrics = scores_from_confusion(cm, 3)
    metrics.update(edl_loss=float(np.mean(losses)), valid_pixels=n_pixels, skipped_empty_images=skipped)
    pred_fraction = (cm.sum(0).double() / cm.sum().clamp_min(1)).tolist()
    for name, value in zip(CLASS_NAMES[3], pred_fraction):
        metrics[f'predicted_fraction_{name}'] = float(value)
    usage = {'mean_' + k: (v / n_pixels).tolist() for k, v in totals.items()}
    usage['mean_class_evidence'] = (total_evidence / n_pixels).tolist()
    return metrics, cm, usage

def load_trained_rule_graph(checkpoint_path, stats):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('head_type') != 'bounded_dynamic_rule_graph_v1':
        raise ValueError('Expected a dynamic-rule-graph checkpoint. Old tree heads cannot be loaded into this graph.')
    graph = DynamicRuleGraph().to(DEVICE)
    if checkpoint['graph_config'] != graph.configuration():
        raise ValueError('Graph configuration differs.')
    cnn = make_model(3, (0, 1, 2, 3), stats); load_extractor_weights(cnn, checkpoint, stats)
    graph.load_state_dict(checkpoint['graph'], strict=True)
    return cnn.eval(), graph.eval(), checkpoint

def graph_training_configuration(banks, stats, graph, class_weights):
    return {'backbone_schema': BACKBONE_SCHEMA,
            'hand_input_representation': HAND_INPUT_REPRESENTATION,
            'hand_input_mean': float(stats['hand_input_mean']), 'hand_input_std': float(stats['hand_input_std']),
            'head': graph.configuration(), 'max_epochs': PHASE2_EPOCHS, 'min_epochs': PHASE2_MIN_EPOCHS,
            'patience': PHASE2_PATIENCE, 'warmup': PHASE2_GRAPH_ONLY_EPOCHS,
            'cnn_lr': PHASE2_CNN_LR, 'graph_evidence_lr': GRAPH_EVIDENCE_LR,
            'graph_logic_lr': GRAPH_LOGIC_LR, 'graph_weight_decay': GRAPH_WEIGHT_DECAY,
            'graph_init': [RULE_GRAPH_INITIAL_SLOPE, RULE_GRAPH_INITIAL_GAIN_LOGIT,
                           RULE_GRAPH_EVIDENCE_INIT_STD, RULE_GRAPH_INITIAL_HAND_METRES],
            'class_weights': class_weights.tolist(), 'class_weight_power': CLASS_WEIGHT_POWER,
            'batch_size': BATCH_SIZE, 'seed': SEED,
            'weight_decay': BASE_HP['weight_decay'], 'grad_clip': GRAD_CLIP,
            'alignment': {'nonlinear_cka': NONLINEAR_WEIGHT, 'jrc': JRC_FIDELITY_WEIGHT,
                          'hand': HAND_FIDELITY_WEIGHT, 'phase2_scale': PHASE2_ALIGNMENT_SCALE},
            'segmentation_losses': segmentation_loss_configuration(),
            'evidential_loss': [EDL_DICE_WEIGHT, EDL_WRONG_EVIDENCE_WEIGHT, SMOOTH],
            'mean': stats['mean'].tolist(), 'std': stats['std'].tolist(),
            'train_tiles': [r['tile_id'] for r in banks['train'].records],
            'validation_tiles': [r['tile_id'] for r in banks['validation'].records]}
