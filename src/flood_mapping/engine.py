"""Two-phase training and experiment orchestration for MSCA-EviNet."""

from .common import *

from .data import *

from .models import *

from .losses import *

from .graph import *

@torch.no_grad()
def evaluate_cnn(dataset, model):
    model.eval()
    cm = torch.zeros(3, 3, dtype=torch.long)
    losses = []
    for image, y, valid in DataLoader(dataset, batch_size=1, num_workers=0):
        image, y, valid = image.to(DEVICE), y.to(DEVICE), valid.to(DEVICE)
        logits, _ = model(image)
        if valid.any():
            losses.append(float(multiclass_dice_ce(logits, y, valid)))
            pred = logits.argmax(dim=1)
            truth = y[:, 0]
            mask = valid[:, 0].bool()
            cm += torch.bincount((truth[mask] * 3 + pred[mask]).cpu(),
                                 minlength=9).reshape(3, 3)
    return scores_from_confusion(cm, 3), float(np.mean(losses)) if losses else float('inf')

def train_phase1(banks, stats, run_dir):
    train = ExperimentDataset(banks['train'], 3, (0, 1, 2, 3), stats, augment=True)
    val = ExperimentDataset(banks['validation'], 3, (0, 1, 2, 3), stats, augment=False)
    model = make_model(3, (0, 1, 2, 3), stats)
    weights = [3. if has and frac > 0 else (1. if has else 0.)
               for frac, has in zip(stats['fractions'], stats['has_valid'])]
    sampler = WeightedRandomSampler(weights, len(train), replacement=True,
                                    generator=torch.Generator().manual_seed(SEED))
    loader = DataLoader(train, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_HP['lr'], weight_decay=BASE_HP['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=MIN_LR)
    best = -1.; stalled = 0
    path = run_dir / 'phase1_cnn_best.pt'
    mean, std = stats['mean'].to(DEVICE), stats['std'].to(DEVICE)
    for epoch in range(1, EPOCHS + 1):
        model.train(); sums = []
        for image, y, valid in loader:
            image, y, valid = image.to(DEVICE), y.to(DEVICE), valid.to(DEVICE)
            if not valid.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            logits, four = model(image)
            seg = multiclass_dice_ce(logits, y, valid)
            nonlinear = masked_nonlinear_cka_loss(image, four, valid, mean, std)
            jrc_fidelity, hand_fidelity = physical_feature_fidelity_loss(image, four, valid)
            loss = (seg + NONLINEAR_WEIGHT * nonlinear
                    + JRC_FIDELITY_WEIGHT * jrc_fidelity + HAND_FIDELITY_WEIGHT * hand_fidelity)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite phase-1 loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); sums.append(float(loss.detach()))
        scheduler.step()
        metrics, val_loss = evaluate_cnn(val, model)
        score = metrics['macro_iou']
        print(f'Phase 1 epoch {epoch}: train={np.mean(sums):.4f} valWaterMacroIoU={score:.4f} valLoss={val_loss:.4f}', flush=True)
        if score > best:
            best = score; stalled = 0
            atomic_torch_save(path, {'model': model.state_dict(), 'epoch': epoch,
                                     'validation_water_macro_iou': score})
        else:
            stalled += 1
        if epoch >= PHASE1_MIN_EPOCHS and stalled >= PATIENCE:
            break
    return path

def capture_rng():
    state = {'torch': torch.get_rng_state(), 'python': random.getstate(),
             'numpy': list(np.random.get_state()[1].tolist()),
             'numpy_position': int(np.random.get_state()[2]),
             'numpy_has_gauss': int(np.random.get_state()[3]),
             'numpy_cached_gaussian': float(np.random.get_state()[4])}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state

def restore_rng(state):
    torch.set_rng_state(state['torch'].cpu())
    random.setstate(state['python'])
    np.random.set_state(('MT19937', np.asarray(state['numpy'], dtype=np.uint32),
                         state['numpy_position'], state['numpy_has_gauss'], state['numpy_cached_gaussian']))
    if torch.cuda.is_available() and 'cuda' in state:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])

def train_phase2(banks, stats, run_dir, cnn):
    if not 1 <= PHASE2_MIN_EPOCHS <= PHASE2_EPOCHS or PHASE2_PATIENCE < 1:
        raise ValueError('Invalid graph epoch limits/patience.')
    if not 0 <= PHASE2_GRAPH_ONLY_EPOCHS < PHASE2_EPOCHS:
        raise ValueError('Leave at least one joint training epoch after graph warm-up.')
    train = ExperimentDataset(banks['train'], 3, (0, 1, 2, 3), stats, augment=True)
    val = ExperimentDataset(banks['validation'], 3, (0, 1, 2, 3), stats, augment=False)
    graph = DynamicRuleGraph().to(DEVICE)
    class_weights = class_weights_from_counts(stats['counts'][3]).to(DEVICE)
    print('Evidential CE class weights (background, permanent, flood):',
          [round(x, 3) for x in class_weights.tolist()], flush=True)
    config = graph_training_configuration(banks, stats, graph, class_weights.cpu())
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / 'graph_training_configuration.json'
    if config_path.is_file():
        if json.loads(config_path.read_text())['signature'] != signature:
            raise ValueError('Graph settings/data differ from this RUN_DIR. Choose a new RUN_DIR.')
    else:
        atomic_json(config_path, {'signature': signature, **config})
    evidence_params, logic_params = graph.parameter_groups()
    optimizer = torch.optim.AdamW([
        {'params': evidence_params, 'lr': GRAPH_EVIDENCE_LR, 'weight_decay': GRAPH_WEIGHT_DECAY},
        {'params': logic_params, 'lr': GRAPH_LOGIC_LR, 'weight_decay': GRAPH_WEIGHT_DECAY},
        {'params': cnn.parameters(), 'lr': PHASE2_CNN_LR, 'weight_decay': BASE_HP['weight_decay']}])
    path = run_dir / 'phase2_dynamic_rule_graph_best.pt'
    last_path = run_dir / 'phase2_dynamic_rule_graph_last.pt'
    start = 1; best = -1.; stalled = 0; history = []
    if last_path.is_file():
        state = torch.load(last_path, map_location='cpu', weights_only=True)
        if state.get('signature') != signature or state.get('head_type') != 'bounded_dynamic_rule_graph_v1':
            raise ValueError('Incompatible graph resume checkpoint.')
        load_extractor_weights(cnn, state, stats)
        graph.load_state_dict(state['graph'], strict=True)
        if state['completed']:
            if not path.is_file():
                raise FileNotFoundError(path)
            print('Graph training already completed; loading validation-best model.', flush=True)
            return path
        optimizer.load_state_dict(state['optimizer']); restore_rng(state['rng'])
        start = state['epoch'] + 1; best = state['best_score']; stalled = state['stalled']; history = state['history']
        print(f'Resuming graph training at epoch {start}.', flush=True)
    else:
        if path.is_file():
            raise RuntimeError('Graph best exists without last state. Use a new RUN_DIR.')
        metrics, _, _ = evaluate_rule_graph(val, cnn, graph)
        atomic_torch_save(path, {'cnn': cnn.state_dict(), 'graph': graph.state_dict(),
                                 'head_type': 'bounded_dynamic_rule_graph_v1', 'graph_config': graph.configuration(),
                                 'epoch': 0, 'validation_macro_iou': metrics['macro_iou'], 'signature': signature})
    mean, std = stats['mean'].to(DEVICE), stats['std'].to(DEVICE)
    for epoch in range(start, PHASE2_EPOCHS + 1):
        graph_only = epoch <= PHASE2_GRAPH_ONLY_EPOCHS
        cnn.requires_grad_(not graph_only)
        cnn.eval() if graph_only else cnn.train()
        graph.train()
        generator = torch.Generator().manual_seed(SEED + epoch)
        loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
        losses = []
        for image, y, valid in loader:
            image, y, valid = image.to(DEVICE), y.to(DEVICE), valid.to(DEVICE)
            if not valid.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            if graph_only:
                with torch.no_grad():
                    four = cnn.extract_features(image)
            else:
                four = cnn.extract_features(image)
            loss = evidential_loss(graph(four), y, valid, class_weights)
            if not graph_only:
                nonlinear = masked_nonlinear_cka_loss(image, four, valid, mean, std)
                jrc, hand = physical_feature_fidelity_loss(image, four, valid)
                loss = loss + PHASE2_ALIGNMENT_SCALE * (NONLINEAR_WEIGHT * nonlinear
                                                        + JRC_FIDELITY_WEIGHT * jrc + HAND_FIDELITY_WEIGHT * hand)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite dynamic-rule-graph loss.')
            loss.backward(); nn.utils.clip_grad_norm_(graph.parameters(), GRAD_CLIP)
            if not graph_only:
                nn.utils.clip_grad_norm_(cnn.parameters(), GRAD_CLIP)
            optimizer.step(); losses.append(float(loss.detach()))
        if not losses:
            raise ValueError('No valid training batches.')
        metrics, cm, usage = evaluate_rule_graph(val, cnn, graph, class_weights=class_weights)
        score = metrics['macro_iou']; improved = score > best
        if improved:
            best, stalled = score, 0
        else:
            stalled += 1
        stop = epoch >= PHASE2_MIN_EPOCHS and not graph_only and stalled >= PHASE2_PATIENCE
        completed = stop or epoch == PHASE2_EPOCHS
        history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)),
                        'validation_water_macro_iou': score, 'validation_water_macro_f1': metrics['macro_f1'],
                        'validation_flood_iou': metrics['floodwater_iou'], 'validation_flood_f1': metrics['floodwater_f1'],
                        'pred_frac_background': metrics['predicted_fraction_background'],
                        'pred_frac_permanent': metrics['predicted_fraction_permanent_water'],
                        'pred_frac_flood': metrics['predicted_fraction_floodwater'],
                        'best_macro_iou': best, 'stalled_epochs': stalled, 'extractor_frozen': graph_only})
        state = {'head_type': 'bounded_dynamic_rule_graph_v1', 'signature': signature,
                 'cnn': cnn.state_dict(), 'graph': graph.state_dict(), 'graph_config': graph.configuration(),
                 'epoch': epoch, 'validation_macro_iou': score, 'best_score': best, 'stalled': stalled,
                 'history': history, 'completed': completed, 'optimizer': optimizer.state_dict(), 'rng': capture_rng()}
        if improved:
            atomic_torch_save(path, state)
        atomic_torch_save(last_path, state)
        pd.DataFrame(history).to_csv(run_dir / 'phase2_dynamic_rule_graph_history.csv', index=False)
        ev = usage['mean_class_evidence']
        print(f'Rule graph {epoch}/{PHASE2_EPOCHS}{" [warm-up]" if graph_only else ""}: '
              f'train={np.mean(losses):.4f} val macroIoU={score:.4f} floodIoU={metrics["floodwater_iou"]:.4f} '
              f'best={best:.4f} stalled={stalled}/{PHASE2_PATIENCE} | '
              f'pred%(bg/perm/flood)={100*metrics["predicted_fraction_background"]:.1f}/'
              f'{100*metrics["predicted_fraction_permanent_water"]:.1f}/'
              f'{100*metrics["predicted_fraction_floodwater"]:.1f} | '
              f'mean evidence={ev[0]:.2f}/{ev[1]:.2f}/{ev[2]:.2f}', flush=True)
        if completed:
            break
    return path

def run_all():
    if TASKS != (3,) or INPUTS != {'VV_VH_JRC_HAND': (0, 1, 2, 3)}:
        raise ValueError('Use the three-class four-input configuration.')
    if not 1 <= PHASE1_MIN_EPOCHS <= EPOCHS:
        raise ValueError('Invalid phase-1 minimum epochs.')
    if RULE_GRAPH_MAX_SLOPE <= RULE_GRAPH_INITIAL_SLOPE or RULE_GRAPH_INITIAL_HAND_METRES <= 0:
        raise ValueError('Graph max slope must exceed the initial slope and initial HAND boundary must be positive.')
    seed_everything(); run_dir = Path(RUN_DIR).expanduser().resolve(); run_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(); banks = {split: FeatureBank(rows) for split, rows in records.items()}
    stats = training_statistics(banks['train'])
    print('Dynamic graph: 16 fixed nodes; 6 pair rules + 3 four-feature rules; float32.', flush=True)
    cnn = make_model(3, (0, 1, 2, 3), stats)
    last_path = run_dir / 'phase2_dynamic_rule_graph_last.pt'
    if last_path.is_file():
        print('An existing graph run will be resumed or reused.', flush=True)
    elif EXTRACTOR_INIT_CHECKPOINT is not None and Path(EXTRACTOR_INIT_CHECKPOINT).is_file():
        load_extractor_weights(cnn, torch.load(EXTRACTOR_INIT_CHECKPOINT, map_location='cpu', weights_only=True), stats)
        print(f'Reused aligned CNN features from {EXTRACTOR_INIT_CHECKPOINT}; graph head starts new.', flush=True)
    else:
        p1 = Path(PHASE1_INIT_CHECKPOINT) if PHASE1_INIT_CHECKPOINT is not None else run_dir / 'phase1_cnn_best.pt'
        if PHASE1_INIT_CHECKPOINT is not None and not p1.is_file():
            raise FileNotFoundError(p1)
        if not p1.is_file():
            p1 = train_phase1(banks, stats, run_dir)
        load_extractor_weights(cnn, torch.load(p1, map_location='cpu', weights_only=True), stats)
    best_path = train_phase2(banks, stats, run_dir, cnn)
    cnn, graph, checkpoint = load_trained_rule_graph(best_path, stats)
    metrics_by_split = {}; table = []; validation_usage = None
    for split in ('validation', 'test'):
        dataset = ExperimentDataset(banks[split], 3, (0, 1, 2, 3), stats, False)
        save_dir = run_dir / 'test_maps' if split == 'test' and SAVE_TEST_MAPS else None
        metrics, cm, usage = evaluate_rule_graph(dataset, cnn, graph, save_dir)
        metrics_by_split[split] = metrics
        if split == 'validation':
            validation_usage = usage
        atomic_json(run_dir / f'{split}_metrics.json', metrics)
        atomic_json(run_dir / f'{split}_rule_usage.json', usage)
        pd.DataFrame(cm.numpy(), index=CLASS_NAMES[3], columns=CLASS_NAMES[3]).to_csv(
            run_dir / f'{split}_confusion.csv', index_label='true/predicted')
        table.append({'split': split, 'floodwater_IoU_percent': 100 * metrics['floodwater_iou'],
                      'floodwater_F1_percent': 100 * metrics['floodwater_f1'],
                      'water_macro_IoU_percent': 100 * metrics['macro_iou'],
                      'water_macro_F1_percent': 100 * metrics['macro_f1']})
    export_dynamic_rule_graph(graph, run_dir / 'rule_graph_explanations', validation_usage)
    frame = pd.DataFrame(table); frame.to_csv(run_dir / 'final_metrics.csv', index=False); print(frame.to_string(index=False))
    atomic_json(run_dir / 'model_manifest.json', {
        'architecture': 'Local MSCA-EviNet -> four aligned features -> bounded dynamic rule DAG',
        'backbone_schema': BACKBONE_SCHEMA,
        'segmentation_losses': segmentation_loss_configuration(),
        'hand_input_representation': HAND_INPUT_REPRESENTATION,
        'backbone_hand_input': 'original metres standardized with TRAIN raw-HAND statistics',
        'downstream_hand_features_and_losses': 'original logarithmic transformations retained',
        'graph': graph.configuration(), 'best_graph_checkpoint': str(best_path), 'best_epoch': checkpoint['epoch'],
        'extractor_initialization': str(EXTRACTOR_INIT_CHECKPOINT) if EXTRACTOR_INIT_CHECKPOINT is not None else None,
        'classes': list(CLASS_NAMES[3]), 'max_conditions_per_rule': 4,
        'rule_semantics': 'Exact soft sigmoid predicates; additive nonnegative class evidence contributions. Fixed topology; input-dependent rule weights.',
        'uncertainty': 'Dirichlet alpha=evidence+1; model-implied uncertainty requires calibration/evaluation.',
        'target_definition': 'JRC-assisted subclassing of original binary water labels; not independent three-class reference labels.'})
    print(f'Completed. Checkpoint, rule conditions, diagrams and metrics: {run_dir}', flush=True)
    return {'run_dir': run_dir, 'checkpoint': best_path, 'cnn': cnn, 'graph': graph,
            'stats': stats, 'metrics': metrics_by_split, 'test_maps_dir': run_dir / 'test_maps'}
