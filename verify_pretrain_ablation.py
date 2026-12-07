"""核对预训练消融实验的数据完整性、初始权重一致性、验证集选型与 CPU 重载预测。"""
import hashlib
import json
from pathlib import Path
import torch
import train
from model import load_model
from pretrain_ablation import DATA, OUT, REF, VARIANTS, build_subset, read, write


def state_equal(path_a, path_b):
    a = torch.load(path_a, map_location='cpu', weights_only=True)['state']
    b = torch.load(path_b, map_location='cpu', weights_only=True)['state']
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def main():
    torch.set_num_threads(4)
    train.DEVICE = 'cpu'

    settings = read(OUT / 'settings.json')
    for name, expected in settings['data_sha256'].items():
        actual = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        assert actual == expected, f'Data hash mismatch: {name}'

    full_train = read(DATA / 'sms_train.json')
    sub_train = read(OUT / 'sms_train_10pct.json')
    assert sub_train == build_subset(full_train, fraction=0.1, seed=2026)

    train_prompts = {train.prompt_for(r['text']) for r in full_train}
    sub_prompts = {train.prompt_for(r['text']) for r in sub_train}
    val_prompts = {train.prompt_for(r['text']) for r in read(DATA / 'sms_val.json')}
    test_prompts = {train.prompt_for(r['text']) for r in read(DATA / 'sms_test.json')}
    assert sub_prompts <= train_prompts
    assert not (sub_prompts & val_prompts) and not (sub_prompts & test_prompts)

    assert state_equal(OUT / 'scratch_100/weights/start.pt', REF / 'weights/initial.pt')
    assert state_equal(OUT / 'scratch_10/weights/start.pt', REF / 'weights/initial.pt')
    assert state_equal(OUT / 'pretrained_10/weights/start.pt', REF / 'weights/pretrained.pt')

    test_rows = read(DATA / 'sms_test.json')
    test_ts = train.sms_tensors(test_rows)
    checks = []
    for name, spec in VARIANTS.items():
        folder = OUT / name
        hist = read(folder / 'results/finetune_history.json')
        ft = read(folder / 'results/finetune_metrics.json')
        assert len(hist) == spec['epochs'] + 1
        assert min(hist[1:], key=lambda r: r['val']['loss'])['epoch'] == ft['best_epoch']

        model = load_model(folder / 'weights/finetuned.pt', 'cpu')
        assert sum(p.numel() for p in model.parameters()) == 628226
        metrics, pred, raw = train.sms_eval(model, test_ts, return_predictions=True)
        saved = read(folder / 'results/test_predictions.json')
        matches = sum(p == r['prediction'] for p, r in zip(pred, saved))
        assert matches == len(saved) == 517
        for key in ('accuracy', 'spam_precision', 'spam_recall', 'spam_f1'):
            assert abs(metrics[key] - ft['test'][key]) < 1e-12
        assert abs(metrics['loss'] - ft['test']['loss']) < 1e-4
        checks.append({
            'name': name,
            'cpu_prediction_matches': matches,
            'selected_epoch': ft['best_epoch'],
            'cpu_loss': metrics['loss'],
            'gpu_loss': ft['test']['loss'],
        })

    result = {
        'data_hashes_match': True,
        'subset_from_train_only': True,
        'initial_weights_verified': True,
        'validation_selection_verified': True,
        'reload_checks': checks,
    }
    write(OUT / 'verification.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
