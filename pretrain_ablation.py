"""预训练必要性消融与 10% 少样本对照实验（固定 RoPE 4 头主干）。"""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import platform
import random
import time
import torch
from torch.nn import functional as F
import train
from model import load_model, save_model

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'pretrain_ablation'
REF = ROOT / 'improvements' / 'rope_h4'

VARIANTS = {
    'scratch_100': dict(init='initial', fraction=1.0, epochs=20),
    'pretrained_10': dict(init='pretrained', fraction=0.1, epochs=50),
    'scratch_10': dict(init='initial', fraction=0.1, epochs=50),
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def build_subset(train_rows, fraction=0.1, seed=2026):
    """仅从 sms_train.json 按类别分层抽取固定子集，不触碰验证或测试集。"""
    rng = random.Random(seed)
    subset = []
    for label in (0, 1):
        group = [r for r in train_rows if r['label'] == label]
        rng.shuffle(group)
        k = max(1, int(round(len(group) * fraction)))
        subset.extend(group[:k])
    rng.shuffle(subset)
    return subset


def run_finetune(name, spec, train_rows, val_rows, test_rows):
    folder = OUT / name
    res_dir, w_dir = folder / 'results', folder / 'weights'
    res_dir.mkdir(parents=True, exist_ok=True)
    w_dir.mkdir(parents=True, exist_ok=True)
    if (res_dir / 'finetune_metrics.json').exists():
        print('SKIP_EXISTING', name, flush=True)
        return

    src_weight = REF / 'weights' / ('pretrained.pt' if spec['init'] == 'pretrained' else 'initial.pt')
    train.seed_all(43)
    model = load_model(src_weight, train.DEVICE)
    save_model(model, w_dir / 'start.pt')

    ts_train = train.sms_tensors(train_rows)
    ts_val = train.sms_tensors(val_rows)
    ts_test = train.sms_tensors(test_rows)

    opt = torch.optim.Adam(model.parameters(), lr=train.SETTINGS['finetune_lr'])
    rng = torch.Generator().manual_seed(43)

    env = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'device': train.DEVICE,
        'gpu': torch.cuda.get_device_name(0) if train.DEVICE == 'cuda' else None,
        'parameters': sum(p.numel() for p in model.parameters()),
        'config': asdict(model.cfg),
        'variant': name,
        'init_source': str(src_weight.relative_to(ROOT)).replace('\\', '/'),
        'train_fraction': spec['fraction'],
        'train_samples': len(train_rows),
        'train_ham': sum(r['label'] == 0 for r in train_rows),
        'train_spam': sum(r['label'] == 1 for r in train_rows),
        'finetune_epochs': spec['epochs'],
        'finetune_lr': train.SETTINGS['finetune_lr'],
        'batch_size': train.SETTINGS['batch_size'],
        'seed': 43,
    }
    write(res_dir / 'environment.json', env)

    history = [{'epoch': 0, 'train': train.sms_eval(model, ts_train), 'val': train.sms_eval(model, ts_val)}]
    best = float('inf')
    best_epoch = 0
    t0 = time.perf_counter()
    print(name, 'epoch=0', json.dumps(history[-1]['val']), flush=True)

    for epoch in range(1, spec['epochs'] + 1):
        model.train()
        order = torch.randperm(len(train_rows), generator=rng)
        for start in range(0, len(order), train.SETTINGS['batch_size']):
            ids = order[start:start + train.SETTINGS['batch_size']]
            logits, y = train.batch_logits(model, ts_train, ids)
            loss = F.cross_entropy(logits, y + ord('0'))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        tr, va = train.sms_eval(model, ts_train), train.sms_eval(model, ts_val)
        history.append({'epoch': epoch, 'train': tr, 'val': va})
        write(res_dir / 'finetune_history.json', history)
        if va['loss'] < best:
            best, best_epoch = va['loss'], epoch
            save_model(model, w_dir / 'finetuned.pt')
        if epoch % 5 == 0 or epoch == 1 or epoch == spec['epochs']:
            print(name, f'epoch={epoch}', json.dumps({'val_loss': round(va['loss'], 4),
                  'val_acc': round(va['accuracy'], 4), 'val_f1': round(va['spam_f1'], 4)}), flush=True)

    elapsed = time.perf_counter() - t0
    best_model = load_model(w_dir / 'finetuned.pt', train.DEVICE)
    start_model = load_model(w_dir / 'start.pt', train.DEVICE)
    test_res, pred, raw = train.sms_eval(best_model, ts_test, return_predictions=True)
    labels = [r['label'] for r in test_rows]
    metrics = {
        'best_epoch': best_epoch,
        'epochs_run': spec['epochs'],
        'seconds': elapsed,
        'train': train.sms_eval(best_model, ts_train),
        'val': train.sms_eval(best_model, ts_val),
        'test': test_res,
        'before_test': train.sms_eval(start_model, ts_test),
        'majority_test': train.scores(labels, [0] * len(labels)),
        'decision_rule': '选答案位置输出的字符0和1中分数较大者；同时记录不限制词表时的原始首字符准确率',
    }
    write(res_dir / 'finetune_metrics.json', metrics)
    predictions = [
        dict(index=i, **r, prediction=pred[i], raw_character=chr(raw[i]) if raw[i] < 128 else '?')
        for i, r in enumerate(test_rows)
    ]
    write(res_dir / 'test_predictions.json', predictions)
    examples = []
    for label in (0, 1):
        examples.extend([r for r in predictions if r['label'] == label][:3])
    write(res_dir / 'classification_examples.json', examples)
    print('VARIANT_DONE', name, json.dumps({
        'best_epoch': best_epoch,
        'val_loss': round(metrics['val']['loss'], 4),
        'val_acc': round(metrics['val']['accuracy'], 4),
        'test_acc': round(test_res['accuracy'], 4),
        'test_p': round(test_res['spam_precision'], 4),
        'test_r': round(test_res['spam_recall'], 4),
        'test_f1': round(test_res['spam_f1'], 4),
        'seconds': round(elapsed, 1),
    }), flush=True)


def summarize():
    rows = []
    entries = [
        ('pretrained_100', REF / 'results', dict(init='pretrained', fraction=1.0, epochs=20)),
        ('scratch_100', OUT / 'scratch_100' / 'results', VARIANTS['scratch_100']),
        ('pretrained_10', OUT / 'pretrained_10' / 'results', VARIANTS['pretrained_10']),
        ('scratch_10', OUT / 'scratch_10' / 'results', VARIANTS['scratch_10']),
    ]
    for name, folder, spec in entries:
        if (folder / 'finetune_metrics.json').exists():
            ft = read(folder / 'finetune_metrics.json')
            rows.append({
                'name': name,
                'init': spec['init'],
                'train_fraction': spec['fraction'],
                'epochs_run': spec['epochs'],
                'parameters': 628226,
                'finetune': ft,
            })
    write(OUT / 'comparison.json', {
        'design': '固定 RoPE 4 头字符级主干，分别在 100% 和 10% 训练短信上对比预训练后微调与随机初始化直接微调。',
        'reference_model': 'improvements/rope_h4 (RoPE, 4 heads, width 128, 3 blocks, 628,226 params)',
        'selection': '各组均在完整验证集（516 条）按最小交叉熵损失选取权重，再评估完整测试集（517 条）。',
        'models': rows,
    })


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=['all', *VARIANTS], default='all')
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)

    full_train = read(DATA / 'sms_train.json')
    val_rows = read(DATA / 'sms_val.json')
    test_rows = read(DATA / 'sms_test.json')

    subset_path = OUT / 'sms_train_10pct.json'
    if subset_path.exists():
        sub_train = read(subset_path)
    else:
        sub_train = build_subset(full_train, fraction=0.1, seed=2026)
        write(subset_path, sub_train)

    files = [DATA / n for n in ('lm_train.txt', 'lm_val.txt', 'lm_test.txt',
                                'sms_train.json', 'sms_val.json', 'sms_test.json')]
    write(OUT / 'settings.json', {
        'backbone': 'RoPE 4 头字符级 GPT（628,226 参数）',
        'reference_100pct': '复用已完成的 improvements/rope_h4 微调记录',
        'subset_seed': 2026,
        'subset_10pct': {
            'total': len(sub_train),
            'ham': sum(r['label'] == 0 for r in sub_train),
            'spam': sum(r['label'] == 1 for r in sub_train),
        },
        'finetune_lr': train.SETTINGS['finetune_lr'],
        'batch_size': train.SETTINGS['batch_size'],
        'finetune_seed': 43,
        'variants': VARIANTS,
        'data_sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    })

    targets = list(VARIANTS) if args.variant == 'all' else [args.variant]
    for name in targets:
        spec = VARIANTS[name]
        rows = full_train if spec['fraction'] == 1.0 else sub_train
        run_finetune(name, spec, rows, val_rows, test_rows)
    summarize()


if __name__ == '__main__':
    main()
