"""绘制预训练必要性消融与 10% 少样本对照微调曲线（宋体、黑色、Matplotlib 默认配色）。"""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_font import apply_report_font

apply_report_font()

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'


def read_history(folder):
    return json.loads((folder / 'results' / 'finetune_history.json').read_text(encoding='utf-8'))[1:]


def main():
    OUT.mkdir(exist_ok=True)
    panels = [
        (
            '100% training data (4,125 SMS)',
            [
                (ROOT / 'improvements' / 'rope_h4', 'Pretrained'),
                (ROOT / 'pretrain_ablation' / 'scratch_100', 'Scratch'),
            ],
            [5, 10, 15, 20],
        ),
        (
            '10% training data (412 SMS)',
            [
                (ROOT / 'pretrain_ablation' / 'pretrained_10', 'Pretrained'),
                (ROOT / 'pretrain_ablation' / 'scratch_10', 'Scratch'),
            ],
            [10, 20, 30, 40, 50],
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.4))
    for row_idx, (title, entries, xticks) in enumerate(panels):
        ax_loss, ax_acc = axes[row_idx]
        for i, (folder, label) in enumerate(entries):
            h = read_history(folder)
            x = [r['epoch'] for r in h]
            for split, suffix, style in [('train', 'train', '--'), ('val', 'val', '-')]:
                ax_loss.plot(x, [r[split]['loss'] for r in h], color=f'C{i}',
                             linestyle=style, label=f'{label} {suffix}')
                ax_acc.plot(x, [100 * r[split]['accuracy'] for r in h], color=f'C{i}',
                            linestyle=style)
        ax_loss.set_ylabel('Cross-entropy loss')
        ax_acc.set_ylabel('Accuracy (%)')
        ax_loss.set_title(title, fontsize=10)
        ax_acc.set_title(title, fontsize=10)
        ax_loss.legend(ncol=2, fontsize=8.5)
        for ax in (ax_loss, ax_acc):
            ax.set_xlabel('Epoch')
            ax.set_xticks(xticks)

    fig.tight_layout()
    path = OUT / 'pretrain_ablation_finetune.png'
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(path)


if __name__ == '__main__':
    main()
