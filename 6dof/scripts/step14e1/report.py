"""Post-freeze aggregation, paired effects, held-out reprojection CDFs and paper tables."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import DR, FIG, R, W, read

ORDER = [f'{z}-{x}{y}' for x in 'AB' for y in range(4) for z in 'FJ'] + [
    'E0-F', 'Oracle-F', 'E1n-F', 'E1n-J', 'E2-F', 'E2-J', 'E3b-F', 'E3b-J', 'E3c-F', 'E3c-J',
    'E4b-F', 'E4-F', 'E4-J', 'E4K-F', 'E4K-J', 'E5a-F', 'E5b-F', 'E5c-F', 'E5d-F', 'E5e-F']
STAGES = ('base', 'refined', 'high')
PAIRS = [
    ('F-A0', 'E1n-F'), ('J-A0', 'E1n-J'), ('F-A0', 'E2-F'), ('J-A0', 'E2-J'),
    ('F-B0', 'E2-F'), ('J-B0', 'E2-J'), ('E1n-F', 'E2-F'), ('E1n-J', 'E2-J'),
    ('E2-F', 'E3b-F'), ('E2-J', 'E3b-J'), ('E2-F', 'E3c-F'), ('E2-J', 'E3c-J'),
    ('E3b-F', 'E4b-F'), ('E4b-F', 'E4-F'), ('E3b-F', 'E4-F'), ('E2-F', 'E4-F'), ('E2-J', 'E4-J'),
    ('E3c-F', 'E4K-F'), ('E3c-J', 'E4K-J'), ('E4-F', 'E4K-F'), ('E2-F', 'E5a-F'),
    ('E5a-F', 'E5b-F'), ('E5b-F', 'E5c-F'), ('E5c-F', 'E5d-F'), ('E5d-F', 'E5e-F'),
    ('E5b-F', 'E5e-F'), ('E5a-F', 'E5e-F'), ('E5a-F', 'E0-F'), ('E0-F', 'Oracle-F')]
PAIRS += [(p + '-F', p + '-J') for p in ('E1n', 'E2', 'E3b', 'E3c', 'E4', 'E4K')]
METRICS = ['psnr', 'ssim', 'lpips', 'alpha_mean', 'alpha_gt_half']


def prefix(name):
    return 'history_' + name if name[:2] in ('J-', 'F-') else name


def collect():
    history = pd.read_csv(DR / 'summary.csv').set_index('method')
    scores, samples = [], []
    for name in ORDER:
        p = prefix(name)
        df = pd.read_csv(R / f'{p}_summary.csv')
        frames = pd.read_csv(R / f'{p}_frames.csv')
        audit = read(R / f'{p}_audit.json')
        assert audit['frozen'] and not audit['failures'] and audit['rows'] == len(frames)
        assert (frames.status == 'ok').all() and (frames.method == name).all()
        for row in df.itertuples():
            part = frames[frames.resolution == row.resolution]
            for protocol, pre, size in [('TRAIN', 'train_', 210), (row.protocol, '', 45)]:
                sub = part[part.protocol == protocol]
                assert len(sub) == sub.frame.nunique() == size
                for key in METRICS:
                    np.testing.assert_allclose(sub[key].mean(), getattr(row, pre + key), atol=1e-10)
                for key in ('blank', 'low'):
                    assert sub[key].sum() == getattr(row, pre + key)
        samples.append(frames[frames.split == 'val'])
        meta = (history.loc[name].to_dict() | dict(steps=3000, gaussians=24000)
                if name in history.index else read(R / f'{name}_fit.json'))
        for k in ('steps', 'gaussians', 'train_seconds', 'peak_mib'):
            df[k] = meta[k]
        df['eval_seconds_all'] = audit['duration_s']
        df['eval_peak_mib'] = audit['peak_mib']
        scores.append(df)
    s = pd.concat(scores, ignore_index=True)
    v = pd.concat(samples, ignore_index=True)
    geom = pd.concat([pd.read_csv(R / f'geometry_{k}.csv') for k in STAGES])
    assert len(geom) == 144 and len(s) == 156 and len(v) == 7020
    s = s.merge(geom[geom.part == 'hold'].drop(columns='part'), on='method', validate='m:1', how='left')
    assert s.median_px.notna().all()
    s.to_csv(R / 'summary.csv', index=False)
    tab = s[s.protocol == 'P2'].copy()
    for key in ('P0', 'P1', 'P2_shared'):
        comp = s[s.protocol == key].set_index(['method', 'resolution']).psnr
        tab[key + '_psnr'] = comp.reindex(pd.MultiIndex.from_frame(tab[['method', 'resolution']])).values
    tracks = v[v.protocol == 'P2'].pivot_table(index=['method', 'resolution'], columns='trajectory', values='psnr')
    tab = tab.join(tracks, on=['method', 'resolution'])
    tab.to_csv(R / 'ablation.csv', index=False)
    return tab, v


def pair_effects(frames):
    groups = {(a, b, c): rows.set_index(['trajectory', 'frame']).sort_index()
              for (a, b, c), rows in frames.groupby(['method', 'resolution', 'protocol'])}
    out = []

    def compare(a, b, res, p, q):
        x = groups[a, res, p]
        y = groups[b, res, q]
        assert x.index.equals(y.index) and len(x) == 45
        delta = y[METRICS] - x[METRICS]
        row = dict(before=a, after=b, resolution=res, protocol_before=p, protocol_after=q,
                   psnr_wins=int((delta.psnr > 0).sum()), psnr_median=delta.psnr.median(),
                   **delta.mean().to_dict(), **delta.psnr.groupby(level=0).mean().to_dict())
        out.append(row)

    for a, b in PAIRS:
        for res in ('160x120', '640x480'):
            for p in ('P0', 'P1', 'P2', 'P2_shared'):
                if (a, res, p) in groups and (b, res, p) in groups:
                    compare(a, b, res, p, p)
    for a in ORDER:
        for p in ('P0', 'P1', 'P2_shared'):
            compare(a, a, '160x120', p, 'P2')
    pd.DataFrame(out).to_csv(R / 'comparisons.csv', index=False)


def reprojection(tab):
    held = {}
    for group in STAGES:
        with np.load(W / f'errors_{group}.npz') as src:
            held.update(dict(src))
    for name, row in tab[tab.resolution == '160x120'].set_index('method').iterrows():
        x = held[name]
        assert len(x) == row.associations and np.isfinite(x).sum() == row.valid
        np.testing.assert_allclose(np.nanpercentile(x, [50, 90]), [row.median_px, row.p90_px], atol=1e-5)
    with plt.rc_context({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.25), sharey=True, layout='constrained')
        colors = ['#344258', '#24689A', '#B24C25', '#00796F', '#894999']
        panels = [('A   Inference and sensor calibration', ['F-A0', 'E2-F', 'E3b-F', 'E3c-F', 'E5a-F']),
                  ('B   Visual refinement and reference', ['E2-F', 'E4b-F', 'E4-F', 'E4K-F', 'Oracle-F'])]
        for ax, (title, runs) in zip(axes, panels):
            for i, name in enumerate(runs):
                values = held[name]
                finite = np.sort(values[np.isfinite(values)])
                ax.plot(finite, np.arange(1, len(finite) + 1) / len(values), color=colors[i],
                        linestyle=['-', '--', '-', '-.', ':'][i], label=name, lw=1.6)
            ax.set_xscale('log')
            ticks = [.05, .2, 1, 5, 20, 100]
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.set(xlim=(.05, 100), ylim=(0, 1.01), xlabel='Bidirectional mean error (px)')
            ax.axvline(5, color='#777777', lw=.7, ls=':')
            ax.set_title(title, fontsize=9, loc='left', fontweight='bold')
            ax.set_axisbelow(True)
            ax.grid(color='#DEE5EB', lw=.5)
            ax.legend(loc='lower right', fontsize=7, frameon=False)
        axes[0].set_ylabel('Fraction of all 13,453 held-out TRAIN matches')
        fig.supxlabel('Fixed cameras at 160 × 120    /    Invalid projections count against coverage',
                      fontsize=8, color='#344258')
        for suffix in ('pdf', 'png'):
            fig.savefig(FIG / f'09_reprojection.{suffix}', dpi=320, bbox_inches='tight')
        plt.close(fig)


def publish(tab):
    latex = ['% Requires booktabs. Mean of all 45 validation images, including low-coverage frames.']
    md = ['# 统一消融表', '', 'P2 使用所有 TRAIN 中心一次对齐。共享列为同族 P2_shared。'
          '原生评测只执行 P2 和共享协议。空白计入低覆盖，覆盖率指平均 Alpha 至少为 0.1 的帧占比。'
          '各列使用对应分辨率，几何残差统一在 160×120 计算。', '',
          '[完整 156 行](summary.csv) · [P2 全指标](ablation.csv) · [逐帧配对差值统计](comparisons.csv)'
          ' · [LaTeX](paper_tables.tex)' + (' · [诊断报告](diagnosis.md)' if (R / 'diagnosis.md').exists() else ''), '']
    for size in ('160x120', '640x480'):
        x = tab[tab.resolution == size]
        md.extend([f'## {size}', '',
                   '|组别|TRAIN|P0|P1|P2|共享|SSIM|LPIPS|Alpha|覆盖率|空白/低|ATE m|旋转 °|006|008|013|',
                   '|---|' + '---:|' * 15])
        fmt = lambda v: f'{v:.3f}' if np.isfinite(v) else '—'
        for r in x.itertuples():
            md.append(f'|{r.method}|{r.train_psnr:.3f}|{fmt(r.P0_psnr)}|{fmt(r.P1_psnr)}|{r.psnr:.3f}|'
                      f'{r.P2_shared_psnr:.3f}|{r.ssim:.4f}|{r.lpips:.4f}|{r.alpha_mean:.3f}|'
                      f'{100*r.covered_fraction:.1f}%|{r.blank}/{r.low}|{r.ate:.3f}|{r.rot_rmse:.2f}|'
                      f'{r.traj_006:.2f}|{r.traj_008:.2f}|{r.traj_013:.2f}|')
        md.append('')
        for tag, group in x.groupby(x.method.isin(ORDER[:16]), sort=False):
            caption = 'Frozen Step14D' if tag else 'Step14E-1'
            latex.extend([r'\begin{table*}[t]', r'\centering\footnotesize',
                          r'\caption{' + caption + ' on office 2 at ' + size.replace('x', r'$\times$') +
                          r'. P2 uses one TRAIN similarity per model. Shared uses a family reference. '
                          r'ATE is in metres. Coverage is the percentage of frames with mean $\alpha\geq 0.1$.}',
                          r'\setlength{\tabcolsep}{3.4pt}', r'\begin{tabular}{lrrrrrrrrrr}', r'\toprule',
                          r'Run & Steps & Gaussians & TRAIN & P2 & Shared & SSIM & LPIPS & ATE & Cov. & Blank \\',
                          r'\midrule'])
            for r in group.itertuples():
                latex.append(f'{r.method} & {r.steps} & {r.gaussians} & {r.train_psnr:.2f} & {r.psnr:.2f} & '
                             f'{r.P2_shared_psnr:.2f} & {r.ssim:.4f} & {r.lpips:.4f} & {r.ate:.3f} & '
                             f'{r.covered_fraction*100:.1f} & {r.blank}' + r' \\')
            latex.extend([r'\bottomrule', r'\end{tabular}', r'\end{table*}', ''])
    (R / 'paper_tables.tex').write_text('\n'.join(latex))
    (R / 'tables.md').write_text('\n'.join(md))


if __name__ == '__main__':
    table, validation = collect()
    pair_effects(validation)
    reprojection(table)
    publish(table)
