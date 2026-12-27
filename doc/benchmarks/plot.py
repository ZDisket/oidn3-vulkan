# SPDX-License-Identifier: Apache-2.0

"""Render the README charts from the RTX 5090 benchmark summaries with Matplotlib."""

import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Patch

root = Path(__file__).resolve().parent
with (root / 'rtx-5090.csv').open(encoding='utf-8') as stream:
  times = {(row['output'], int(row['upscale']), row['model']): float(row['median_ms'])
           for row in csv.DictReader(stream)}


def chart(dark, title, models, height):
  bg, ink, muted, line = (('#111b29', '#f3f7ff', '#b4c2d6', '#304054') if dark else
                          ('#f4f7fc', '#102441', '#425570', '#d5dfea'))
  colors = dict(zip(('Full', 'Y05', 'OIDN3 Pruned'), ('#90afff', '#ffc171', '#4ee0c1') if dark else
                    ('#4b6cce', '#db892d', '#008872')))
  fig = Figure(figsize=(10, height), dpi=180, facecolor='none')
  fig.add_artist(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=0.16',
                                mutation_scale=0.1, mutation_aspect=10 / height,
                                transform=fig.transFigure, color=bg, linewidth=0, zorder=-1))
  fig.text(0.04, 1 - 0.40 / height, title, size=17, weight='bold', color=ink)
  fig.text(0.04, 1 - 0.70 / height, 'RTX 5090   /   Median GPU time (ms)   /   Lower is better',
           size=11, color=muted)
  handles = [Patch(facecolor=colors[model], label=model) for model in models]
  fig.legend(handles=handles, loc='center right', bbox_to_anchor=(0.96, 1 - 0.41 / height),
             ncol=len(models), frameon=False, borderaxespad=0, borderpad=0, columnspacing=1.1,
             handlelength=0.9, handletextpad=0.5, labelcolor=ink, prop={'size': 12, 'weight': 'bold'})
  ax = fig.subplots()
  ax.set_frame_on(False)
  ax.set_axisbelow(True)
  ax.tick_params(length=0, labelsize=11, colors=muted, pad=8)
  return fig, ax, colors, ink, line


def by_resolution(dark):
  models = ('Full', 'Y05', 'OIDN3 Pruned')
  fig, ax, colors, ink, line = chart(dark, '2× upscaling by output resolution', models, 4.6)
  fig.subplots_adjust(left=0.065, right=0.975, bottom=0.13, top=0.785)
  ax.set(xlim=(-0.5, 2.5), ylim=(0, 5), yticks=range(6))
  ax.set_xticks(range(3), ('1080p', '1440p', '4K UHD'), size=12, weight='bold', color=ink)
  ax.grid(axis='y', color=line, linewidth=0.8)
  sizes = ('1920x1080', '2560x1440', '3840x2160')
  for offset, model in enumerate(models, -1):
    values = [times[size, 2, model] for size in sizes]
    bars = ax.bar([i + 0.27 * offset for i in range(3)], values, width=0.224, color=colors[model])
    ax.bar_label(bars, fmt='%.3f', padding=4, color=ink, size=10.5, weight='bold')
  return fig


def by_upscale(dark):
  models = ('Full', 'OIDN3 Pruned')
  fig, ax, colors, ink, line = chart(dark, '1080p output by input resolution', models, 3.9)
  fig.subplots_adjust(left=0.226, right=0.935, bottom=0.13, top=0.75)
  ax.set(xlim=(0, 1.32), ylim=(2.5, -0.5), xticks=[i / 5 for i in range(7)], yticks=[])
  ax.grid(axis='x', color=line, linewidth=0.8)
  for i, size in enumerate(('1920 × 1080', '960 × 540', '640 × 360')):
    ax.text(-0.262, i, f'{i + 1}×', transform=ax.get_yaxis_transform(), va='center',
            size=13, weight='bold', color=ink)
    ax.text(-0.027, i, size, transform=ax.get_yaxis_transform(), ha='right', va='center',
            size=11, color=ink)
  for j, model in enumerate(models):
    values = [times['1920x1080', scale, model] for scale in (1, 2, 3)]
    bars = ax.barh([i + (j - 0.5) * 0.36 for i in range(3)], values, height=0.29, color=colors[model])
    ax.bar_label(bars, fmt='%.3f', padding=5, color=ink, size=11, weight='bold')
  return fig


if __name__ == '__main__':
  for theme in ('light', 'dark'):
    for name, render in (('resolution', by_resolution), ('upscale', by_upscale)):
      render(theme == 'dark').savefig(root / f'{name}-{theme}.png')
