#!/usr/bin/env python3
"""Paper-1 RQ3 figure: resolved/100 vs charged tokens per solve (log x),
18 metered local pairings + frontier reference points (OpenHands
with Claude 4 Sonnet / GPT-5, official leaderboard runs; tokens
ESTIMATED from message text plus tool-call names/arguments, chars/4 replay).
Frontier coordinates come from the validated per-run estimate file, not
hardcoded historical constants. Compact harness labels:
OC = OpenCode; OH = OpenHands; mini-SWE = mini-SWE-agent; SWE-agent;
ACR = AutoCodeRover; Agentless is written in full.
"""
import argparse
import csv, os, collections, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7.5, 'axes.linewidth': 0.6,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
from matplotlib.lines import Line2D
from matplotlib.text import Text
from frontier_estimate import validate_packaged

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join(ROOT, 'data')
AG = ['opencode', 'openhands', 'mini-swe-agent', 'sweagent', 'acr', 'agentless']
MCOL = {'qwen': '#2a78d6', 'glm': '#8a6d1f', 'devstral': '#eb6834'}
MLAB = {'qwen': 'Qwen3-Coder', 'glm': 'GLM-4.7-F', 'devstral': 'Devstral-S'}
MMARK = {'qwen': 'o', 'glm': 's', 'devstral': '^'}
SHORT = {'opencode': 'OC', 'openhands': 'OH', 'mini-swe-agent': 'mini-SWE',
         'sweagent': 'SWE-agent', 'acr': 'ACR', 'agentless': 'Agentless'}

solved = collections.Counter()
for r in csv.DictReader(open(os.path.join(REL, 'solve_matrix_100.csv'))):
    if r['agent'] in AG and r['solved'] == '1':
        solved[(r['model'], r['agent'])] += 1
TOK = {}
REPORTED_SOLVES = {}
for r in csv.DictReader(open(os.path.join(REL, 'cell_summary.csv'))):
    if r['agent'] not in AG or not r['tokens_per_solve_M'] or 'metering lost' in r['note']:
        continue
    TOK[(r['model'], r['agent'])] = float(r['tokens_per_solve_M'])
    REPORTED_SOLVES[(r['model'], r['agent'])] = int(r['resolved_100'])

expected_cells = {(m, a) for m in MCOL for a in AG}
assert set(TOK) == expected_cells, 'Expected all 18 metered paper pairings'
assert all(solved[cell] == REPORTED_SOLVES[cell] for cell in expected_cells), \
    'Solve matrix and cell summary disagree'

# Plot at the documented two-decimal precision; retain full precision in JSON.
frontier = validate_packaged()
FRONTIER = [('OH$\\times$' + item['model'],
             round(item['estimated_M_tokens_per_solve'], 2), item['resolved'])
            for item in frontier['submissions']]

fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.set_axisbelow(True)
OFF = {  # (dx points, dy points, alignment); does not move any data point
    ('qwen', 'opencode'): (6, 5, 'left'),
    ('qwen', 'openhands'): (0, 7, 'center'),
    ('qwen', 'mini-swe-agent'): (6, 0, 'left'),
    ('qwen', 'sweagent'): (-5, -8, 'right'),
    ('qwen', 'acr'): (-5, -3, 'right'),
    ('qwen', 'agentless'): (5, 1, 'left'),
    ('glm', 'opencode'): (0, 9, 'center'),
    ('glm', 'openhands'): (-5, -6, 'right'),
    ('glm', 'mini-swe-agent'): (-7, 0, 'right'),
    ('glm', 'sweagent'): (6, -1, 'left'),
    ('glm', 'acr'): (6, 4, 'left'),
    ('glm', 'agentless'): (5, 1, 'left'),
    ('devstral', 'opencode'): (6, -2, 'left'),
    ('devstral', 'openhands'): (-6, 4, 'right'),
    ('devstral', 'mini-swe-agent'): (5, -1, 'left'),
    ('devstral', 'sweagent'): (5, 0, 'left'),
    ('devstral', 'acr'): (-6, 2, 'right'),
    ('devstral', 'agentless'): (5, -2, 'left'),
}
label_artists = []
for (m, a), t in TOK.items():
    v = solved[(m, a)]
    ax.scatter(t, v, color=MCOL[m], marker=MMARK[m], s=30, zorder=3,
               edgecolor='white', linewidth=0.6)
    dx, dy, ha = OFF[(m, a)]
    label_artists.append(ax.annotate(
        SHORT[a], (t, v), xytext=(dx, dy), textcoords='offset points',
        fontsize=6.2, color='#333', ha=ha, va='center',
        arrowprops={'arrowstyle': '-', 'color': '#777', 'lw': 0.35,
                    'shrinkA': 1.5, 'shrinkB': 3.3}, zorder=2.5))
# Make the GLM OpenCode association explicit in the central cluster.
oc_glm_y = solved[('glm', 'opencode')]
ax.plot([TOK[('glm', 'opencode')]] * 2, [oc_glm_y, oc_glm_y + 3.1],
        color='#777', linewidth=0.4, zorder=2)
# frontier reference stars
FOFF = {'OH$\\times$GPT-5': (-5, -3, 'right'),
        'OH$\\times$Claude 4 Sonnet': (0, 13, 'center')}
for name, t, v in FRONTIER:
    ax.scatter(t, v, marker='*', s=110, facecolor='#f6c344', edgecolor='#5c4a12',
               linewidth=0.7, zorder=4)
    dx, dy, ha = FOFF[name]
    label_artists.append(ax.annotate(
        name, (t, v), xytext=(dx, dy), textcoords='offset points',
        fontsize=5.8, color='#222', ha=ha, va='center'))
ax.set_xscale('log')
ax.set_ylim(0, 80)
ax.set_xlabel('Charged tokens per resolved task (millions)', fontsize=7.5)
ax.set_ylabel('Resolved (of 100)', fontsize=8)
handles = [Line2D([], [], marker=MMARK[m], linestyle='none', markersize=4.5,
                  markerfacecolor=MCOL[m], markeredgecolor='white',
                  markeredgewidth=0.5, label=MLAB[m]) for m in MCOL]
handles.append(Line2D([], [], marker='*', linestyle='none', markersize=8,
                      markerfacecolor='#f6c344', markeredgecolor='#5c4a12',
                      label='Frontier refs. (tokens est.)'))
ax.legend(handles=handles, frameon=False, fontsize=5.8, ncol=2, loc='lower center', bbox_to_anchor=(0.54, -0.005), columnspacing=0.9, handletextpad=0.4)
ax.grid(alpha=0.20, lw=0.35, which='major')
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
ax.tick_params(labelsize=6.5, length=2.5)
fig.tight_layout()
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
# Check actual label extents rather than guessing from text length.
for i, label in enumerate(label_artists):
    box = Text.get_window_extent(label, renderer)
    for other in label_artists[i + 1:]:
        assert not box.overlaps(Text.get_window_extent(other, renderer)), \
            f'Label overlap: {label.get_text()} / {other.get_text()}'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out-dir', default=os.path.join(ROOT, 'figures'))
parser.add_argument('--output-stem', default='fig_solve_cost_agentless')
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
for suffix in ('pdf', 'png'):
    out = os.path.join(args.out_dir, args.output_stem + '.' + suffix)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.015, dpi=300)
    print('wrote', out)
print('validated 18 paper pairing coordinates against both release tables')
print('frontier coordinates:', FRONTIER)
