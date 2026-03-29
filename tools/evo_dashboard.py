#!/usr/bin/env python3
"""
Evolutionary Dynamics Dashboard — live population statistics viewer.

Usage:
    python3 tools/evo_dashboard.py [stats.csv]

Auto-detects most recent sim_stats_*.csv in logs/ if no argument given.
Auto-refreshes every 3 seconds while simulation is running.
"""

import sys
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pathlib import Path

# ─── Theme ────────────────────────────────────────────────────────────────────

BG = '#1e1e2e'
SURFACE = '#11111b'
FG = '#cdd6f4'
SUBTLE = '#6c7086'
BLUE = '#89b4fa'
GREEN = '#a6e3a1'
RED = '#f38ba8'
YELLOW = '#f9e2af'
PURPLE = '#cba6f7'
TEAL = '#94e2d5'

INPUT_NAMES = [
    'foodDir.x', 'foodDir.y', 'foodDist',
    'mateDir.x', 'mateDir.y',
    'energy', 'age',
    'vel.x', 'vel.y',
    'wallProx.x', 'wallProx.y',
    'density',
    'predDir.x', 'predDir.y',
    'bias',
]


def find_latest_stats():
    for d in [Path('logs'), Path('.')]:
        files = sorted(d.glob('sim_stats_*.csv'), key=lambda f: f.name, reverse=True)
        if files:
            return str(files[0])
    return None


def load_data(path):
    try:
        df = pd.read_csv(path)
        if len(df) == 0:
            return None
        return df
    except (pd.errors.EmptyDataError, FileNotFoundError, pd.errors.ParserError):
        return None


def setup_ax(ax, title, ylabel=None):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=FG, fontsize=10, fontweight='bold')
    if ylabel:
        ax.set_ylabel(ylabel, color=SUBTLE, fontsize=8)
    ax.tick_params(colors=SUBTLE, labelsize=7)
    for spine in ax.spines.values():
        spine.set_color('#45475a')


def main():
    stats_path = sys.argv[1] if len(sys.argv) >= 2 else find_latest_stats()
    if not stats_path:
        print("Error: No sim_stats_*.csv found. Run the simulation first.")
        sys.exit(1)

    print(f"Dashboard: {stats_path}")
    print("Auto-refreshing every 3 seconds. Close window to stop.")

    fig, axes = plt.subplots(4, 2, figsize=(18, 12), facecolor=BG)
    fig.suptitle('Evolutionary Dynamics', color=FG, fontsize=14, fontweight='bold')
    fig.subplots_adjust(hspace=0.45, wspace=0.25, left=0.06, right=0.96,
                         top=0.93, bottom=0.05)

    def update(frame_num):
        df = load_data(stats_path)
        if df is None or len(df) < 2:
            return

        frames = df['frame'].values
        time_min = df['time'].values / 60.0  # convert to minutes

        for row in axes:
            for ax in row:
                ax.clear()

        # ─── 1. Population (prey vs predator) ────────────────────────
        ax = axes[0, 0]
        setup_ax(ax, 'Population', 'Count')
        ax.fill_between(frames, 0, df['prey_count'], color=GREEN, alpha=0.3, label='Prey')
        ax.fill_between(frames, df['prey_count'], df['entity_count'], color=RED, alpha=0.3, label='Predator')
        ax.plot(frames, df['prey_count'], color=GREEN, linewidth=1)
        ax.plot(frames, df['entity_count'], color=BLUE, linewidth=1, label='Total')
        ax.legend(fontsize=7, loc='upper right', facecolor='#313244',
                  edgecolor='#45475a', labelcolor=FG)

        # ─── 2. Mean energy (prey vs predator) ───────────────────────
        ax = axes[0, 1]
        setup_ax(ax, 'Mean Energy', 'Energy')
        ax.plot(frames, df['mean_energy_prey'], color=GREEN, linewidth=1.2, label='Prey')
        ax.plot(frames, df['mean_energy_pred'], color=RED, linewidth=1.2, label='Predator')
        ax.legend(fontsize=7, loc='upper right', facecolor='#313244',
                  edgecolor='#45475a', labelcolor=FG)

        # ─── 3. Input gate heatmap ───────────────────────────────────
        ax = axes[1, 0]
        setup_ax(ax, 'Input Gates (mean σ across pop)')
        input_cols = [f'input_gate_mean_{i}' for i in range(15)]
        available = [c for c in input_cols if c in df.columns]
        if available:
            matrix = df[available].values.T
            im = ax.imshow(matrix, aspect='auto', cmap='viridis', vmin=0, vmax=1,
                          extent=[frames[0], frames[-1], len(available)-0.5, -0.5])
            ax.set_yticks(range(len(available)))
            labels = INPUT_NAMES[:len(available)]
            ax.set_yticklabels(labels, fontsize=6, color=SUBTLE)

        # ─── 4. Hidden gate heatmap ──────────────────────────────────
        ax = axes[1, 1]
        setup_ax(ax, 'Hidden Gates (mean σ across pop)')
        hidden_cols = [f'hidden_gate_mean_{i}' for i in range(16)]
        available = [c for c in hidden_cols if c in df.columns]
        if available:
            matrix = df[available].values.T
            im = ax.imshow(matrix, aspect='auto', cmap='viridis', vmin=0, vmax=1,
                          extent=[frames[0], frames[-1], len(available)-0.5, -0.5])
            ax.set_yticks(range(len(available)))
            ax.set_yticklabels([f'h{i}' for i in range(len(available))],
                              fontsize=6, color=SUBTLE)

        # ─── 5. Mean lifespan trend ──────────────────────────────────
        ax = axes[2, 0]
        setup_ax(ax, 'Mean Lifespan of Dead Entities', 'Age')
        lifespan = df['mean_lifespan_dead'].values
        if len(lifespan) > 20:
            # Rolling average for smoothing
            window = min(20, len(lifespan) // 5)
            if window > 1:
                smooth = pd.Series(lifespan).rolling(window, min_periods=1).mean().values
                ax.plot(frames, smooth, color=YELLOW, linewidth=1.5, label=f'Rolling avg ({window})')
                ax.plot(frames, lifespan, color=YELLOW, linewidth=0.5, alpha=0.3, label='Raw')
                ax.legend(fontsize=7, loc='upper left', facecolor='#313244',
                          edgecolor='#45475a', labelcolor=FG)
            else:
                ax.plot(frames, lifespan, color=YELLOW, linewidth=1)
        else:
            ax.plot(frames, lifespan, color=YELLOW, linewidth=1)

        # ─── 6. Genetic diversity ────────────────────────────────────
        ax = axes[2, 1]
        setup_ax(ax, 'Genetic Diversity (weight σ)', 'Std Dev')
        div_cols = [f'genetic_div_{i}' for i in range(20)]
        available = [c for c in div_cols if c in df.columns]
        if available:
            mean_div = df[available].mean(axis=1).values
            ax.plot(frames, mean_div, color=PURPLE, linewidth=1.2, label='Mean weight σ')
            # Also show range
            min_div = df[available].min(axis=1).values
            max_div = df[available].max(axis=1).values
            ax.fill_between(frames, min_div, max_div, color=PURPLE, alpha=0.15)
            ax.legend(fontsize=7, loc='upper right', facecolor='#313244',
                      edgecolor='#45475a', labelcolor=FG)

        # ─── 7. Food scent sensitivity ───────────────────────────────
        ax = axes[3, 0]
        setup_ax(ax, 'Mean Food Scent Sensitivity', 'Value')
        if 'mean_food_scent' in df.columns:
            ax.plot(frames, df['mean_food_scent'], color=TEAL, linewidth=1.2)
            ax.axhline(0, color=SUBTLE, linewidth=0.5, linestyle='--')

        # ─── 8. Birth/Death rate ─────────────────────────────────────
        ax = axes[3, 1]
        setup_ax(ax, 'Births & Deaths per Interval', 'Count')
        ax.plot(frames, df['birth_count'], color=GREEN, linewidth=1, alpha=0.8, label='Births')
        ax.plot(frames, df['death_count'], color=RED, linewidth=1, alpha=0.8, label='Deaths')
        if 'active_food' in df.columns:
            ax2 = ax.twinx()
            ax2.plot(frames, df['active_food'], color=YELLOW, linewidth=0.8, alpha=0.5, label='Food')
            ax2.set_ylabel('Active Food', color=YELLOW, fontsize=7)
            ax2.tick_params(colors=SUBTLE, labelsize=6)
        ax.legend(fontsize=7, loc='upper left', facecolor='#313244',
                  edgecolor='#45475a', labelcolor=FG)

        # Status bar
        last = df.iloc[-1]
        fig.suptitle(
            f'Evolutionary Dynamics — frame {int(last["frame"])}, '
            f't={last["time"]/60:.1f}min, pop={int(last["entity_count"])} '
            f'({int(last["pred_count"])} pred / {int(last["prey_count"])} prey)',
            color=FG, fontsize=13, fontweight='bold')

    # Initial draw
    update(0)

    # Auto-refresh
    ani = FuncAnimation(fig, update, interval=3000, cache_frame_data=False)
    plt.show()


if __name__ == '__main__':
    main()
