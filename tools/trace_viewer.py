#!/usr/bin/env python3
"""
Simulation Trace Viewer — analyze entity lifecycles from binary trace + JSONL events.

Usage:
    python3 tools/trace_viewer.py [trace.bin] [events.jsonl]

Auto-detects most recent files in cwd if no arguments given.

Controls:
    - Click entity in list to select it
    - Frame slider scrubs time
    - World map shows trajectory + decision vectors
    - Graphs show energy, speed, and state flags over entity lifetime
"""

import struct
import json
import sys
import os
import math
import mmap
import colorsys
from functools import lru_cache
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
import matplotlib.colors as mcolors

from tkinter import (
    Tk, Frame, Label, Listbox, Scrollbar, PanedWindow,
    IntVar, Scale, HORIZONTAL, VERTICAL, LEFT, RIGHT,
    TOP, BOTTOM, BOTH, X, Y, END, N, S, E, W, NW, RAISED,
    StringVar, Entry,
)

# ─── Binary Trace Parser ────────────────────────────────────────────────────

HEADER_SIZE = 64
FRAME_HDR_SIZE = 16
ENTITY_SIZE = 48


def parse_header(data):
    magic = data[:8]
    assert magic == b'SIMTRACE', f"Bad magic: {magic}"
    version, = struct.unpack_from('<I', data, 8)
    ws, ms = struct.unpack_from('<ff', data, 12)
    gf, nnw, ti = struct.unpack_from('<III', data, 20)
    return {
        'version': version, 'world_size': ws, 'max_speed': ms,
        'genome_floats': gf, 'nn_weights': nnw, 'trace_interval': ti
    }


class TraceFile:
    """Memory-mapped, lazy-loading trace file. Only parses frames on demand."""

    def __init__(self, path):
        self.path = path
        self._file = open(path, 'rb')
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

        # Parse header
        self.header = parse_header(self._mm[:HEADER_SIZE])

        # Build frame offset index (fast — only reads 16-byte headers)
        self._frame_offsets = []  # (file_offset, frame_number, time, entity_count)
        offset = HEADER_SIZE
        size = len(self._mm)
        while offset + FRAME_HDR_SIZE <= size:
            fn, ec = struct.unpack_from('<II', self._mm, offset)
            dt_val, time_val = struct.unpack_from('<ff', self._mm, offset + 8)
            self._frame_offsets.append((offset, fn, time_val, ec))
            offset += FRAME_HDR_SIZE + ec * ENTITY_SIZE

        # LRU cache for parsed frames
        self._cache = {}
        self._cache_order = []
        self._cache_max = 200

    def __len__(self):
        return len(self._frame_offsets)

    def frame_info(self, idx):
        """Return (frame_number, time, entity_count) without parsing entities."""
        _, fn, t, ec = self._frame_offsets[idx]
        return fn, t, ec

    def frame(self, idx):
        """Parse and return full frame: (frame_number, time, {eid: record})."""
        if idx in self._cache:
            return self._cache[idx]

        file_offset, fn, time_val, ec = self._frame_offsets[idx]
        entities = {}
        off = file_offset + FRAME_HDR_SIZE
        size = len(self._mm)
        for _ in range(ec):
            if off + ENTITY_SIZE > size:
                break
            eid, px, py, vx, vy, energy, age = struct.unpack_from(
                '<Iffffff', self._mm, off)
            state = self._mm[off + 28]
            nfx, nfy, nmx, nmy = struct.unpack_from('<ffff', self._mm, off + 32)
            entities[eid] = {
                'pos': (px, py), 'vel': (vx, vy),
                'energy': energy, 'age': age, 'state': state,
                'near_food': (nfx, nfy), 'near_mate': (nmx, nmy)
            }
            off += ENTITY_SIZE

        result = (fn, time_val, entities)

        # Manage cache
        if len(self._cache_order) >= self._cache_max:
            evict = self._cache_order.pop(0)
            self._cache.pop(evict, None)
        self._cache[idx] = result
        self._cache_order.append(idx)

        return result

    def entity_ids_at(self, idx):
        """Return set of entity IDs at frame idx without full parse — uses cache if available."""
        if idx in self._cache:
            return set(self._cache[idx][2].keys())
        # Fast scan: just read the ID field (first 4 bytes of each 48-byte record)
        file_offset, fn, time_val, ec = self._frame_offsets[idx]
        off = file_offset + FRAME_HDR_SIZE
        ids = set()
        for _ in range(ec):
            eid, = struct.unpack_from('<I', self._mm, off)
            ids.add(eid)
            off += ENTITY_SIZE
        return ids

    def close(self):
        self._mm.close()
        self._file.close()


def load_trace(path):
    """Legacy wrapper — returns (header, TraceFile)."""
    tf = TraceFile(path)
    return tf.header, tf


def load_events(path):
    """Load JSONL lifecycle events (skip snapshots — they're redundant with binary trace)."""
    events = {}
    skipped = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Fast pre-filter: skip snapshot lines without full JSON parse
            if '"snapshot"' in line:
                skipped += 1
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get('event') == 'snapshot':
                skipped += 1
                continue
            eid = ev.get('id')
            if eid is not None:
                events.setdefault(eid, []).append(ev)
    if skipped:
        print(f"  (skipped {skipped} snapshot events)")
    return events


def build_entity_index(trace, events_by_id):
    """Build per-entity summary by sampling frames (not parsing all of them)."""
    entities = {}
    n = len(trace)

    # Sample ~200 frames evenly for entity presence + energy stats
    step = max(1, n // 200)
    sampled = 0
    for idx in range(0, n, step):
        fn, t, ents = trace.frame(idx)
        for eid, rec in ents.items():
            if eid not in entities:
                entities[eid] = {
                    'id': eid, 'first_frame': fn, 'last_frame': fn,
                    'max_energy': rec['energy'], 'genome_hash': None,
                    'birth_type': 'seed'
                }
            e = entities[eid]
            e['last_frame'] = max(e['last_frame'], fn)
            e['first_frame'] = min(e['first_frame'], fn)
            e['max_energy'] = max(e['max_energy'], rec['energy'])
        sampled += 1

    # Also scan first and last frames for accurate bounds
    for idx in [0, n - 1]:
        fn, t, ents = trace.frame(idx)
        for eid, rec in ents.items():
            if eid not in entities:
                entities[eid] = {
                    'id': eid, 'first_frame': fn, 'last_frame': fn,
                    'max_energy': rec['energy'], 'genome_hash': None,
                    'birth_type': 'seed'
                }
            e = entities[eid]
            e['last_frame'] = max(e['last_frame'], fn)
            e['first_frame'] = min(e['first_frame'], fn)

    # Enrich trace-observed entities with event data (don't create event-only entries)
    enriched = 0
    for eid, evts in events_by_id.items():
        if eid not in entities:
            continue  # skip entities never seen in trace frames
        enriched += 1
        for ev in evts:
            if ev['event'] in ('birth', 'respawn'):
                entities[eid]['genome_hash'] = ev.get('genome')
                entities[eid]['birth_type'] = ev['event']
                entities[eid]['first_frame'] = min(
                    entities[eid]['first_frame'], ev.get('frame', 0))
            if ev['event'] == 'death':
                entities[eid]['death_frame'] = ev.get('frame', 0)
                entities[eid]['death_energy'] = ev.get('energy', 0)
                entities[eid]['death_age'] = ev.get('age', 0)
                entities[eid]['last_frame'] = max(
                    entities[eid]['last_frame'], ev.get('frame', 0))

    print(f"  Indexed {len(entities)} entities from {sampled} sampled frames ({enriched} with events)")
    return entities


def build_population_timeline(trace):
    """Build population count over time from frame headers (very fast, no parsing)."""
    frames, pops, times = [], [], []
    n = len(trace)
    step = max(1, n // 500)  # ~500 data points
    for idx in range(0, n, step):
        fn, t, ec = trace.frame_info(idx)
        frames.append(fn)
        pops.append(ec)
        times.append(t)
    return np.array(frames), np.array(pops), np.array(times)


def genome_color_rgb(genome_hash):
    """Deterministic RGB tuple from genome hash."""
    if not genome_hash:
        return (0.5, 0.5, 0.5)
    h = int(genome_hash, 16) / 0xFFFFFFFF
    return colorsys.hsv_to_rgb(h, 0.7, 0.9)


def genome_color_hex(genome_hash):
    r, g, b = genome_color_rgb(genome_hash)
    return f'#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}'


# ─── Entity Time Series Extraction ──────────────────────────────────────────

def extract_entity_series(trace, eid, max_points=2000):
    """Extract per-frame time series for a single entity, sampled to max_points."""
    fns, times, xs, ys, vxs, vys, energies, ages = [], [], [], [], [], [], [], []
    states, food_xs, food_ys, mate_xs, mate_ys = [], [], [], [], []

    n = len(trace)
    step = max(1, n // max_points)

    for idx in range(0, n, step):
        fn, t, entities = trace.frame(idx)
        if eid not in entities:
            continue
        rec = entities[eid]
        fns.append(fn)
        times.append(t)
        xs.append(rec['pos'][0])
        ys.append(rec['pos'][1])
        vxs.append(rec['vel'][0])
        vys.append(rec['vel'][1])
        energies.append(rec['energy'])
        ages.append(rec['age'])
        states.append(rec['state'])
        food_xs.append(rec['near_food'][0])
        food_ys.append(rec['near_food'][1])
        mate_xs.append(rec['near_mate'][0])
        mate_ys.append(rec['near_mate'][1])

    return {
        'frames': np.array(fns), 'times': np.array(times),
        'x': np.array(xs), 'y': np.array(ys),
        'vx': np.array(vxs), 'vy': np.array(vys),
        'energy': np.array(energies), 'age': np.array(ages),
        'state': np.array(states, dtype=np.uint8),
        'food_x': np.array(food_xs), 'food_y': np.array(food_ys),
        'mate_x': np.array(mate_xs), 'mate_y': np.array(mate_ys),
    }


# ─── Genome Visualizer ──────────────────────────────────────────────────────

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def draw_genome_map(ax, weights, nn_inputs=15, nn_hidden=16, nn_outputs=3):
    """Draw neural net architecture: weights, gates, and pheromone sensitivity."""
    ax.clear()
    ax.set_facecolor('#11111b')
    if weights is None or len(weights) == 0:
        ax.set_title("No genome data", color='#cdd6f4', fontsize=9)
        return

    w = np.array(weights, dtype=float)

    # Detect legacy vs new layout by weight count
    if len(w) < 307:
        nn_inputs, nn_hidden, nn_outputs = 7, 8, 3

    n_w1 = nn_inputs * nn_hidden
    n_b1 = nn_hidden
    n_w2 = nn_hidden * nn_outputs
    n_b2 = nn_outputs

    # Not enough data even for this layout
    if len(w) < n_w1 + n_b1 + n_w2 + n_b2:
        ax.set_title(f"Genome too short ({len(w)} floats)", color='#cdd6f4', fontsize=9)
        return

    w_ih = w[:n_w1].reshape(nn_inputs, nn_hidden)
    b_h = w[n_w1:n_w1+n_b1]
    w_ho = w[n_w1+n_b1:n_w1+n_b1+n_w2].reshape(nn_hidden, nn_outputs)
    b_o = w[n_w1+n_b1+n_w2:n_w1+n_b1+n_w2+n_b2]

    # Topology gates — layout depends on architecture
    if nn_inputs == 15:
        gh_start, gi_start = 307, 323
        hidden_gates = sigmoid(w[gh_start:gh_start+nn_hidden]) if len(w) > gh_start+nn_hidden-1 else np.ones(nn_hidden)
        input_gates = sigmoid(w[gi_start:gi_start+nn_inputs]) if len(w) > gi_start+nn_inputs-1 else np.ones(nn_inputs)
        food_scent = float(np.tanh(w[370])) if len(w) > 370 else 0.0
        is_predator = sigmoid(np.array([w[372]]))[0] > 0.5 if len(w) > 372 else False
    else:
        hidden_gates = sigmoid(w[91:99]) if len(w) > 98 else np.ones(nn_hidden)
        input_gates = sigmoid(w[99:106]) if len(w) > 105 else np.ones(nn_inputs)
        food_scent = float(np.tanh(w[106])) if len(w) > 106 else 0.0
        is_predator = False

    effective_ih = w_ih * input_gates[:, None] * hidden_gates[None, :]
    vmax = max(abs(effective_ih).max(), abs(w_ho).max(), 0.1)

    from matplotlib.gridspec import GridSpecFromSubplotSpec
    gs = GridSpecFromSubplotSpec(3, 2, subplot_spec=ax.get_subplotspec(),
                                 height_ratios=[4, 0.6, 2], width_ratios=[7, 3],
                                 hspace=0.4, wspace=0.3)

    ax.set_visible(False)
    fig = ax.get_figure()

    # Input→Hidden weights (gated)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor('#11111b')
    ax1.imshow(effective_ih.T, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax1.set_xlabel('Input', color='#a6adc8', fontsize=7)
    ax1.set_ylabel('Hidden', color='#a6adc8', fontsize=7)
    type_str = 'PREDATOR' if is_predator else 'prey'
    ax1.set_title(f'In→Hid (gated) [{type_str}]', color='#f38ba8' if is_predator else '#cdd6f4', fontsize=8)
    ax1.set_xticks(range(nn_inputs))
    if nn_inputs == 15:
        input_labels = ['fX', 'fY', 'fD', 'mX', 'mY', 'E', 'age',
                        'vX', 'vY', 'wX', 'wY', 'den', 'pX', 'pY', 'b']
    else:
        input_labels = ['fX', 'fY', 'mX', 'mY', 'E', 'age', 'b']
    ax1.set_xticklabels(input_labels, fontsize=5, color='#a6adc8', rotation=45)
    ax1.set_yticks(range(nn_hidden))
    ax1.tick_params(colors='#a6adc8', labelsize=6)

    # Hidden→Output weights
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor('#11111b')
    ax2.imshow(w_ho, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax2.set_title('Hid→Out', color='#cdd6f4', fontsize=8)
    ax2.set_xticks(range(nn_outputs))
    ax2.set_xticklabels(['vX', 'vY', 'mate'], fontsize=6, color='#a6adc8')
    ax2.set_yticks(range(nn_hidden))
    ax2.tick_params(colors='#a6adc8', labelsize=6)

    # Gate values as horizontal bar charts
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_facecolor('#11111b')
    gate_labels = input_labels + [f'h{j}' for j in range(nn_hidden)]
    gate_vals = np.concatenate([input_gates, hidden_gates])
    colors = ['#89b4fa' if v > 0.5 else '#45475a' for v in gate_vals]
    ax3.barh(range(len(gate_vals)), gate_vals, color=colors, height=0.7)
    ax3.set_yticks(range(len(gate_labels)))
    ax3.set_yticklabels(gate_labels, fontsize=4, color='#a6adc8')
    ax3.set_xlim(0, 1)
    ax3.set_title(f'Gates (σ)  |  FoodScent: {food_scent:+.2f}', color='#cdd6f4', fontsize=8)
    ax3.tick_params(colors='#a6adc8', labelsize=6)
    ax3.invert_yaxis()

    ax._genome_subplots = [ax1, ax2, ax3]


# ─── GUI ─────────────────────────────────────────────────────────────────────

class TraceViewer:
    BG = '#1e1e2e'
    FG = '#cdd6f4'
    ACCENT = '#89b4fa'
    SURFACE = '#313244'
    PRED_COLOR = '#f38ba8'
    PREY_COLOR = '#a6e3a1'

    def __init__(self, header, trace, events_by_id):
        self.header = header
        self.trace = trace  # TraceFile (lazy-loading)
        self.events_by_id = events_by_id
        self.entity_index = build_entity_index(trace, events_by_id)
        self.selected_id = None
        self.selected_series = None
        self.current_frame_idx = 0

        # Build population timeline
        self.pop_frames, self.pop_counts, self.pop_times = build_population_timeline(trace)

        self.sorted_ids = sorted(
            self.entity_index.keys(),
            key=lambda eid: (
                self.entity_index[eid]['last_frame'] -
                self.entity_index[eid]['first_frame']
            ),
            reverse=True
        )

        self.root = Tk()
        self.root.title("Simulation Trace Viewer")
        self.root.geometry("1800x1050")
        self.root.configure(bg=self.BG)

        self._build_ui()
        self._update_map()

    def _entity_display_str(self, eid):
        """Format entity list entry with type indicator."""
        info = self.entity_index[eid]
        life = info['last_frame'] - info['first_frame']
        bt = info.get('birth_type', 'seed')
        # Check if predator from genome weights
        is_pred = False
        evts = self.events_by_id.get(eid, [])
        for ev in evts:
            if ev['event'] in ('birth', 'respawn') and 'weights' in ev:
                w = ev['weights']
                if len(w) > 372:
                    is_pred = 1/(1+math.exp(-max(-20,min(20,w[372])))) > 0.5
                break

        type_icon = '🔴' if is_pred else '🟢'
        bt_short = {'seed': 'S', 'birth': 'B', 'respawn': 'R'}.get(bt, '?')
        return f"{type_icon} #{eid:<5d} {life:>6d}f  E={info['max_energy']:.1f}  [{bt_short}]"

    def _build_ui(self):
        pw = PanedWindow(self.root, orient=HORIZONTAL, bg=self.BG,
                         sashwidth=4, sashrelief=RAISED)
        pw.pack(fill=BOTH, expand=True)

        # ─── Left: entity list + search ───
        left = Frame(pw, bg=self.BG, width=360)
        pw.add(left, minsize=320)

        Label(left, text="Entities (by lifespan)", bg=self.BG, fg=self.ACCENT,
              font=('Menlo', 12, 'bold')).pack(pady=(8, 2))

        # Search box
        sf = Frame(left, bg=self.BG)
        sf.pack(fill=X, padx=4, pady=(0, 4))
        Label(sf, text="🔍", bg=self.BG, fg=self.FG, font=('Menlo', 10)).pack(side=LEFT)
        self.search_var = StringVar()
        self.search_var.trace_add('write', self._on_search)
        search_entry = Entry(sf, textvariable=self.search_var, bg=self.SURFACE,
                            fg=self.FG, insertbackground=self.FG,
                            font=('Menlo', 10), borderwidth=0)
        search_entry.pack(fill=X, expand=True, padx=4)

        # Stats summary
        n_total = len(self.sorted_ids)
        self.stats_label = Label(left, text=f"{n_total} entities tracked",
                                  bg=self.BG, fg='#6c7086', font=('Menlo', 9))
        self.stats_label.pack(pady=(0, 2))

        lf = Frame(left, bg=self.BG)
        lf.pack(fill=BOTH, expand=True, padx=4)
        sb = Scrollbar(lf)
        sb.pack(side=RIGHT, fill=Y)
        self.entity_list = Listbox(
            lf, bg=self.SURFACE, fg=self.FG,
            selectbackground=self.ACCENT, selectforeground=self.BG,
            font=('Menlo', 10), yscrollcommand=sb.set,
            activestyle='none', borderwidth=0
        )
        self.entity_list.pack(fill=BOTH, expand=True)
        sb.config(command=self.entity_list.yview)

        self._filtered_ids = list(self.sorted_ids)
        self._populate_list()

        self.entity_list.bind('<<ListboxSelect>>', self._on_select)

        # Info text
        self.info_label = Label(left, text="Select an entity", bg=self.BG, fg=self.FG,
                                 font=('Menlo', 9), justify=LEFT, anchor=NW,
                                 wraplength=340)
        self.info_label.pack(fill=X, padx=8, pady=4)

        # ─── Right: plots ───
        right = Frame(pw, bg=self.BG)
        pw.add(right, minsize=900)

        # Frame slider
        sf2 = Frame(right, bg=self.BG)
        sf2.pack(fill=X, padx=8, pady=4)
        Label(sf2, text="Frame:", bg=self.BG, fg=self.FG,
              font=('Menlo', 10)).pack(side=LEFT)
        self.frame_var = IntVar(value=0)
        self.frame_slider = Scale(
            sf2, from_=0, to=max(1, len(self.trace) - 1),
            orient=HORIZONTAL, variable=self.frame_var,
            command=self._on_frame_change,
            bg=self.BG, fg=self.FG, troughcolor=self.SURFACE,
            highlightthickness=0, font=('Menlo', 9)
        )
        self.frame_slider.pack(fill=X, expand=True, side=LEFT, padx=8)
        self.frame_label = Label(sf2, text="", bg=self.BG, fg=self.FG,
                                  font=('Menlo', 10))
        self.frame_label.pack(side=RIGHT)

        # Matplotlib figure — 4 rows: map+genome, population, energy, speed
        self.fig = Figure(figsize=(14, 10), facecolor=self.BG)
        self.fig.subplots_adjust(hspace=0.4, wspace=0.3,
                                  left=0.06, right=0.97, top=0.96, bottom=0.04)

        gs = self.fig.add_gridspec(4, 2, height_ratios=[2.5, 0.8, 1, 1])
        self.ax_map = self.fig.add_subplot(gs[0, 0])
        self.ax_genome = self.fig.add_subplot(gs[0, 1])
        self.ax_pop = self.fig.add_subplot(gs[1, :])
        self.ax_energy = self.fig.add_subplot(gs[2, :])
        self.ax_speed = self.fig.add_subplot(gs[3, :])

        for ax in [self.ax_map, self.ax_genome, self.ax_energy, self.ax_speed, self.ax_pop]:
            ax.set_facecolor('#11111b')
            ax.tick_params(colors='#6c7086', labelsize=7)
            for spine in ax.spines.values():
                spine.set_color('#45475a')

        # Draw initial population graph (doesn't change with selection)
        self._draw_population()

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=BOTH, expand=True, padx=4, pady=4)

    def _populate_list(self):
        self.entity_list.delete(0, END)
        for eid in self._filtered_ids:
            self.entity_list.insert(END, self._entity_display_str(eid))

    def _on_search(self, *args):
        query = self.search_var.get().strip()
        if not query:
            self._filtered_ids = list(self.sorted_ids)
        else:
            self._filtered_ids = [
                eid for eid in self.sorted_ids
                if query in str(eid)
            ]
        self._populate_list()
        self.stats_label.config(text=f"{len(self._filtered_ids)}/{len(self.sorted_ids)} entities")

    def _on_select(self, event):
        sel = self.entity_list.curselection()
        if not sel:
            return
        self.selected_id = self._filtered_ids[sel[0]]
        self.selected_series = extract_entity_series(self.trace, self.selected_id)
        self._update_all()

    def _on_frame_change(self, val):
        self.current_frame_idx = int(val)
        self._update_map()
        self._update_cursors()
        self._update_info()
        self.canvas.draw_idle()

    def _update_all(self):
        self._update_map()
        self._update_graphs()
        self._update_info()
        self.canvas.draw()

    def _update_info(self):
        fi = self.current_frame_idx
        fn, time_val, entities = self.trace.frame(fi)
        self.frame_label.config(text=f"#{fn}  t={time_val:.1f}s  pop={len(entities)}")

        if self.selected_id is None:
            self.info_label.config(text="Select an entity")
            return

        eid = self.selected_id
        idx = self.entity_index.get(eid)
        if not idx:
            return

        lines = [f"Entity #{eid}  [{idx.get('birth_type','seed')}]",
                 f"Genome: {idx.get('genome_hash','?')}",
                 f"Life: {idx['first_frame']}–{idx['last_frame']} ({idx['last_frame']-idx['first_frame']}f)",
                 f"Max energy: {idx['max_energy']:.2f}"]

        if 'death_frame' in idx:
            lines.append(f"Died frame {idx['death_frame']} age={idx.get('death_age',0):.3f}")

        # Show topology gate summary from genome (new 15→16→3 layout)
        genome_weights = self.events_by_id.get(eid, [])
        for ev in genome_weights:
            if ev['event'] in ('birth', 'respawn') and 'weights' in ev:
                w = ev['weights']
                if len(w) > 373:
                    ig = [1/(1+math.exp(-max(-20, min(20, w[323+i])))) for i in range(15)]
                    hg = [1/(1+math.exp(-max(-20, min(20, w[307+j])))) for j in range(16)]
                    fs = math.tanh(w[370])
                    pred = 1/(1+math.exp(-max(-20, min(20, w[372]))))
                    active_inputs = sum(1 for g in ig if g > 0.5)
                    active_hidden = sum(1 for g in hg if g > 0.5)
                    lines.append(f"\nTopology (15→16→3):")
                    lines.append(f"  Active inputs: {active_inputs}/15")
                    lines.append(f"  Active hidden: {active_hidden}/16")
                    lines.append(f"  Food scent: {fs:+.2f}")
                    lines.append(f"  Predator: {'YES' if pred > 0.5 else 'no'} ({pred:.2f})")
                elif len(w) > 106:
                    ig = [1/(1+math.exp(-w[99+i])) for i in range(7)]
                    hg = [1/(1+math.exp(-w[91+j])) for j in range(8)]
                    ps = math.tanh(w[106])
                    active_inputs = sum(1 for g in ig if g > 0.5)
                    active_hidden = sum(1 for g in hg if g > 0.5)
                    lines.append(f"\nTopology (7→8→3 legacy):")
                    lines.append(f"  Active inputs: {active_inputs}/7")
                    lines.append(f"  Active hidden: {active_hidden}/8")
                    lines.append(f"  Pheromone sens: {ps:+.2f}")
                break

        if eid in entities:
            rec = entities[eid]
            vx, vy = rec['vel']
            spd = math.sqrt(vx*vx + vy*vy)
            hdg = math.degrees(math.atan2(vy, vx))
            lines.append(f"\nFrame {fn}:")
            lines.append(f"  pos=({rec['pos'][0]:.1f}, {rec['pos'][1]:.1f})")
            lines.append(f"  spd={spd:.2f} hdg={hdg:.0f}°")
            lines.append(f"  energy={rec['energy']:.3f} age={rec['age']:.3f}")
            st = rec['state']
            flags = []
            if st & 0x02: flags.append('MATE')
            if st & 0x04: flags.append('ATE')
            if st & 0x08: flags.append('REPRO')
            if flags:
                lines.append(f"  flags: {' '.join(flags)}")

        self.info_label.config(text='\n'.join(lines))

    def _draw_population(self):
        """Draw population timeline (called once, cursors updated separately)."""
        ax = self.ax_pop
        ax.clear()
        ax.set_facecolor('#11111b')
        ax.fill_between(self.pop_frames, 0, self.pop_counts, color='#89b4fa', alpha=0.2)
        ax.plot(self.pop_frames, self.pop_counts, color='#89b4fa', linewidth=1.0)
        ax.set_ylabel('Pop', color='#a6adc8', fontsize=8)
        ax.set_title('Population', color='#cdd6f4', fontsize=9)
        ax.tick_params(colors='#6c7086', labelsize=7)

    def _update_map(self):
        ax = self.ax_map
        ax.clear()
        ax.set_facecolor('#11111b')

        ws = self.header['world_size']
        hw = ws / 2
        ax.set_xlim(-hw, hw)
        ax.set_ylim(-hw, hw)
        ax.set_aspect('equal')
        ax.tick_params(colors='#6c7086', labelsize=7)

        # Draw world boundary
        ax.plot([-hw, hw, hw, -hw, -hw], [-hw, -hw, hw, hw, -hw],
                color='#45475a', linewidth=1, linestyle='--', alpha=0.5)

        fi = self.current_frame_idx
        fn, t, entities = self.trace.frame(fi)

        # All entities as dots — color by energy, size by energy
        if entities:
            eids = list(entities.keys())
            xs = [entities[e]['pos'][0] for e in eids]
            ys = [entities[e]['pos'][1] for e in eids]
            energies = [entities[e]['energy'] for e in eids]

            # Normalize energy for color
            e_arr = np.array(energies)
            e_norm = np.clip(e_arr / 5.0, 0, 1)
            sizes = 3 + e_norm * 8

            # Color: low energy = dim, high energy = bright
            colors = plt.cm.viridis(e_norm)

            ax.scatter(xs, ys, c=colors, s=sizes, alpha=0.7, linewidths=0)

        # Selected entity
        if self.selected_id is not None and self.selected_series is not None:
            s = self.selected_series
            # Trajectory (only around current frame for clarity)
            if len(s['x']) > 1:
                ax.plot(s['x'], s['y'], color='#f9e2af', linewidth=0.6, alpha=0.3)

            # Current position
            if self.selected_id in entities:
                rec = entities[self.selected_id]
                px, py = rec['pos']
                ax.plot(px, py, 'o', color='#f9e2af', markersize=10, zorder=10,
                        markeredgecolor='white', markeredgewidth=1.5)

                # Velocity arrow (red)
                vx, vy = rec['vel']
                if abs(vx) + abs(vy) > 0.01:
                    ax.annotate('', xy=(px + vx*3, py + vy*3), xytext=(px, py),
                                arrowprops=dict(arrowstyle='->', color='#f38ba8', lw=2))

                # Food vector (green)
                nfx, nfy = rec['near_food']
                if abs(nfx) + abs(nfy) > 0.1:
                    ax.plot([px, px+nfx], [py, py+nfy], '-', color='#a6e3a1',
                            linewidth=1.5, alpha=0.8)
                    ax.plot(px+nfx, py+nfy, 's', color='#a6e3a1', markersize=4)

                # Mate vector (purple)
                nmx, nmy = rec['near_mate']
                if abs(nmx) + abs(nmy) > 0.1:
                    ax.plot([px, px+nmx], [py, py+nmy], '-', color='#cba6f7',
                            linewidth=1.5, alpha=0.8)
                    ax.plot(px+nmx, py+nmy, 'D', color='#cba6f7', markersize=4)

        ax.set_title(f'World — frame {fn} ({len(entities)} entities)', color='#cdd6f4', fontsize=10)

    def _update_graphs(self):
        if self.selected_series is None:
            return

        s = self.selected_series
        fns = s['frames']
        eid = self.selected_id

        if len(fns) == 0:
            return

        # ─── Genome map ───
        if hasattr(self.ax_genome, '_genome_subplots'):
            for sub_ax in self.ax_genome._genome_subplots:
                sub_ax.remove()
            self.ax_genome._genome_subplots = []
        self.ax_genome.set_visible(True)

        weights = None
        evts = self.events_by_id.get(eid, [])
        for ev in evts:
            if ev['event'] in ('birth', 'respawn') and 'weights' in ev:
                weights = ev['weights']
                break
        draw_genome_map(self.ax_genome, weights)

        # ─── Energy graph (clipped to entity lifetime) ───
        ax = self.ax_energy
        ax.clear()
        ax.set_facecolor('#11111b')
        ax.plot(fns, s['energy'], color='#89b4fa', linewidth=1.2, label='Energy')
        ax.fill_between(fns, 0, s['energy'], color='#89b4fa', alpha=0.15)

        # Mark sampled eating events (STATE_ATE flag captured at sample point)
        ate_mask = (s['state'] & 0x04) > 0
        if np.any(ate_mask):
            ax.scatter(fns[ate_mask], s['energy'][ate_mask],
                       marker='^', c='#a6e3a1', s=20, zorder=5, label='Ate (sampled)')

        # Detect energy rises between samples as implicit feeding
        # (transient ATE flag is often missed between sample frames)
        if len(s['energy']) > 1:
            e_diff = np.diff(s['energy'])
            rise_mask = np.zeros(len(fns), dtype=bool)
            rise_mask[1:] = e_diff > 0.05  # threshold to avoid noise
            # Exclude already-marked ate frames
            rise_mask &= ~ate_mask
            if np.any(rise_mask):
                ax.scatter(fns[rise_mask], s['energy'][rise_mask],
                           marker='|', c='#a6e3a1', s=15, alpha=0.5, zorder=4,
                           label='Fed (inferred)')

        # Mark reproduction
        repro_mask = (s['state'] & 0x08) > 0
        if np.any(repro_mask):
            ax.scatter(fns[repro_mask], s['energy'][repro_mask],
                       marker='D', c='#f38ba8', s=20, zorder=5, label='Reproduced')

        # Detect energy drops as implicit reproduction (missed REPRO flag)
        if len(s['energy']) > 1:
            drop_mask = np.zeros(len(fns), dtype=bool)
            drop_mask[1:] = e_diff < -0.5  # reproduction drops energy significantly
            drop_mask &= ~repro_mask
            if np.any(drop_mask):
                ax.scatter(fns[drop_mask], s['energy'][drop_mask],
                           marker='v', c='#f38ba8', s=15, alpha=0.5, zorder=4,
                           label='Repro (inferred)')

        ax.set_xlim(fns[0], fns[-1])
        ax.set_ylabel('Energy', color='#a6adc8', fontsize=8)
        ax.legend(fontsize=7, loc='upper right', facecolor='#313244',
                  edgecolor='#45475a', labelcolor='#cdd6f4')
        ax.tick_params(colors='#6c7086', labelsize=7)
        ax.set_title(f'Entity #{eid} — Energy', color='#cdd6f4', fontsize=9)

        # ─── Speed graph (clipped to entity lifetime) ───
        ax2 = self.ax_speed
        ax2.clear()
        ax2.set_facecolor('#11111b')
        speed = np.sqrt(s['vx']**2 + s['vy']**2)
        ax2.plot(fns, speed, color='#a6e3a1', linewidth=1.0, label='Speed')

        # Heading as color overlay
        heading = np.degrees(np.arctan2(s['vy'], s['vx']))
        ax2_twin = ax2.twinx()
        ax2_twin.plot(fns, heading, color='#f9e2af', linewidth=0.6, alpha=0.5,
                      label='Heading (°)')
        ax2_twin.set_ylabel('Heading', color='#f9e2af', fontsize=7)
        ax2_twin.tick_params(colors='#6c7086', labelsize=7)

        # Mating desire as background shading
        mate_want = (s['state'] & 0x02) > 0
        if np.any(mate_want):
            ax2.fill_between(fns, 0, speed.max() * 1.1 if len(speed) > 0 else 1,
                             where=mate_want,
                             color='#cba6f7', alpha=0.1, label='Wants mate')

        ax2.set_xlim(fns[0], fns[-1])
        ax2.set_ylabel('Speed', color='#a6adc8', fontsize=8)
        ax2.set_xlabel('Frame', color='#a6adc8', fontsize=8)
        ax2.legend(fontsize=7, loc='upper left', facecolor='#313244',
                   edgecolor='#45475a', labelcolor='#cdd6f4')
        ax2.tick_params(colors='#6c7086', labelsize=7)
        ax2.set_title(f'Entity #{eid} — Speed & Heading', color='#cdd6f4', fontsize=9)

        # Redraw population with entity lifespan highlighted
        self._draw_population()
        info = self.entity_index.get(eid)
        if info:
            self.ax_pop.axvspan(info['first_frame'], info['last_frame'],
                                color='#f9e2af', alpha=0.15)

        self._update_cursors()

    def _update_cursors(self):
        """Draw vertical cursor line on graphs at current frame."""
        if self.selected_series is None:
            return

        fi = self.current_frame_idx
        if fi >= len(self.trace):
            return
        cur_fn = self.trace.frame(fi)[0]

        for ax in [self.ax_energy, self.ax_speed, self.ax_pop]:
            for line in ax.lines[:]:
                if getattr(line, '_is_cursor', False):
                    line.remove()
            line = ax.axvline(cur_fn, color='#f9e2af', linewidth=1,
                              linestyle='--', alpha=0.7)
            line._is_cursor = True

    def run(self):
        self.root.mainloop()


# ─── Auto-detect ─────────────────────────────────────────────────────────────

def find_latest(pattern):
    """Search in logs/ dir first, then cwd."""
    for d in [Path('logs'), Path('.')]:
        files = sorted(d.glob(pattern), key=os.path.getmtime, reverse=True)
        if files:
            return str(files[0])
    return None


def main():
    trace_path = sys.argv[1] if len(sys.argv) >= 2 else find_latest('sim_trace_*.bin')
    events_path = sys.argv[2] if len(sys.argv) >= 3 else find_latest('sim_log_*.jsonl')

    if not trace_path:
        print("Error: No sim_trace_*.bin found. Run the simulation first.")
        sys.exit(1)

    print(f"Loading trace: {trace_path}")
    header, trace = load_trace(trace_path)
    file_mb = os.path.getsize(trace_path) / 1024 / 1024
    print(f"  {len(trace)} frames ({file_mb:.0f} MB), world={header['world_size']}, "
          f"interval={header['trace_interval']}")

    events_by_id = {}
    if events_path:
        print(f"Loading events: {events_path}")
        events_by_id = load_events(events_path)
        n_births = sum(1 for evts in events_by_id.values()
                       for e in evts if e['event'] == 'birth')
        n_deaths = sum(1 for evts in events_by_id.values()
                       for e in evts if e['event'] == 'death')
        print(f"  {len(events_by_id)} entities, {n_births} births, {n_deaths} deaths")

    viewer = TraceViewer(header, trace, events_by_id)
    viewer.run()


if __name__ == '__main__':
    main()
