#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Grafica formas de onda de spikes por cluster.

Este script lee Waveforms.csv y labels_umap.npy para un electrodo procesado
y genera una figura con las formas de onda de cada cluster usando colores
coherentes.
"""

import argparse
import os
from os.path import abspath, dirname, exists, join

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rutas_pipeline import RESULTS_ROOT


def find_processed_electrode(session_dir, electrode_name):
    electrode_dir = join(session_dir, electrode_name)
    if exists(electrode_dir):
        return electrode_dir
    raise FileNotFoundError(f"No existe el directorio del electrodo: {electrode_dir}")


def load_waveforms(electrode_dir):
    path = join(electrode_dir, 'Waveforms.csv')
    if not exists(path):
        raise FileNotFoundError(f"No se encontró Waveforms.csv en {electrode_dir}")
    return pd.read_csv(path, header=None).values.astype(np.float32)


def load_labels(electrode_dir):
    labels_path = join(electrode_dir, 'Unsupervised_UMAP_Smart', 'labels_umap.npy')
    if not exists(labels_path):
        raise FileNotFoundError(f"No se encontró labels_umap.npy en {labels_path}")
    return np.load(labels_path)


def sample_spikes_per_cluster(waveforms, labels, max_per_cluster=200, seed=42):
    rng = np.random.default_rng(seed)
    sampled_rows = []
    sampled_labels = []
    for cluster in np.unique(labels):
        idx = np.where(labels == cluster)[0]
        if len(idx) == 0:
            continue
        if len(idx) > max_per_cluster:
            idx = rng.choice(idx, size=max_per_cluster, replace=False)
        sampled_rows.append(waveforms[idx])
        sampled_labels.append(np.full(len(idx), cluster, dtype=labels.dtype))
    if len(sampled_rows) == 0:
        return np.empty((0, waveforms.shape[1]), dtype=waveforms.dtype), np.empty((0,), dtype=labels.dtype)
    return np.vstack(sampled_rows), np.concatenate(sampled_labels)


def plot_waveforms(waveforms, labels, electrode_name, output_path, show_mean=True):
    unique_labels = np.unique(labels)
    cmap = plt.cm.Spectral
    min_label, max_label = np.min(labels), np.max(labels)
    if min_label == max_label:
        norm = plt.Normalize(vmin=min_label - 0.5, vmax=max_label + 0.5)
    else:
        norm = plt.Normalize(vmin=min_label, vmax=max_label)
    cluster_colors = {label: cmap(norm(label)) for label in unique_labels}

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(waveforms.shape[1])

    sampled_waveforms, sampled_labels = sample_spikes_per_cluster(waveforms, labels, max_per_cluster=250)
    for wf, lbl in zip(sampled_waveforms, sampled_labels):
        color = cluster_colors[lbl]
        alpha = 0.12 if lbl != -1 else 0.06
        ax.plot(x, wf, color=color, alpha=alpha, linewidth=0.7)

    if show_mean:
        for lbl in unique_labels:
            mask = labels == lbl
            if not np.any(mask):
                continue
            mean_wf = np.mean(waveforms[mask], axis=0)
            ax.plot(x, mean_wf, color=cluster_colors[lbl], linewidth=2.2, label=f'Cluster {int(lbl)}')

    ax.set_title(f'Waveforms por cluster — {electrode_name}')
    ax.set_xlabel('Muestra (índice temporal)')
    ax.set_ylabel('Voltaje filtrado (u.a.)')
    ax.legend(frameon=False, fontsize='small', ncol=min(3, len(unique_labels)))
    ax.grid(True, alpha=0.18)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Grafica waveforms de clusters para un electrodo procesado.')
    parser.add_argument('--processed-root', default=str(RESULTS_ROOT), help='Carpeta base de datos procesados')
    parser.add_argument('--session', required=True, help='Nombre de la sesión en data_processed')
    parser.add_argument('--electrode', required=True, help='Nombre del electrodo, p.ej. e128')
    parser.add_argument('--output', default=None, help='Ruta de salida para la imagen PNG')
    args = parser.parse_args()

    session_dir = abspath(args.processed_root)
    electrode_path = find_processed_electrode(join(session_dir, args.session), args.electrode)

    waveforms = load_waveforms(electrode_path)
    labels = load_labels(electrode_path)

    if waveforms.shape[0] != labels.shape[0]:
        raise ValueError(f'El número de waveforms ({waveforms.shape[0]}) no coincide con el número de labels ({labels.shape[0]})')

    output_path = args.output or join(electrode_path, f'{args.electrode}_cluster_waveforms.png')
    plot_waveforms(waveforms, labels, f'{args.session} {args.electrode}', output_path)
    print(f'Guardado: {output_path}')


if __name__ == '__main__':
    main()
