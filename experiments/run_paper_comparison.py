"""Build a paper/code comparison report.

The generated options use distinct box-pool paths:

* Option 1, "Replicate More": old seed-0 RandomState sampling from the
  c_F > c_P filtered bundled paper pool.
* Option 2, "Fresh": a newly generated legacy-style box pool and sampling
  stream using a fresh seed.

This is intended for visual diagnostics, not as the full paper-scale command.
Use ``--preset full`` only when you are ready for the long run.
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pandora.instance_generator import (
    bundled_legacy_pool_dir,
    generate_legacy_style_prototypical_boxes,
    load_legacy_box_pool,
)
from experiments import config
from experiments.parallel import clear_all_checkpoints
from experiments.run_legacy_style_comparison import (
    _write_paper_tables,
)


OPTION1_LABEL = 'Option 1: Replicate More'
OPTION2_LABEL = 'Option 2: Fresh'


def _parse_range(spec):
    if spec is None:
        return []
    spec = str(spec).strip()
    if not spec:
        return []
    if ':' in spec:
        start, end = [int(x.strip()) for x in spec.split(':', 1)]
        if end < start:
            raise ValueError(f'invalid range {spec!r}')
        return list(range(start, end + 1))
    return [int(x.strip()) for x in spec.split(',') if x.strip()]


def _range_text(values):
    values = list(values or [])
    if not values:
        return 'no rows'
    if values == list(range(values[0], values[-1] + 1)):
        return f'$N={values[0]},\\ldots,{values[-1]}$'
    return '$N=' + ','.join(str(v) for v in values) + '$'


def _preset_defaults(preset):
    if preset == 'full':
        return {
            'n_range': '2:9',
            'instances': 1000,
            'large_n_range': '10:16',
            'large_instances': 300,
            'more_boxes_n_range': '1:7',
            'output_subdir': 'paper_comparison_full',
            'comparison_stem': 'paper_comparison_full_report',
        }
    if preset == 'smoke':
        return {
            'n_range': '2:4',
            'instances': 10,
            'large_n_range': '',
            'large_instances': 0,
            'more_boxes_n_range': '1:3',
            'output_subdir': 'paper_comparison_smoke',
            'comparison_stem': 'paper_comparison_smoke_report',
        }
    return {
        'n_range': '2:7',
        'instances': 100,
        'large_n_range': '',
        'large_instances': 0,
        'more_boxes_n_range': '1:6',
        'output_subdir': 'paper_comparison_N2_7',
        'comparison_stem': 'paper_comparison_N2_7_report',
    }


def _apply_defaults(args):
    defaults = _preset_defaults(args.preset)
    for key, value in defaults.items():
        if key == 'output_subdir':
            continue
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.output_dir is None:
        args.output_dir = os.path.join(
            os.path.dirname(__file__), '..', 'output', defaults['output_subdir']
        )
    return args


def _load_pools(pool_dir, generate_pool=False, pool_seed=config.SEED):
    if generate_pool:
        selected_unfiltered, all_candidates = generate_legacy_style_prototypical_boxes(
            config.NUM_PROTOTYPICAL_BOXES,
            config.BOX_DISTANCE,
            rng=random.Random(pool_seed),
            max_attempts=50000,
            return_all=True,
            filter_cF_gt_cP=False,
            require_p_dominant=False,
        )
        main_pool = [box for box in selected_unfiltered if box.c_F > box.c_P]
        return main_pool, selected_unfiltered, all_candidates

    if pool_dir is None:
        pool_dir = bundled_legacy_pool_dir()
    main_pool = load_legacy_box_pool(pool_dir=pool_dir, filter_cF_gt_cP=True)
    unfiltered_pool = load_legacy_box_pool(pool_dir=pool_dir,
                                           filter_cF_gt_cP=False)

    # The bundled old pool stores the selected boxes, but not the rejected
    # candidate history needed for the blue background in Figure EC.8.  Rebuild
    # a legacy-style candidate cloud for visualization only; experiment results
    # still use the bundled selected pool above.
    _, visualization_candidates = generate_legacy_style_prototypical_boxes(
        len(unfiltered_pool),
        config.BOX_DISTANCE,
        rng=random.Random(config.SEED),
        max_attempts=50000,
        return_all=True,
        filter_cF_gt_cP=False,
        require_p_dominant=False,
    )
    return main_pool, unfiltered_pool, visualization_candidates


def _redirect_experiment_outputs(output_dir):
    config.OUTPUT_DIR = str(output_dir)

    import experiments.figures as figures
    import experiments.exp_coverage as exp_coverage
    import experiments.exp_dp_comparison as exp_dp_comparison
    import experiments.exp_policy_benchmark as exp_policy_benchmark
    import experiments.exp_p_opening as exp_p_opening

    for module in [
        figures,
        exp_coverage,
        exp_dp_comparison,
        exp_policy_benchmark,
        exp_p_opening,
    ]:
        module.OUTPUT_DIR = str(output_dir)

    return figures, exp_coverage, exp_dp_comparison, exp_policy_benchmark, exp_p_opening


def _write_metadata(output_dir, label, seed, args, main_pool, p_opening_pool,
                    pool_source='bundled paper pool', pool_seed=None,
                    ec8_blue_cloud=None):
    p_opening_n_range = _parse_range(
        args.p_opening_n_range if args.p_opening_n_range is not None
        else args.n_range
    )
    p_opening_instances = (
        args.p_opening_instances
        if args.p_opening_instances is not None
        else args.instances
    )
    metadata = {
        'label': label,
        'seed': seed,
        'pool_source': pool_source,
        'pool_seed': pool_seed,
        'main_pool_after_cF_gt_cP': len(main_pool),
        'p_opening_pool': len(p_opening_pool),
        'p_opening_ratio': 'n_P / (n_P + n_F)',
        'p_opening_source_convention': 'P-F_ratios.ipynb',
        'sampling': 'np.random.RandomState(seed).randint with replacement',
        'ec8_blue_cloud': ec8_blue_cloud or (
            'regenerated legacy-style candidate history for visualization only; '
            'the bundled old selected pool does not store rejected candidates'
        ),
        'n_range': _parse_range(args.n_range),
        'instances': args.instances,
        'large_n_range': _parse_range(args.large_n_range),
        'large_instances': args.large_instances,
        'p_opening_n_range': p_opening_n_range,
        'p_opening_instances': p_opening_instances,
        'more_boxes_n_range': _parse_range(args.more_boxes_n_range),
    }
    with open(output_dir / 'run_metadata.json', 'w', encoding='utf-8') as fh:
        json.dump(metadata, fh, indent=2)


def _run_one_option(output_dir, label, seed, args, generate_pool=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        clear_all_checkpoints(str(output_dir))

    figures, exp_coverage, exp_dp_comparison, exp_policy_benchmark, exp_p_opening = (
        _redirect_experiment_outputs(output_dir)
    )

    main_pool, p_opening_pool, candidates = _load_pools(
        args.legacy_pool_dir,
        generate_pool=generate_pool,
        pool_seed=seed,
    )
    if generate_pool:
        pool_source = 'legacy-style generated pool'
        pool_seed = seed
        ec8_note = (
            'legacy-style candidate history generated with the same seed as '
            'the option-2 box pool; red triangles are the selected boxes'
        )
    else:
        pool_source = 'bundled paper pool'
        pool_seed = None
        ec8_note = None
    checkpoint_tag = (
        f'option_generated_pool_seed{seed}' if generate_pool
        else f'option_seed{seed}'
    )
    print(f'{label}: seed={seed}, pool={pool_source}, '
          f'main pool={len(main_pool)}, unfiltered pool={len(p_opening_pool)}')
    _write_metadata(
        output_dir,
        label,
        seed,
        args,
        main_pool,
        p_opening_pool,
        pool_source=pool_source,
        pool_seed=pool_seed,
        ec8_blue_cloud=ec8_note,
    )

    n_range = _parse_range(args.n_range)
    large_n_range = _parse_range(args.large_n_range)
    benchmark_range = n_range + [n for n in large_n_range if n not in n_range]
    more_boxes_n_range = _parse_range(args.more_boxes_n_range)
    p_opening_n_range = _parse_range(
        args.p_opening_n_range if args.p_opening_n_range is not None
        else args.n_range
    )
    p_opening_instances = (
        args.p_opening_instances
        if args.p_opening_instances is not None
        else args.instances
    )

    figures.plot_figure_3(main_pool)
    figures.plot_figure_EC8(p_opening_pool, candidates)

    exp_coverage.run_coverage_experiment(
        n_range=n_range,
        n_instances=args.instances,
        seed=seed,
        selected_boxes=main_pool,
        n_workers=args.workers,
        legacy_sampling=True,
        checkpoint_tag=checkpoint_tag,
    )
    exp_dp_comparison.run_dp_comparison(
        n_range=n_range,
        n_instances=args.instances,
        seed=seed,
        selected_boxes=main_pool,
        n_workers=args.workers,
        legacy_sampling=True,
        checkpoint_tag=checkpoint_tag,
    )
    exp_policy_benchmark.run_policy_benchmark(
        n_range=benchmark_range,
        n_instances_small=args.instances,
        n_instances_large=args.large_instances,
        seed=seed,
        selected_boxes=main_pool,
        n_workers=args.workers,
        legacy_sampling=True,
        write_exact_table=True,
        checkpoint_tag=checkpoint_tag,
    )
    exp_p_opening.run_p_opening_analysis(
        n_range=p_opening_n_range,
        n_instances=p_opening_instances,
        seed=seed,
        selected_boxes=p_opening_pool,
        n_workers=args.workers,
        legacy_sampling=True,
        checkpoint_tag=f'old_way_{checkpoint_tag}',
    )
    exp_p_opening.run_more_boxes_experiment(
        n_range=more_boxes_n_range,
        n_workers=args.workers,
    )


def _tex_path(path):
    path = Path(path)
    return path.resolve().as_posix()


def _input_tex(path):
    path = Path(path)
    if not path.exists():
        return r'\noindent\emph{Not available in this run.}'
    return rf'\input{{{_tex_path(path)}}}'


def _strip_table_environment(src, dst):
    src = Path(src)
    if not src.exists():
        return None
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    stripped = []
    for line in src.read_text(encoding='utf-8').splitlines():
        compact = line.strip()
        if (
            compact.startswith(r'\begin{table}')
            or compact.startswith(r'\end{table}')
            or compact == r'\centering'
            or compact in (r'\scriptsize', r'\footnotesize')
            or compact.startswith(r'\caption')
            or compact.startswith(r'\label')
            or compact.startswith(r'\begin{adjustbox}')
            or compact.startswith(r'\end{adjustbox}')
        ):
            continue
        stripped.append(line)
    dst.write_text('{' + '%\n' + '\n'.join(stripped) + '\n}%\n',
                   encoding='utf-8')
    return dst


def _table_input(src, output_dir, name):
    stripped = _strip_table_environment(src, output_dir / 'tables_for_report' / name)
    if stripped is None:
        return r'\noindent\emph{Not available in this run.}'
    return _input_tex(stripped)


def _figure_tex(path):
    path = Path(path)
    if not path.exists():
        return (
            r'\fbox{\begin{minipage}[c][0.35\textheight][c]{0.92\linewidth}'
            r'\centering\emph{Not available in this run.}'
            r'\end{minipage}}'
        )
    return rf'\includegraphics[width=\linewidth,height=0.72\textheight,keepaspectratio]{{{_tex_path(path)}}}'


def _copy_tree_if_exists(src_dir, dst_dir):
    if src_dir is None:
        return
    src_dir = Path(src_dir)
    if not src_dir.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file():
            shutil.copyfile(item, dst_dir / item.name)


def _copy_if_exists(src, dst):
    if not src:
        return None
    src = Path(src)
    if not src.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def _copy_first_existing(src_dir, src_names, dst):
    if src_dir is None:
        return None
    for src_name in src_names:
        copied = _copy_if_exists(src_dir / src_name, dst)
        if copied is not None:
            return copied
    return None


def _copy_paper_figures(output_dir, reference_figure_dir, reference_figure3):
    ref_out = output_dir / 'paper_reference_figures'
    ref_dir = Path(reference_figure_dir) if reference_figure_dir else None
    if ref_dir is not None and not ref_dir.exists():
        ref_dir = None

    if reference_figure3 is None and ref_dir is not None:
        candidate = ref_dir / 'figure_3_prototypical_boxes_paper.png'
        if candidate.exists():
            reference_figure3 = candidate

    copied = {
        'figure_3': _copy_if_exists(
            reference_figure3,
            ref_out / 'figure_3_prototypical_boxes_paper.png',
        )
    }
    mapping = {
        'figure_EC8': (
            ['figure_EC8_prototypical_box_generation_paper.png',
             'boxes_scatter.png'],
            'figure_EC8_prototypical_box_generation_paper.png',
        ),
        'figure_EC9a': (
            ['figure_EC9_left_p_ratio_paper.png',
             'when_P_is_important.png'],
            'figure_EC9_left_p_ratio_paper.png',
        ),
        'figure_EC9b': (
            ['figure_EC9_right_weitzman_paper.png',
             'Weitzman_performance.png'],
            'figure_EC9_right_weitzman_paper.png',
        ),
        'figure_EC10a': (
            ['figure_EC10_upper_left_low_dispersion_paper.png',
             'boxes_scatter_small_dispersion.png'],
            'figure_EC10_upper_left_low_dispersion_paper.png',
        ),
        'figure_EC10b': (
            ['figure_EC10_upper_right_high_dispersion_paper.png',
             'boxes_scatter_big_dispersion.png'],
            'figure_EC10_upper_right_high_dispersion_paper.png',
        ),
        'figure_EC10c': (
            ['figure_EC10_lower_left_dispersion_paper.png',
             'P_F_dispersion.png'],
            'figure_EC10_lower_left_dispersion_paper.png',
        ),
        'figure_EC10d': (
            ['figure_EC10_lower_right_more_boxes_paper.png',
             'more_boxes.png'],
            'figure_EC10_lower_right_more_boxes_paper.png',
        ),
    }
    for key, (src_names, dst_name) in mapping.items():
        copied[key] = _copy_first_existing(ref_dir, src_names, ref_out / dst_name)
    return copied


def _build_tex(output_dir, paper_tables, paper_figures, opt1_dir, opt2_dir, args):
    n_range = _parse_range(args.n_range)
    large_n_range = _parse_range(args.large_n_range)
    n_text = _range_text(n_range)
    large_text = _range_text(large_n_range)
    generated_count = (
        f'Option panels average {args.instances} instances for each {n_text}.'
    )
    if large_n_range:
        generated_count += (
            f' Heuristic-only rows average {args.large_instances} instances '
            f'for each {large_text}.'
        )

    single_option = args.option != 'both'
    active_dir = opt1_dir if args.option != 'option2' else opt2_dir
    active_label = OPTION1_LABEL if args.option != 'option2' else OPTION2_LABEL

    def table_section(title, paper_file, opt_file, note, paper_h='0.265',
                      opt_h='0.205'):
        safe = title.lower().replace(' ', '_').replace(':', '').replace('.', '')
        if single_option:
            return (
                rf'\tablecompareone{{{title}}}'
                rf'{{Paper panel: full published table. {generated_count}}}'
                rf'{{{paper_h}}}{{{opt_h}}}'
                rf'{{{active_label}}}'
                rf'{{{_table_input(paper_tables / paper_file, output_dir, safe + "_paper.tex")}}}'
                rf'{{{_table_input(active_dir / opt_file, output_dir, safe + "_option.tex")}}}'
                rf'{{{note}}}' '\n'
            )
        return (
            rf'\tablecompare{{{title}}}'
            rf'{{Paper panel: full published table. {generated_count}}}'
            rf'{{{paper_h}}}{{{opt_h}}}'
            rf'{{{_table_input(paper_tables / paper_file, output_dir, safe + "_paper.tex")}}}'
            rf'{{{_table_input(opt1_dir / opt_file, output_dir, safe + "_option1.tex")}}}'
            rf'{{{_table_input(opt2_dir / opt_file, output_dir, safe + "_option2.tex")}}}'
            rf'{{{note}}}' '\n'
        )

    sections = []
    sections.append(table_section(
        'Table 1: Coverage and Recall Rates',
        'paper_table_1.tex',
        'table_1_coverage.tex',
        ('Option 1 uses the recovered paper instance stream: bundled paper '
         'pool, $c_F>c_P$ filter, seed 0. If Option 2 is included, it uses '
         'a freshly generated legacy-style pool and sampled instances with '
         f'fresh seed {args.fresh_seed}. Each '
         'generated panel reports the exact number of instances stated above.'),
    ))
    sections.append(table_section(
        'Table 2: Naive vs. Structured DP Comparison',
        'paper_table_2.tex',
        'table_2_dp_comparison.tex',
        ('The structural comparison should be read qualitatively; runtimes are '
         'machine-dependent and diagnostic options may use fewer rows than the '
         'full paper run.'),
    ))
    sections.append(table_section(
        'Table 3: Normalized Performance of Different Policies',
        'paper_table_3.tex',
        'table_3_performance.tex',
        ('Option 1 is the closest replication path. Option 2 checks whether '
         'the same qualitative policy ranking persists under new random '
         'instances from a new legacy-style box pool.'),
        '0.305',
        '0.175',
    ))
    sections.append(table_section(
        'Table 4: Percentage of Instances Attaining the Optimal Objective Value',
        'paper_table_4.tex',
        'table_4_exact_optimality.tex',
        ('This is the table most sensitive to the exact sampled instances. '
         'Option 1 should track the paper more closely; Option 2 is a fresh '
         'robustness check.'),
        '0.255',
        '0.195',
    ))
    sections.append(table_section(
        'Table EC.1: Runtime of Different Policies',
        'paper_table_EC1.tex',
        'table_EC1_runtime.tex',
        ('Only ordering and growth patterns should be compared literally; '
         'absolute runtimes depend on hardware and run size.'),
        '0.305',
        '0.175',
    ))

    figure_sections = [
        ('Figure 3: Prototypical Boxes',
         paper_figures.get('figure_3'),
         opt1_dir / 'figure_3_prototypical_boxes.png',
         opt2_dir / 'figure_3_prototypical_boxes.png'),
        ('Figure EC.8: Prototypical Box Generation',
         paper_figures.get('figure_EC8'),
         opt1_dir / 'figure_EC8_prototypical_boxes_selection.png',
         opt2_dir / 'figure_EC8_prototypical_boxes_selection.png'),
        ('Figure EC.9 Left: P-ratio vs. P-dominant Proportion',
         paper_figures.get('figure_EC9a'),
         opt1_dir / 'figure_EC9a_p_ratio_vs_proportion.png',
         opt2_dir / 'figure_EC9a_p_ratio_vs_proportion.png'),
        ('Figure EC.9 Right: Weitzman Ratio vs. P-dominant Proportion',
         paper_figures.get('figure_EC9b'),
         opt1_dir / 'figure_EC9b_weitzman_vs_proportion.png',
         opt2_dir / 'figure_EC9b_weitzman_vs_proportion.png'),
        ('Figure EC.10 Upper Left: Low Dispersion',
         paper_figures.get('figure_EC10a'),
         opt1_dir / 'figure_EC10a_low_dispersion.png',
         opt2_dir / 'figure_EC10a_low_dispersion.png'),
        ('Figure EC.10 Upper Right: High Dispersion',
         paper_figures.get('figure_EC10b'),
         opt1_dir / 'figure_EC10b_high_dispersion.png',
         opt2_dir / 'figure_EC10b_high_dispersion.png'),
        ('Figure EC.10 Lower Left: P-ratio vs. Dispersion',
         paper_figures.get('figure_EC10c'),
         opt1_dir / 'figure_EC10c_p_ratio_vs_dispersion.png',
         opt2_dir / 'figure_EC10c_p_ratio_vs_dispersion.png'),
        ('Figure EC.10 Lower Right: P-ratio vs. Number of Boxes',
         paper_figures.get('figure_EC10d'),
         opt1_dir / 'figure_EC10d_p_ratio_vs_num_boxes.png',
         opt2_dir / 'figure_EC10d_p_ratio_vs_num_boxes.png'),
    ]
    for title, paper_path, opt1_path, opt2_path in figure_sections:
        paper_tex = _figure_tex(paper_path) if paper_path else _figure_tex("__missing__")
        if single_option:
            active_path = opt1_path if args.option != 'option2' else opt2_path
            sections.append(
                rf'\figcompareone{{{title}}}'
                rf'{{{active_label}}}'
                rf'{{{paper_tex}}}'
                rf'{{{_figure_tex(active_path)}}}' '\n'
            )
        else:
            sections.append(
                rf'\figcompare{{{title}}}'
                rf'{{{paper_tex}}}'
                rf'{{{_figure_tex(opt1_path)}}}'
                rf'{{{_figure_tex(opt2_path)}}}' '\n'
            )

    tex = r"""
\documentclass[10pt]{article}
\usepackage[landscape,margin=0.35in]{geometry}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{adjustbox}
\usepackage{graphicx}
\usepackage{array}
\usepackage{caption}
\usepackage{amsmath}
\usepackage{longtable}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\pagestyle{plain}
\captionsetup{labelformat=empty}
\setlist[itemize]{leftmargin=1.2em,itemsep=0.2em,topsep=0.2em}
\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcommand{\tablecompare}[8]{%
  \clearpage
  \begin{center}
    {\Large\bfseries #1}\par
    \vspace{0.1em}{\small #2}\par
  \end{center}
  \vspace{-0.85em}
  \noindent\textbf{Paper, full published table}\par\vspace{-0.85em}
  \begin{center}\begin{adjustbox}{max width=\linewidth,max height=#3\textheight}#5\end{adjustbox}\end{center}
  \vspace{-0.65em}
  \noindent\textbf{Option 1: Replicate More}\par\vspace{-0.85em}
  \begin{center}\begin{adjustbox}{max width=\linewidth,max height=#4\textheight}#6\end{adjustbox}\end{center}
  \vspace{-0.65em}
  \noindent\textbf{Option 2: Fresh}\par\vspace{-0.85em}
  \begin{center}\begin{adjustbox}{max width=\linewidth,max height=#4\textheight}#7\end{adjustbox}\end{center}
  \vspace{-0.35em}
  \noindent\begin{minipage}{0.98\linewidth}\small\textbf{Notes on differences.} #8\end{minipage}
}
\newcommand{\tablecompareone}[8]{%
  \clearpage
  \begin{center}
    {\Large\bfseries #1}\par
    \vspace{0.1em}{\small #2}\par
  \end{center}
  \vspace{-0.85em}
  \noindent\textbf{Paper, full published table}\par\vspace{-0.85em}
  \begin{center}\begin{adjustbox}{max width=\linewidth,max height=#3\textheight}#6\end{adjustbox}\end{center}
  \vspace{-0.65em}
  \noindent\textbf{#5}\par\vspace{-0.85em}
  \begin{center}\begin{adjustbox}{max width=\linewidth,max height=#4\textheight}#7\end{adjustbox}\end{center}
  \vspace{-0.35em}
  \noindent\begin{minipage}{0.98\linewidth}\small\textbf{Notes on differences.} #8\end{minipage}
}
\newcommand{\figcompare}[4]{%
  \clearpage
  \begin{center}{\Large\bfseries #1}\end{center}
  \vspace{0.4em}
  \begin{minipage}[t]{0.32\linewidth}\centering\textbf{Paper}\par\vspace{0.4em}#2\end{minipage}\hfill
  \begin{minipage}[t]{0.32\linewidth}\centering\textbf{Option 1: Replicate More}\par\vspace{0.4em}#3\end{minipage}\hfill
  \begin{minipage}[t]{0.32\linewidth}\centering\textbf{Option 2: Fresh}\par\vspace{0.4em}#4\end{minipage}
}
\newcommand{\figcompareone}[4]{%
  \clearpage
  \begin{center}{\Large\bfseries #1}\end{center}
  \vspace{0.4em}
  \begin{minipage}[t]{0.48\linewidth}\centering\textbf{Paper}\par\vspace{0.4em}#3\end{minipage}\hfill
  \begin{minipage}[t]{0.48\linewidth}\centering\textbf{#2}\par\vspace{0.4em}#4\end{minipage}
}
\begin{document}
\begin{center}
{\LARGE\bfseries Paper/Code Report: Option 1 vs. Option 2}\par
\vspace{0.8em}
{\large Full published paper tables vs. public-code generated output}\par
\vspace{0.8em}
\begin{minipage}{0.9\linewidth}
\textbf{Part I} reports what is in the published paper and what this code
produced. Option 1 uses the recovered paper instance stream
as closely as possible: bundled paper pool, old $c_F>c_P$ filter, and seed 0.
Option 2 generates a new legacy-style pool and samples from it with a fresh
seed. The old folder is not used by this report.
\vspace{0.6em}

\noindent\textbf{Two modes.} \textbf{Option 1: Replicate More} is the closest
paper-replication mode available in the public code: it uses the project-local
JSON conversion of the old selected prototypical-box pool, applies the old
$c_F>c_P$ filter for the main experiments, and samples box indices with
\texttt{np.random.RandomState(0).randint} with replacement. \textbf{Option 2:
Fresh} uses the recovered legacy-style candidate-blocking generator to create a
new 100-box selected pool with seed """ + str(args.fresh_seed) + r""", applies
the same $c_F>c_P$ filter for the main experiments, and uses the same
with-replacement sampling rule with that seed. Therefore Option 1 is the mode
to compare with published numbers, whereas Option 2 is a robustness check
showing what changes under a freshly generated pool and fresh sampled
instances. For Figure EC.8, the blue background cloud in Option 1 is
regenerated from the legacy-style candidate generator because the bundled old
selected pool does not store rejected candidates; in Option 2 it is the
candidate history from the fresh pool-generation run. For Figures EC.9 and
EC.10, the public
code follows the published P-ratio definition and reports
\(n_P/(n_P+n_F)\).
\end{minipage}
\end{center}
\clearpage
\begin{center}
{\LARGE\bfseries Part I: Paper vs. New Code Output}\par
\vspace{0.4em}
{\small Option panels are diagnostic runs over """ + _range_text(n_range) + r""".}
\end{center}
""" + '\n'.join(sections) + r"""

\clearpage
\begin{center}
{\LARGE\bfseries Part II: Editor-Facing Classification}\par
\vspace{0.35em}
{\small Locations below refer to the published main-paper PDF and published e-companion PDF, not to \LaTeX{} source files.}
\end{center}

\footnotesize
\setlength{\LTleft}{0pt}
\setlength{\LTright}{0pt}
\begin{longtable}{P{0.12\linewidth}P{0.16\linewidth}P{0.30\linewidth}P{0.19\linewidth}P{0.17\linewidth}}
\toprule
\textbf{Class} & \textbf{Published-paper location} & \textbf{Current paper text} & \textbf{What the code/results show} & \textbf{Minimal change solution} \\
\midrule
\endfirsthead
\toprule
\textbf{Class} & \textbf{Published-paper location} & \textbf{Current paper text} & \textbf{What the code/results show} & \textbf{Minimal change solution} \\
\midrule
\endhead
\midrule
\multicolumn{5}{r}{\emph{continued on next page}}\\
\endfoot
\bottomrule
\endlastfoot

\textbf{Better to fix in paper wording}
&
Main paper, Section 5.1, ``Problem Instances''; published PDF p. 13 / article p. 12.
&
``To create a prototypical box \(i\), we sample five values for the support of \(V_i\) from the uniform distribution \(U(0,10)\). Every type \(T_i\) can realize up to at most three types (that is, \(|\Gamma_i|\leq 3\)). For each type, we uniformly sample the conditional distribution \(V_i\mid T_i=t\) over the support. We sample the F-opening and P-opening costs from the uniform distributions \(U(0,5)\) and \(U(0,3)\), respectively.''
&
The released code does not create the table instances by drawing a new pool from the short description in the paper. It loads the bundled 100 selected prototypical boxes, keeps the 56 boxes with \(c_F>c_P\), and samples boxes with replacement from that pool. The old generator that created the candidate pool was more specific than the paper text: most candidates used one support value from each of five intervals, and every third valid candidate used a two-support, two-type construction with different cost ranges.
&
Replace with: ``To create the candidate pool of prototypical boxes, we used the numerical instance generator supplied with the code. Most candidate boxes use five support values sampled one from each of \([0,2],[2,4],[4,6],[6,8]\), and \([8,10]\), with at most three types and costs \(c_i^F\sim U(0,5)\), \(c_i^P\sim U(0,3)\). Every third valid candidate uses the two-support, two-type generator with costs \(c_i^F\sim U(0,4)\), \(c_i^P\sim U(0,2)\). We then selected a representative subset in \((\sigma^F,\sigma^P)\)-space.'' \\
\addlinespace

\textbf{Better to fix in paper wording}
&
Online Appendix F, dispersion paragraph; e-companion p. ec54 / PDF p. 54.
&
``For each problem instance, we define dispersion as the sum of standard deviations of the P-thresholds and F-thresholds that are associated with closed boxes.''
&
The figures are generated using the sum of variances, not the sum of standard deviations. In code, dispersion is \(\operatorname{Var}(\sigma^F)+\operatorname{Var}(\sigma^P)\).
&
Replace with: ``For each problem instance, we define dispersion as the sum of the variances of the P-thresholds and F-thresholds that are associated with closed boxes.'' \\
\addlinespace

\textbf{Minor wording refinement}
&
Online Appendix F, Figure EC.10 discussion; e-companion p. ec54 / PDF p. 54.
&
``...the dispersion of the left instance is smaller than 5, while the dispersion of the right instance is greater than 20.''
&
The code chooses one low-dispersion example and one high-dispersion example for illustration. The exact thresholds used by the code are \(<6\) and \(>16\), not \(<5\) and \(>20\). This only affects the wording around the illustrative examples.
&
Replace with: ``...the left instance has relatively low dispersion, whereas the right instance has relatively high dispersion.'' This avoids committing the paper text to a threshold that is not enforced by the code. \\
\addlinespace

\textbf{Minor; no editor correction needed}
&
Main paper, Section 5.1, ``Problem Instances''; published PDF p. 13 / article p. 12.
&
``To avoid trivial cases, we only generate boxes in which \(c_i^F\geq c_i^P\) (which is why, in Figure 3, most prototypical boxes have greater P-thresholds).''
&
The code uses the strict filter \(c_i^F>c_i^P\). The paper writes \(c_i^F\geq c_i^P\). Since the costs are drawn from continuous distributions, exact equality has probability zero, so this does not change the experiments.
&
No change required. Optional exact wording: replace \(c_i^F\geq c_i^P\) with \(c_i^F>c_i^P\). \\
\addlinespace

\textbf{No paper change; report-only caveat}
&
Main paper, Section 5.1, Figure 3 and Online Appendix Figure EC.8; published main PDF p. 13 / article p. 12 and e-companion p. ec53 / PDF p. 53.
&
Figure EC.8 caption/text: ``Red triangles are those which are selected, while blue circles are those which are not.''
&
The numerical experiments use only the selected boxes. The file bundled with the code does not store the rejected boxes that appear as blue dots in Figure EC.8. Therefore the report recreates a similar blue background cloud only for visualization. The red triangles are the selected boxes used in the experiments.
&
No published-paper change. In the report, interpret the generated-panel blue dots as a visualization-only legacy-style candidate cloud and the red triangles as the actual selected pool used by the experiments. \\
\addlinespace

\textbf{No paper change; checkpoint-count caveat}
&
Main paper, Section 5.1, ``Problem Instances''; published PDF p. 13 / article p. 12.
&
``...there are 1,000 instances whose size is two to nine ... and there are 300 instances whose size is 10 to 16...''
&
The paper's sample sizes are still the target: 1,000 instances for each \(N=2,\ldots,9\) and 300 heuristic-only instances for each \(N=10,\ldots,16\). If the PDF is built before all long-running large cases finish, the table notes say exactly how many completed records were used.
&
No paper change. Keep the report notes explicit about the number of instances averaged over, as done in Part I. \\
\addlinespace

\textbf{No paper change recommended}
&
Main paper, Section 5.3.4, ``Optimality''; published PDF p. 16 / article p. 15.
&
``We notice that, overall, the performance of the latter two index policies improves with the number of boxes, and this aligns with the asymptotic optimality result (Online Corollary EC.6).''
&
The closest-replication run is the relevant run for this sentence. The sentence says ``overall,'' so it does not require exact monotonic improvement in every finite-sample row. Fresh-seed runs are useful robustness checks, but they are not the basis for changing this published sentence.
&
No change recommended. If an editor requests a conservative edit, replace with: ``We notice that \(\pi^{index}\) and \(\pi^{F^*,P^*}\) attain exact optimality substantially more often than \(\pi^W\); their finite-sample exact-optimality rates are broadly consistent with the asymptotic intuition, although not monotone in every diagnostic run.'' \\

\end{longtable}
\normalsize

\end{document}
"""
    tex_path = output_dir / f'{args.comparison_stem}.tex'
    tex_path.write_text(tex, encoding='utf-8')
    return tex_path


def _compile_pdf(tex_path):
    cmd = ['pdflatex', '-interaction=nonstopmode', tex_path.name]
    for _ in range(2):
        subprocess.run(
            cmd,
            cwd=tex_path.parent,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return tex_path.with_suffix('.pdf')


def main():
    parser = argparse.ArgumentParser(
        description='Run paper comparison diagnostics.'
    )
    parser.add_argument('--preset', default='diagnostic',
                        choices=['smoke', 'diagnostic', 'full'])
    parser.add_argument('--n-range', default=None)
    parser.add_argument('--instances', type=int, default=None)
    parser.add_argument('--large-n-range', default=None)
    parser.add_argument('--large-instances', type=int, default=None)
    parser.add_argument('--p-opening-n-range', default='1:8')
    parser.add_argument('--p-opening-instances', type=int, default=200)
    parser.add_argument('--more-boxes-n-range', default=None)
    parser.add_argument('--workers', type=int, default=config.DEFAULT_WORKERS)
    parser.add_argument(
        '--fresh-seed',
        type=int,
        default=123,
        help='Seed used for Option 2 pool generation and instance sampling.',
    )
    parser.add_argument('--legacy-pool-dir', default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--comparison-stem', default=None)
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--option', default='both',
                        choices=['both', 'option1', 'option2'],
                        help='Run both generated options, only option1, or only option2.')
    parser.add_argument('--skip-experiments', action='store_true')
    parser.add_argument('--skip-pdf', action='store_true')
    parser.add_argument('--reference-figure-dir', default=None)
    parser.add_argument('--reference-figure3', default=None)
    args = _apply_defaults(parser.parse_args())

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    opt1_dir = output_dir / 'option_1'
    opt2_dir = output_dir / 'option_2'

    if not args.skip_experiments:
        if args.option in ('both', 'option1'):
            _run_one_option(opt1_dir, OPTION1_LABEL, config.SEED, args)
        if args.option in ('both', 'option2'):
            _run_one_option(
                opt2_dir,
                OPTION2_LABEL,
                args.fresh_seed,
                args,
                generate_pool=True,
            )

    if not args.skip_pdf:
        paper_tables = _write_paper_tables(output_dir)
        paper_figures = _copy_paper_figures(
            output_dir,
            args.reference_figure_dir,
            args.reference_figure3,
        )
        tex_path = _build_tex(output_dir, paper_tables, paper_figures,
                              opt1_dir, opt2_dir, args)
        try:
            pdf_path = _compile_pdf(tex_path)
            print(f'Comparison PDF: {pdf_path}')
        except subprocess.CalledProcessError as exc:
            log_path = tex_path.with_suffix('.build.log')
            log_path.write_text(exc.stdout or '', encoding='utf-8')
            print(f'PDF build failed. Log: {log_path}')
            raise

    print('Paper comparison complete.')


if __name__ == '__main__':
    main()
