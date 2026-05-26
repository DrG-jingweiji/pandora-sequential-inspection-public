"""Run paper-scale experiments with shared per-instance computations.

This runner is designed for the expensive full paper run.  It avoids repeating
the same exact DP solve across Table 1, Table 2, Tables 3/4, and Table EC.1 for
the filtered paper instance stream.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pandora.policies import (
    best_committing_policy,
    index_policy,
    stp_policy,
    weitzman_policy,
    whittle_policy,
)
from pandora.solver import COND_F_OPEN, COND_P_OPEN, PandoraSolver
from pandora.utils import p_dominant_ratio, sum_of_variances
from experiments import config
from experiments.exp_p_opening import run_more_boxes_experiment
from experiments.formatting import (
    format_table_1,
    format_table_2,
    format_table_3,
    format_table_4,
    format_table_EC1,
    save_latex,
    table4_paper_columns,
)
from experiments.parallel import (
    checkpoint_path_for,
    clear_all_checkpoints,
    generate_instance_tasks,
    get_shared,
    run_parallel,
)
from experiments.run_legacy_style_comparison import _write_paper_tables
from experiments.run_paper_comparison import (
    OPTION1_LABEL,
    _build_tex,
    _compile_pdf,
    _copy_paper_figures,
    _load_pools,
    _parse_range,
)


POLICY_ORDER = ['OPT', 'INDEX', 'WHITTLE', 'STP', 'COM', 'WEITZMAN']
HEURISTIC_ORDER = ['INDEX', 'WHITTLE', 'STP', 'COM', 'WEITZMAN']
TABLE3_HEURISTIC_ORDER = ['INDEX', 'WHITTLE', 'STP', 'COM']
POLICY_FNS = [
    ('INDEX', index_policy),
    ('WHITTLE', whittle_policy),
    ('STP', stp_policy),
    ('WEITZMAN', weitzman_policy),
]


def _preset_defaults(preset: str) -> dict:
    if preset == 'full':
        return {
            'n_range': '2:9',
            'instances': 1000,
            'large_n_range': '10:16',
            'large_instances': 300,
            'more_boxes_n_range': '1:7',
            'output_subdir': 'paper_shared_full',
            'comparison_stem': 'paper_comparison_full_report',
        }
    if preset == 'smoke':
        return {
            'n_range': '2:4',
            'instances': 10,
            'large_n_range': '',
            'large_instances': 0,
            'more_boxes_n_range': '1:3',
            'output_subdir': 'paper_shared_smoke',
            'comparison_stem': 'paper_comparison_smoke_report',
        }
    return {
        'n_range': '2:7',
        'instances': 100,
        'large_n_range': '',
        'large_instances': 0,
        'more_boxes_n_range': '1:6',
        'output_subdir': 'paper_shared_N2_7',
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
    if args.comparison_stem is None:
        args.comparison_stem = defaults['comparison_stem']
    args.option = 'option1'
    if not hasattr(args, 'fresh_seed'):
        args.fresh_seed = 123
    return args


def _coverage_from_solver(solver: PandoraSolver) -> dict:
    stats = solver.get_dp_stats()
    dp_stats = stats['dp_stats']
    action_dict = solver.dp_action_dict
    n_states = len(dp_stats)
    if n_states == 0:
        return {
            'coverage_stop': 0.0,
            'coverage_f': 0.0,
            'coverage_p': 0.0,
            'coverage_total': 0.0,
            'recall_f': 1.0,
            'recall_p': 1.0,
        }

    n_stop_optimal = 0
    n_f_cond = 0
    n_p_cond = 0
    n_f_optimal = 0
    n_p_optimal = 0

    for state_tuple, sinfo in dp_stats.items():
        conds = sinfo['conditions']
        action = action_dict.get(state_tuple, 'STOP')
        if conds[COND_F_OPEN]:
            n_f_cond += 1
        if conds[COND_P_OPEN]:
            n_p_cond += 1
        if action == 'STOP':
            n_stop_optimal += 1
        elif action.startswith('F'):
            n_f_optimal += 1
        elif action.startswith('P'):
            n_p_optimal += 1

    return {
        'coverage_stop': n_stop_optimal / n_states,
        'coverage_f': n_f_cond / n_states,
        'coverage_p': n_p_cond / n_states,
        'coverage_total': (n_stop_optimal + n_f_cond + n_p_cond) / n_states,
        'recall_f': n_f_cond / n_f_optimal if n_f_optimal > 0 else 1.0,
        'recall_p': n_p_cond / n_p_optimal if n_p_optimal > 0 else 1.0,
    }


def _evaluate_heuristics(solver: PandoraSolver) -> dict:
    result = {}
    for name, policy_fn in POLICY_FNS:
        t0 = time.perf_counter()
        value = solver.evaluate_policy(policy_fn)
        result[f'{name}_value'] = float(value)
        result[f'{name}_time'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    _, com_value = best_committing_policy(solver)
    result['COM_value'] = float(com_value)
    result['COM_time'] = time.perf_counter() - t0
    return result


def _main_small_worker(N, rep_idx, indices):
    selected_boxes = get_shared('selected_boxes')
    box_list = [selected_boxes[i] for i in indices]

    solver = PandoraSolver(box_list)
    t0 = time.perf_counter()
    opt_value = solver.solve_dp()
    opt_time = time.perf_counter() - t0
    dp_stats = solver.get_dp_stats()

    record = {
        'N': N,
        'rep_idx': rep_idx,
        'indices': indices,
        'OPT_value': float(opt_value),
        'OPT_time': opt_time,
        'states_naive': int(dp_stats['num_states_created']),
        'revisits_naive': int(dp_stats['num_revisits']),
        'time_naive': opt_time,
    }
    record.update(_coverage_from_solver(solver))
    record.update(_evaluate_heuristics(solver))

    solver_plus = PandoraSolver(box_list)
    t0 = time.perf_counter()
    solver_plus.solve_dp_structured()
    time_plus = time.perf_counter() - t0
    plus_stats = solver_plus.get_dp_plus_stats()
    record.update({
        'states_plus': int(plus_stats['num_states_created']),
        'revisits_plus': int(plus_stats['num_revisits']),
        'time_plus': time_plus,
    })
    return record


def _large_policy_worker(N, rep_idx, indices):
    selected_boxes = get_shared('selected_boxes')
    box_list = [selected_boxes[i] for i in indices]
    solver = PandoraSolver(box_list)
    record = {
        'N': N,
        'rep_idx': rep_idx,
        'indices': indices,
    }
    record.update(_evaluate_heuristics(solver))
    return record


def _p_opening_worker(N, rep_idx, indices):
    selected_boxes = get_shared('selected_boxes')
    box_list = [selected_boxes[i] for i in indices]

    solver = PandoraSolver(box_list)
    opt_value = solver.solve_dp()
    n_f, n_p = solver.expected_openings('DP')
    n_total = n_f + n_p
    weitzman_value = solver.evaluate_policy(weitzman_policy)

    return {
        'N': N,
        'rep_idx': rep_idx,
        'indices': indices,
        # Matches the old P-F_ratios.ipynb figure code: N_W / (N_W + N_S).
        'p_ratio': float(n_p / n_total if n_total > 0 else 0.0),
        'p_dominant_fraction': float(p_dominant_ratio(box_list)),
        'dispersion': float(sum_of_variances(box_list)),
        'opt_value': float(opt_value),
        'weitzman_value': float(weitzman_value),
        'weitzman_ratio': float(weitzman_value / opt_value if opt_value > 0 else 1.0),
        'n_f_openings': float(n_f),
        'n_p_openings': float(n_p),
    }


def _records_for_n(records, N, n_reps):
    return [
        records[f'{N}_{rep}']
        for rep in range(n_reps)
        if f'{N}_{rep}' in records
    ]


def _write_coverage_table(records, n_range, n_instances, output_dir):
    metrics = [
        'coverage_stop',
        'coverage_f',
        'coverage_p',
        'coverage_total',
        'recall_f',
        'recall_p',
    ]
    rows = []
    for N in n_range:
        reps = _records_for_n(records, N, n_instances)
        if not reps:
            continue
        rows.append({
            'N': N,
            **{key: float(np.mean([r[key] for r in reps])) for key in metrics},
        })
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / 'table_1_coverage.csv', index=False)
    save_latex(str(output_dir / 'table_1_coverage.tex'), format_table_1(df))
    print('\nCoverage results:')
    print(df.to_string(index=False))
    return df


def _write_dp_table(records, n_range, n_instances, output_dir):
    metrics = [
        'states_naive',
        'revisits_naive',
        'time_naive',
        'states_plus',
        'revisits_plus',
        'time_plus',
    ]
    rows = []
    for N in n_range:
        reps = _records_for_n(records, N, n_instances)
        if not reps:
            continue
        row = {
            'N': N,
            **{key: float(np.mean([r[key] for r in reps])) for key in metrics},
        }
        row['runtime_ratio'] = (
            row['time_plus'] / row['time_naive']
            if row['time_naive'] > 0
            else float('inf')
        )
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / 'table_2_dp_comparison.csv', index=False)
    save_latex(str(output_dir / 'table_2_dp_comparison.tex'), format_table_2(df))
    print('\nDP comparison results:')
    print(df.to_string(index=False))
    return df


def _write_policy_tables(small_records, large_records, n_range, n_instances,
                         large_n_range, large_instances, output_dir):
    perf_rows = []
    time_rows = []
    exact_rows = []
    all_n = list(n_range) + [n for n in large_n_range if n not in n_range]

    for N in all_n:
        if N in n_range:
            reps = _records_for_n(small_records, N, n_instances)
            has_opt = True
        else:
            reps = _records_for_n(large_records, N, large_instances)
            has_opt = False
        if not reps:
            continue

        perf_row = {'N': N}
        time_row = {'N': N}
        exact_row = {'N': N}

        normalized_by_policy = {}
        for policy in POLICY_ORDER:
            if policy == 'OPT' and not has_opt:
                for metric in ['mean', 'std', 'worst']:
                    perf_row[f'{policy}_{metric}'] = None
                time_row[f'{policy}_mean'] = None
                time_row[f'{policy}_std'] = None
                continue

            values = np.array([r[f'{policy}_value'] for r in reps])
            if has_opt:
                opt_values = np.array([r['OPT_value'] for r in reps])
                normalized = np.where(opt_values > 0, values / opt_values, 1.0)
            else:
                best_values = np.maximum.reduce([
                    np.array([r[f'{p}_value'] for r in reps])
                    for p in TABLE3_HEURISTIC_ORDER
                ])
                normalized = np.where(best_values > 0, values / best_values, 1.0)

            normalized_by_policy[policy] = normalized
            perf_row[f'{policy}_mean'] = float(np.mean(normalized))
            # Match the final old Table 3 notebook: pandas groupby.std()
            # used sample standard deviation, and the small-N worst rows were
            # computed after dropping instances where any displayed heuristic
            # had normalized value zero.
            perf_row[f'{policy}_std'] = float(
                np.std(normalized, ddof=1) if len(normalized) > 1 else 0.0
            )

            times = np.array([r[f'{policy}_time'] for r in reps])
            time_row[f'{policy}_mean'] = float(np.mean(times))
            time_row[f'{policy}_std'] = float(np.std(times))

            if has_opt and policy != 'OPT':
                exact_row[f'{policy}_exact_pct'] = float(
                    np.mean((1.0 - normalized) < 1e-4)
                )

        if has_opt:
            visible = [
                normalized_by_policy[p]
                for p in TABLE3_HEURISTIC_ORDER
                if p in normalized_by_policy
            ]
            nonzero_mask = np.ones(len(reps), dtype=bool)
            if visible:
                nonzero_mask = np.logical_and.reduce([arr != 0 for arr in visible])
            for policy, normalized in normalized_by_policy.items():
                if policy == 'OPT':
                    perf_row[f'{policy}_worst'] = float(np.min(normalized))
                elif np.any(nonzero_mask):
                    perf_row[f'{policy}_worst'] = float(np.min(normalized[nonzero_mask]))
                else:
                    perf_row[f'{policy}_worst'] = float(np.min(normalized))
        else:
            for policy, normalized in normalized_by_policy.items():
                perf_row[f'{policy}_worst'] = float(np.min(normalized))

        perf_rows.append(perf_row)
        time_rows.append(time_row)
        if has_opt:
            exact_rows.append(exact_row)

    perf_df = pd.DataFrame(perf_rows)
    time_df = pd.DataFrame(time_rows)
    exact_df = pd.DataFrame(exact_rows)
    paper_exact_df = table4_paper_columns(exact_df)

    perf_df.to_csv(output_dir / 'table_3_performance.csv', index=False)
    time_df.to_csv(output_dir / 'table_EC1_runtime.csv', index=False)
    paper_exact_df.to_csv(
        output_dir / 'table_4_exact_optimality.csv',
        index=False,
        float_format='%.3f',
    )
    save_latex(str(output_dir / 'table_3_performance.tex'),
               format_table_3(perf_df, dp_cutoff=config.DP_CUTOFF))
    save_latex(str(output_dir / 'table_4_exact_optimality.tex'),
               format_table_4(paper_exact_df))
    save_latex(str(output_dir / 'table_EC1_runtime.tex'),
               format_table_EC1(time_df, dp_cutoff=config.DP_CUTOFF))

    print('\nPerformance results:')
    print(perf_df.to_string(index=False))
    print('\nExact optimality:')
    print(paper_exact_df.to_string(
        index=False,
        formatters={col: '{:.3f}'.format for col in paper_exact_df.columns if col != 'N'},
    ))
    return perf_df, time_df, paper_exact_df


def _write_p_opening_outputs(records, selected_boxes, n_range, n_instances, output_dir):
    output_keys = [
        'p_ratio',
        'p_dominant_fraction',
        'dispersion',
        'opt_value',
        'weitzman_value',
        'weitzman_ratio',
        'n_f_openings',
        'n_p_openings',
    ]
    rows = []
    for N in n_range:
        for rep in range(n_instances):
            key = f'{N}_{rep}'
            if key not in records:
                continue
            record = records[key]
            rows.append({'N': N, **{col: record[col] for col in output_keys}})

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / 'p_opening_analysis.csv', index=False)
    summary = df.groupby('N').agg({
        'p_ratio': 'mean',
        'weitzman_ratio': 'mean',
        'dispersion': 'mean',
    }).reset_index()
    print('\nP-opening summary by N:')
    print(summary.to_string(index=False))

    from experiments.figures import (
        plot_figure_EC9a,
        plot_figure_EC9b,
        plot_figure_EC10a,
        plot_figure_EC10b,
        plot_figure_EC10c,
    )

    plot_figure_EC9a(df['p_dominant_fraction'].values, df['p_ratio'].values)
    plot_figure_EC9b(df['p_dominant_fraction'].values, df['weitzman_ratio'].values)
    plot_figure_EC10c(df['dispersion'].values, df['p_ratio'].values)

    low_disp_example = None
    high_disp_example = None
    for N in reversed(list(n_range)):
        if N < 7:
            continue
        for rep in range(n_instances):
            key = f'{N}_{rep}'
            if key not in records:
                continue
            record = records[key]
            if low_disp_example is None and record['dispersion'] < 6:
                low_disp_example = [selected_boxes[i] for i in record['indices']]
            if high_disp_example is None and record['dispersion'] > 16:
                high_disp_example = [selected_boxes[i] for i in record['indices']]
            if low_disp_example is not None and high_disp_example is not None:
                break
        if low_disp_example is not None and high_disp_example is not None:
            break

    if low_disp_example is not None:
        plot_figure_EC10a(low_disp_example)
    else:
        print('  Warning: no low-dispersion example found (dispersion < 6)')

    if high_disp_example is not None:
        plot_figure_EC10b(high_disp_example)
    else:
        print('  Warning: no high-dispersion example found (dispersion > 16)')

    return df


def _redirect_outputs(output_dir):
    config.OUTPUT_DIR = str(output_dir)
    import experiments.figures as figures
    import experiments.exp_p_opening as exp_p_opening
    figures.OUTPUT_DIR = str(output_dir)
    exp_p_opening.OUTPUT_DIR = str(output_dir)


def _write_metadata(output_dir, args, main_pool, p_opening_pool):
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
        'runner': 'shared',
        'label': OPTION1_LABEL,
        'seed': config.SEED,
        'pool_source': 'bundled paper pool',
        'main_pool_after_cF_gt_cP': len(main_pool),
        'p_opening_pool': len(p_opening_pool),
        'p_opening_ratio': 'n_P / (n_P + n_F)',
        'p_opening_source_convention': 'P-F_ratios.ipynb',
        'sampling': 'np.random.RandomState(seed).randint with replacement',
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


def _run(args):
    output_dir = Path(args.output_dir).resolve()
    option_dir = output_dir / 'option_1'
    option_dir.mkdir(parents=True, exist_ok=True)
    if args.fresh and not args.skip_experiments:
        clear_all_checkpoints(str(option_dir))

    _redirect_outputs(option_dir)
    main_pool, p_opening_pool, candidates = _load_pools(args.legacy_pool_dir)
    n_range = _parse_range(args.n_range)
    large_n_range = _parse_range(args.large_n_range)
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

    if not args.skip_experiments:
        _write_metadata(option_dir, args, main_pool, p_opening_pool)

        print(f'{OPTION1_LABEL}: seed={config.SEED}, main pool={len(main_pool)}, '
              f'unfiltered pool={len(p_opening_pool)}')

        if not args.skip_figures:
            import experiments.figures as figures
            figures.plot_figure_3(main_pool)
            figures.plot_figure_EC8(p_opening_pool, candidates)

        benchmark_range = n_range + [n for n in large_n_range if n not in n_range]

        def _n_instances(N):
            return args.instances if N <= config.DP_CUTOFF else args.large_instances

        benchmark_tasks = generate_instance_tasks(
            benchmark_range,
            _n_instances,
            len(main_pool),
            config.SEED,
            legacy_sampling=True,
        )
        small_tasks = [task for task in benchmark_tasks if task[1] in n_range]
        large_tasks = [task for task in benchmark_tasks if task[1] in large_n_range]

        small_records = run_parallel(
            _main_small_worker,
            small_tasks,
            shared_data={'selected_boxes': main_pool},
            n_workers=args.workers,
            checkpoint_path=checkpoint_path_for(str(option_dir), 'shared_main_option_seed0'),
            desc='Shared main',
        )

        large_records = {}
        if large_tasks:
            large_records = run_parallel(
                _large_policy_worker,
                large_tasks,
                shared_data={'selected_boxes': main_pool},
                n_workers=args.workers,
                checkpoint_path=checkpoint_path_for(str(option_dir), 'shared_large_option_seed0'),
                desc='Large policies',
            )

        _write_coverage_table(small_records, n_range, args.instances, option_dir)
        _write_dp_table(small_records, n_range, args.instances, option_dir)
        _write_policy_tables(
            small_records,
            large_records,
            n_range,
            args.instances,
            large_n_range,
            args.large_instances,
            option_dir,
        )

        p_tasks = generate_instance_tasks(
            p_opening_n_range,
            lambda N: p_opening_instances,
            len(p_opening_pool),
            config.SEED,
            legacy_sampling=True,
        )
        p_records = run_parallel(
            _p_opening_worker,
            p_tasks,
            shared_data={'selected_boxes': p_opening_pool},
            n_workers=args.workers,
            checkpoint_path=checkpoint_path_for(str(option_dir), 'shared_p_opening_old_way_option_seed0'),
            desc='P-opening',
        )
        _write_p_opening_outputs(p_records, p_opening_pool, p_opening_n_range,
                                 p_opening_instances, option_dir)

        run_more_boxes_experiment(n_range=more_boxes_n_range, n_workers=args.workers)

    if not args.skip_pdf:
        paper_tables = _write_paper_tables(output_dir)
        paper_figures = _copy_paper_figures(
            output_dir,
            args.reference_figure_dir,
            args.reference_figure3,
        )
        tex_path = _build_tex(output_dir, paper_tables, paper_figures,
                              option_dir, output_dir / 'option_2', args)
        pdf_path = _compile_pdf(tex_path)
        print(f'Comparison PDF: {pdf_path}')

    print('Shared paper run complete.')


def main():
    parser = argparse.ArgumentParser(
        description='Run paper experiments with shared per-instance computations.'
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
    parser.add_argument('--legacy-pool-dir', default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--comparison-stem', default=None)
    parser.add_argument('--fresh-seed', type=int, default=123)
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--skip-pdf', action='store_true')
    parser.add_argument('--skip-experiments', action='store_true')
    parser.add_argument('--skip-figures', action='store_true')
    parser.add_argument('--reference-figure-dir', default=None)
    parser.add_argument('--reference-figure3', default=None)
    args = _apply_defaults(parser.parse_args())
    _run(args)


if __name__ == '__main__':
    main()
