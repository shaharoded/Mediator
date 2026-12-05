# Paste this file into one new VM notebook cell. It only reads aggregate results.
from pathlib import Path

import pandas as pd

REPORT = 'outcomes'  # outcomes, publication, components, cohort, or figures
run = Path('/home/jovyan/workspace/notebooks/code/mediator-deploy/backend/data/analysis/causality_revision/revision_e1va3c4s')
whole = run / 'whole_admission'
primary = run / '48h'


def print_table(title, frame, columns=None):
    print(f'\n{title}')
    if frame.empty:
        print('No rows.')
        return
    if columns is not None:
        frame = frame.reindex(columns=columns.split())
    print(frame.to_csv(sep='|', index=False, float_format='%.6g', na_rep='NA'), end='')


def read_outcomes(path):
    try:
        rows = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    rows['outcome'] = rows.outcome.str.replace('_EVENT$', '', regex=True).replace({
        'SEVERE_HYPERGLYCEMIA': 'Severe hyper', 'HYPERGLYCEMIA': 'Hyper',
        'SEVERE_HYPOGLYCEMIA': 'Severe hypo', 'HYPOGLYCEMIA': 'Hypo',
        'KIDNEY_COMPLICATION': 'Kidney', 'CARDIO-VASCULAR_DISORDER': 'Cardiovascular',
    })
    return rows


print(f'{run.name} | {REPORT}')
if REPORT == 'outcomes':
    weighted = read_outcomes(primary / 'weighted_models.csv')
    overall = weighted.loc[weighted.component.eq('overall')]
    main = overall.loc[overall.analysis.eq('corrected')]
    print_table('48 h weighted risks per 1,000 | RD = high minus low', main.rename(columns={
        'risk_low_per_1000': 'low_risk', 'risk_high_per_1000': 'high_risk',
        'risk_difference_per_1000': 'RD', 'rd_ci_low': 'RD_low', 'rd_ci_high': 'RD_high',
    }), 'outcome n low_risk high_risk RD RD_low RD_high p_fdr')
    checks = ['paired_routine_removed', 'paired_all_monitoring_removed', 'documented_diabetes',
              'early_profile_sensitivity', 'glycemic_onset_risk_set', 'all_followup_recorded_events']
    for name in checks:
        rows = overall.loc[overall.analysis.eq(name)].copy()
        if name == 'early_profile_sensitivity':
            rows = rows.loc[rows.outcome.isin(['Hyper', 'Severe hyper', 'Hypo', 'Severe hypo', 'DEATH'])]
        print_table(name, rows, 'outcome group n OR ci_low ci_high max_abs_smd status')
    failed = overall.loc[overall.analysis.eq('corrected_stratified') &
                         overall.status.eq('propensity fit did not converge')]
    print_table('48 h stratified propensity diagnostics', failed,
                'outcome group n propensity_iterations propensity_rank propensity_gradient')
    balance = read_outcomes(primary / 'covariate_balance.csv')
    balance = balance.loc[balance.analysis.eq('corrected') & balance.component.eq('overall')]
    for outcome in ('Hyper', 'DEATH'):
        print_table(f'48 h {outcome} covariate balance', balance.loc[balance.outcome.eq(outcome)],
                    'covariate smd_before smd_after')
    print_table('48 h weight overlap and effective sample size', main,
                'outcome overlap_low_p05 overlap_low_p95 overlap_high_p05 overlap_high_p95 ess_low ess_high')
    print_table('48 h early cohort entry', pd.read_csv(primary / 'entry_and_early_glycemia.csv'))
    print_table('48 h continuous adherence', read_outcomes(primary / 'continuous_models.csv'),
                'outcome n OR_per_0_1 ci_low ci_high risk_p25_per_1000 risk_p75_per_1000 status')
    print_table('48 h aligned hypoglycemia comparisons', read_outcomes(primary / 'hypoglycemia_aligned_comparison.csv'))

elif REPORT == 'publication':
    trends = pd.read_csv(whole / 'hospital_interrupted_time_series.csv')
    for (month, model), rows in trends.groupby(['break_month', 'model'], sort=False):
        print_table(f'{month} | {model} | percentage points, slopes per month', rows,
                    'site term estimate_pp ci_low_pp ci_high_pp status')

elif REPORT == 'components':
    weighted = read_outcomes(primary / 'weighted_models.csv')
    components = weighted.loc[weighted.analysis.eq('component')].copy()
    print_table('48 h component weighting | fit counts',
                components.groupby(['outcome', 'status']).size().reset_index(name='components'))
    selected = components.loc[components.p_fdr.lt(.05) & components.status.eq('ok')].copy()
    selected['component'] = selected.component.str.removeprefix('component:')
    print_table('48 h balanced component associations | FDR < .05', selected,
                'outcome component n OR ci_low ci_high max_abs_smd p_fdr')
    print_table('48 h joint Firth fits', read_outcomes(primary / 'component_firth_audit.csv'),
                'outcome n events features status')
    firth = read_outcomes(primary / 'component_firth.csv')
    if not firth.empty:
        firth = firth.loc[firth.p_fdr.lt(.05)].copy()
        firth['feature'] = firth.feature.str.removeprefix('component:')
    print_table('48 h joint Firth associations | FDR < .05', firth,
                'outcome feature OR_per_SD ci_low ci_high p_fdr')

elif REPORT == 'cohort':
    for file in sorted(whole.glob('table1_*.csv')):
        print_table(file.stem, pd.read_csv(file))
    print_table('Patients across periods', pd.read_csv(whole / 'patient_period_overlap.csv'))
    coverage = pd.read_csv(whole / 'table2_scored_denominators.csv')
    print_table('Table 2 whole-cohort denominators', coverage.loc[coverage.site.eq('All') & coverage.period.eq('All')],
                'pattern aspect cohort_admissions scored_admissions scored_opportunities')
    print('\nSource field availability')
    print((whole / 'source_field_availability.json').read_text(encoding='utf-8'))
    inventory = pd.read_csv(whole / 'clinical_concept_inventory.csv')
    # Admission counts in this file are specific to each hospital, period, concept and unit.
    inventory = inventory.groupby(['ConceptName', 'unit'], dropna=False).records.sum().reset_index()
    print_table('Clinical source concepts, units and record counts', inventory)
    keto = whole / 'ketoacidosis_source_overlap.csv'
    if keto.is_file():
        overlap = pd.read_csv(keto).drop(columns=['site', 'period'])
        print_table('Ketoacidosis source overlap', overlap.groupby(list(overlap.columns[:-1])).admissions.sum().reset_index())

elif REPORT == 'figures':
    for name in ('figure1_hospital_monthly_adherence', 'figure2_adjusted_mortality_curve'):
        figure = whole / f'{name}.png'
        print(f'\n{name}')
        if figure.is_file():
            from IPython.display import Image, display

            display(Image(filename=str(figure)))
        else:
            print('Plot file is absent.')
    monthly = pd.read_csv(whole / 'figure1_monthly_site_scores.csv')
    for site, rows in monthly.groupby('site'):
        print_table(f'Figure 1 monthly values | {site}', rows, 'month admissions mean_score')
    print_table('Figure 2 bin data', pd.read_csv(whole / 'figure2_mortality_score_bins.csv'))
    print_table('Figure 2 adjusted curve', pd.read_csv(whole / 'figure2_adjusted_mortality_curve.csv'))

else:
    raise ValueError('REPORT must be outcomes, publication, components, cohort, or figures.')
