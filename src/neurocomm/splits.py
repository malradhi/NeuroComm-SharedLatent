import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def _assign_grouped_fraction(df, group_col, strata_cols, seed, fracs=(0.8, 0.1, 0.1)):
    rng = np.random.default_rng(seed)
    out = df.copy()
    out['split'] = ''
    strata_cols = [c for c in strata_cols if c in df.columns]
    groups = [((), df)] if not strata_cols else list(df.groupby(strata_cols, dropna=False))
    for _, sub in groups:
        ids = sub[group_col].astype(str).unique().copy()
        rng.shuffle(ids)
        n = len(ids)
        ntr = int(round(fracs[0] * n))
        nv = int(round(fracs[1] * n))
        train = set(ids[:ntr])
        val = set(ids[ntr:ntr + nv])
        s = sub[group_col].astype(str)
        out.loc[sub.index, 'split'] = np.where(
            s.isin(train), 'train', np.where(s.isin(val), 'val', 'test')
        )
    return out


def _normalized_text(series):
    return series.fillna('').astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)


def _zuco_group_ids(df):
    """Global linguistic identities for leakage-safe ZuCo splitting.

    """
    if 'target_text' in df.columns and _normalized_text(df['target_text']).ne('').any():
        text = _normalized_text(df['target_text'])
        if 'sentence_id' in df.columns:
            fallback = df['sentence_id'].astype(str)
            return text.where(text.ne(''), fallback)
        return text
    if 'sentence_id' not in df.columns:
        raise ValueError('ZuCo manifest needs target_text or sentence_id')
    return df['sentence_id'].astype(str)


def split_zuco_sentence(df, seed=13):
    """Global 80/10/10 sentence split with duplicate text locked to one partition.

    """
    work = df.copy()
    work['_sentence_group'] = _zuco_group_ids(work)

    # One row per linguistic identity. A duplicate spanning multiple strata is
    # assigned a deterministic canonical stratum (first sorted occurrence), so
    # the identity remains indivisible while approximate stratification is kept.
    sort_cols = [c for c in ('corpus', 'paradigm') if c in work.columns]
    unique = work.sort_values(sort_cols + ['_sentence_group'] if sort_cols else ['_sentence_group'])
    unique = unique.drop_duplicates('_sentence_group', keep='first')
    strata = [c for c in ('corpus', 'paradigm') if c in unique.columns]
    assigned = _assign_grouped_fraction(unique, '_sentence_group', strata, seed)
    mapping = dict(zip(assigned['_sentence_group'].astype(str), assigned['split']))
    out = df.copy()
    out['split'] = work['_sentence_group'].astype(str).map(mapping).values
    return out


def split_zuco_loso(df, held_out_subject, sentence_disjoint=False, val_subject=None):
    if held_out_subject is None:
        raise ValueError('held_out_subject is required for ZuCo LOSO')
    out = df.copy()
    out['_sentence_group'] = _zuco_group_ids(out)
    out['split'] = 'train'
    test = out.subject.astype(str) == str(held_out_subject)
    if not test.any():
        raise ValueError(f'held-out subject not found: {held_out_subject}')
    out.loc[test, 'split'] = 'test'
    if sentence_disjoint:
        held = set(out.loc[test, '_sentence_group'].astype(str))
        leak = (~test) & out['_sentence_group'].astype(str).isin(held)
        out = out.loc[~leak].copy()
    candidates = sorted(set(out.loc[out.split == 'train', 'subject'].astype(str)))
    if not candidates:
        raise ValueError('No training subjects remain')
    val_subject = str(val_subject or candidates[0])
    out.loc[out.subject.astype(str) == val_subject, 'split'] = 'val'
    return out.drop(columns=['_sentence_group'])


def split_visual_grouped(df, seed=13):
    """Conservative visual EEG split.

    """
    if 'image_id' in df.columns and df.image_id.notna().all():
        return _assign_grouped_fraction(df, 'image_id', [], seed)
    if 'block_id' in df.columns and df.block_id.notna().all():
        work = df.copy()
        if 'subject' in work.columns:
            work['_block_group'] = work.subject.astype(str) + '::' + work.block_id.astype(str)
            out = _assign_grouped_fraction(work, '_block_group', [], seed)
            return out.drop(columns=['_block_group'])
        return _assign_grouped_fraction(df, 'block_id', [], seed)
    raise ValueError('Visual manifest needs image_id or block_id for grouped splitting')


def split_swpd_fold(df, fold=0, n_splits=10, group_col='sample_id'):
    gids = np.array(sorted(df[group_col].astype(str).unique()))
    if len(gids) < n_splits:
        raise ValueError(f'{n_splits} folds requested but only {len(gids)} unique {group_col} values exist')
    kf = KFold(n_splits=n_splits, shuffle=False)
    splits = list(kf.split(gids))
    fold %= n_splits
    test_ids = set(gids[splits[fold][1]])
    val_fold = (fold + 1) % n_splits
    val_ids = set(gids[splits[val_fold][1]])
    out = df.copy()
    s = out[group_col].astype(str)
    out['split'] = np.where(s.isin(test_ids), 'test', np.where(s.isin(val_ids), 'val', 'train'))
    return out


def split_swpd_word_disjoint(df, fold=0, n_splits=10):
    if 'word_id' not in df.columns:
        df = df.copy()
        df['word_id'] = _normalized_text(df.target_text)
    return split_swpd_fold(df, fold, n_splits, group_col='word_id')


def assert_no_group_leakage(df, group_col):
    sets = {s: set(df.loc[df.split == s, group_col].astype(str)) for s in ('train', 'val', 'test')}
    assert not (sets['train'] & sets['val'])
    assert not (sets['train'] & sets['test'])
    assert not (sets['val'] & sets['test'])


def split_swpd_loso(df, held_out_subject, val_subject=None, word_disjoint=False):
    if held_out_subject is None:
        raise ValueError('held_out_subject is required for SWPD LOSO')
    out = df.copy()
    out['split'] = 'train'
    test = out.subject.astype(str) == str(held_out_subject)
    if not test.any():
        raise ValueError(f'held-out subject not found: {held_out_subject}')
    out.loc[test, 'split'] = 'test'
    if word_disjoint:
        held = set(_normalized_text(out.loc[test, 'target_text']))
        leak = (~test) & _normalized_text(out.target_text).isin(held)
        out = out.loc[~leak].copy()
    candidates = sorted(set(out.loc[out.split == 'train', 'subject'].astype(str)))
    if not candidates:
        raise ValueError('No training subjects remain')
    val_subject = str(val_subject or candidates[0])
    out.loc[out.subject.astype(str) == val_subject, 'split'] = 'val'
    return out
