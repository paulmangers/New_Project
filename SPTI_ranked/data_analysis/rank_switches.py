def analyze_rank_switches(dl, start_idx: int = 0, end_idx: int = None,
                          verbose: bool = True):
    """
    Analyze rank switches in a DataLoader over a given index range.
    
    Reports:
      - Total number of days with at least one rank change
      - Which ranks are most volatile (switch most often)
      - Details of each switch (which permnos swapped which ranks)
    
    Args:
        dl:        DataLoader instance (already initialized)
        start_idx: start index (inclusive)
        end_idx:   end index (exclusive). If None, uses dl.T
        verbose:   if True, print details of each switch day
    
    Returns:
        dict with:
          'n_switch_days':     int, days with at least one rank change
          'n_total_days':      int, total days in range
          'switches_per_rank': (d,) array, count of identity changes per rank
          'switch_log':        list of dicts with details per switch day
    """
    import numpy as np
    import pandas as pd
    
    if end_idx is None:
        end_idx = dl.T
    
    d = dl.d
    switches_per_rank = np.zeros(d, dtype=int)
    switch_log = []
    n_switch_days = 0
    
    for i in range(max(start_idx, 1), end_idx):
        prev_map = dl.rank_permno_map[i - 1]
        curr_map = dl.rank_permno_map[i]
        
        # Find ranks where the permno changed
        changed_ranks = []
        for k in range(d):
            prev_permno = prev_map.get(k)
            curr_permno = curr_map.get(k)
            if prev_permno != curr_permno:
                changed_ranks.append(k)
                switches_per_rank[k] += 1
        
        if changed_ranks:
            n_switch_days += 1
            entry = {
                'day_idx': i,
                'date': pd.Timestamp(dl.dates[i]).date(),
                'changed_ranks': changed_ranks,
                'prev_map': {k: prev_map.get(k) for k in changed_ranks},
                'curr_map': {k: curr_map.get(k) for k in changed_ranks},
            }
            switch_log.append(entry)
    
    n_total = end_idx - max(start_idx, 1)
    
    # Print summary
    print(f"Rank Switch Analysis ({pd.Timestamp(dl.dates[max(start_idx,1)]).date()} "
          f"to {pd.Timestamp(dl.dates[end_idx-1]).date()})")
    print(f"  Total trading days:  {n_total}")
    print(f"  Days with switches:  {n_switch_days} ({100*n_switch_days/n_total:.1f}%)")
    print(f"\n  Switches per rank:")
    for k in range(d):
        bar = '█' * (switches_per_rank[k] // max(1, max(switches_per_rank) // 30))
        print(f"    Rank {k:>3d}: {switches_per_rank[k]:>5d} {bar}")
    
    # Most stable and most volatile ranks
    print(f"\n  Most stable rank:   {np.argmin(switches_per_rank)} "
          f"({switches_per_rank.min()} switches)")
    print(f"  Most volatile rank: {np.argmax(switches_per_rank)} "
          f"({switches_per_rank.max()} switches)")
    
    if verbose and switch_log:
        print(f"\n  First 10 switch events:")
        for entry in switch_log[:10]:
            print(f"    {entry['date']}: ranks {entry['changed_ranks']}")
            for k in entry['changed_ranks']:
                print(f"      rank {k}: {entry['prev_map'][k]} → {entry['curr_map'][k]}")
    
    return {
        'n_switch_days': n_switch_days,
        'n_total_days': n_total,
        'switches_per_rank': switches_per_rank,
        'switch_log': switch_log,
    }