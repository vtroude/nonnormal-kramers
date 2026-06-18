import numpy as np

def estimate_escape_rates(x, time=None):
    """
    Empirically estimate escape rates from +1→-1 and -1→+1 in a two-well stochastic system.
    
    Assumes you have a sampled time series x[0], x[1], ..., x[N-1], 
    with corresponding time stamps time[0], time[1], ..., time[N-1]. 
    If `time` is None, it is assumed the data are uniformly sampled with Δt = 1.
    
    We define:
      • plus-to-minus crossings:  x[i] > 0  and  x[i+1] < 0
      • minus-to-plus crossings:  x[i] < 0  and  x[i+1] > 0
    We compute each crossing time by linear interpolation at x=0.
    
    We also accumulate total time spent in the x>0 basin (plus basin)
    and total time spent in the x<0 basin (minus basin). Then
      escape_rate_{+\to-} = (# of plus→minus crossings) / (total_time_in_plus)
      escape_rate_{-\to+} = (# of minus→plus crossings) / (total_time_in_minus)
    
    Returns a dictionary with:
      'rate_plus_to_minus'   : float
      'rate_minus_to_plus'   : float
      'n_plus_to_minus'      : int
      'n_minus_to_plus'      : int
      'total_time_plus'      : float
      'total_time_minus'     : float
      'crossing_times_p2m'   : np.ndarray  # times of plus→minus crossings
      'crossing_times_m2p'   : np.ndarray  # times of minus→plus crossings
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < 2:
        raise ValueError("Time series too short (need at least two samples).")
    
    # If no time array is given, assume unit spacing
    if time is None:
        t = np.arange(N, dtype=float)
    else:
        t = np.asarray(time, dtype=float)
        if t.shape != x.shape:
            raise ValueError("`time` and `x` must have the same shape.")
    
    # Containers for crossing times
    crossing_times_p2m = []  # plus→minus (x>0 → x<0)
    crossing_times_m2p = []  # minus→plus (x<0 → x>0)
    
    # We'll also accumulate total time in x>0 and x<0
    total_time_plus  = 0.0
    total_time_minus = 0.0
    
    # Loop over each interval [i, i+1]
    for i in range(N - 1):
        xi, xi1 = x[i], x[i+1]
        ti, ti1 = t[i], t[i+1]
        dt = ti1 - ti
        
        # Case 1: entire interval in x>0
        if xi >  0 and xi1 >  0:
            total_time_plus += dt
        
        # Case 2: entire interval in x<0
        elif xi <  0 and xi1 <  0:
            total_time_minus += dt
        
        # Case 3: crossing from plus to minus (xi > 0, xi1 < 0)
        elif xi > 0 and xi1 < 0:
            # Find the t_c where x(t_c)=0 by linear interpolation:
            #    xi + (xi1 - xi)*( (t_c - ti)/(ti1 - ti) ) = 0
            # -> t_c = ti + (0 - xi) * (ti1 - ti)/(xi1 - xi)
            tc = ti + (0.0 - xi) * dt / (xi1 - xi)
            # Add time in plus up to t_c
            total_time_plus += (tc - ti)
            crossing_times_p2m.append(tc)
            # After crossing, from t_c to ti1 is in minus region
            total_time_minus += (ti1 - tc)
        
        # Case 4: crossing from minus to plus (xi < 0, xi1 > 0)
        elif xi < 0 and xi1 > 0:
            # Interpolate crossing time
            tc = ti + (0.0 - xi) * dt / (xi1 - xi)
            # From ti to t_c is in minus region
            total_time_minus += (tc - ti)
            crossing_times_m2p.append(tc)
            # From t_c to ti1 is plus region
            total_time_plus += (ti1 - tc)
        
        # Case 5: if either xi or xi1 is exactly zero, we treat zero as "neither basin."
        else:
            # If xi == 0 == xi1, the system sits unstable → ignore entire dt.
            # If xi == 0 but xi1 > 0, then from ti to ti1 is plus except perhaps at the instant ti.
            # If xi == 0 but xi1 < 0, then from ti to ti1 is minus.
            # Similarly for xi1 == 0. For simplicity, do:
            if xi == 0 and xi1 > 0:
                total_time_plus += dt
            elif xi == 0 and xi1 < 0:
                total_time_minus += dt
            elif xi1 == 0 and xi > 0:
                total_time_plus += dt
            elif xi1 == 0 and xi < 0:
                total_time_minus += dt
            # If xi=0, xi1=0, add nothing.
    
    # Convert lists to arrays
    crossing_times_p2m = np.array(crossing_times_p2m, dtype=float)
    crossing_times_m2p = np.array(crossing_times_m2p, dtype=float)
    n_p2m = len(crossing_times_p2m)
    n_m2p = len(crossing_times_m2p)
    
    # Avoid division by zero
    if total_time_plus > 0:
        rate_p2m = n_p2m / total_time_plus
    else:
        rate_p2m = np.nan
    
    if total_time_minus > 0:
        rate_m2p = n_m2p / total_time_minus
    else:
        rate_m2p = np.nan
    
    return {
        'rate_plus_to_minus'  : rate_p2m,
        'rate_minus_to_plus'  : rate_m2p,
        'n_plus_to_minus'     : n_p2m,
        'n_minus_to_plus'     : n_m2p,
        'total_time_plus'     : total_time_plus,
        'total_time_minus'    : total_time_minus,
        'crossing_times_p2m'  : crossing_times_p2m,
        'crossing_times_m2p'  : crossing_times_m2p
    }
