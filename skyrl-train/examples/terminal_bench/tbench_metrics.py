import numpy as np
from loguru import logger
from datetime import datetime
from typing import List, Dict, Any

def calculate_duration(started_at, finished_at):
    """Calculate duration in seconds between two ISO timestamp strings."""
    if started_at is None or finished_at is None:
        return None
    
    try:
        # Convert to string if not already
        started_at_str = str(started_at) if started_at is not None else None
        finished_at_str = str(finished_at) if finished_at is not None else None
        
        if started_at_str is None or finished_at_str is None:
            return None
        
        # Handle ISO format with 'Z' timezone indicator
        started_at_str = started_at_str.replace('Z', '+00:00')
        finished_at_str = finished_at_str.replace('Z', '+00:00')
        
        start = datetime.fromisoformat(started_at_str)
        finish = datetime.fromisoformat(finished_at_str)
        duration = (finish - start).total_seconds()
        
        # Return None for negative or invalid durations
        if duration < 0:
            logger.warning(f"Negative duration calculated: {duration}s (start={started_at}, finish={finished_at})")
            return None
            
        return duration
    except (ValueError, AttributeError, TypeError) as e:
        # Log the error for debugging
        logger.warning(f"Failed to calculate duration: started_at={started_at}, finished_at={finished_at}, error={e}")
        return None


def process_trial_timings(trial_results_list: List[Any], rollout_metrics: dict) -> dict:
    """
    Extract and log aggregate timing information from multiple trial results.
    Includes API request times, trial timings, episode counts, and token usage.
    
    Args:
        trial_results_list: List of trial results objects containing timing information
        rollout_metrics: Dictionary to update with timing metrics
    
    Returns:
        Updated rollout_metrics dictionary
    """
    if not trial_results_list:
        return rollout_metrics
    
    # Lists to collect timing data across all trials
    overall_durations = []
    env_setup_durations = []
    agent_setup_durations = []
    agent_exec_durations = []
    verifier_durations = []
    n_episodes_list = []
    n_input_tokens_list = []
    n_output_tokens_list = []
    
    # API request time statistics
    mean_api_request_times_within_groups = []
    max_api_request_times_within_groups = []
    min_api_request_times_within_groups = []
    sum_api_request_times_within_groups = []  # Total API time per trajectory
    
    for results in trial_results_list:
        if results is None:
            continue
        
        # Overall trial timing
        overall_duration = calculate_duration(
            getattr(results, 'started_at', None),
            getattr(results, 'finished_at', None)
        )
        if overall_duration is not None:  # Only append if valid
            overall_durations.append(overall_duration)
        
        # Environment setup timing
        env_setup = getattr(results, 'environment_setup', None)
        if env_setup is not None:
            env_duration = calculate_duration(
                getattr(env_setup, 'started_at', None),
                getattr(env_setup, 'finished_at', None)
            )
            if env_duration is not None:  # Only append if valid
                env_setup_durations.append(env_duration)
        
        # Agent setup timing
        agent_setup = getattr(results, 'agent_setup', None)
        if agent_setup is not None:
            agent_setup_duration = calculate_duration(
                getattr(agent_setup, 'started_at', None),
                getattr(agent_setup, 'finished_at', None)
            )
            if agent_setup_duration is not None:  # Only append if valid
                agent_setup_durations.append(agent_setup_duration)
        
        # Agent execution timing
        agent_exec = getattr(results, 'agent_execution', None)
        if agent_exec is not None:
            agent_exec_duration = calculate_duration(
                getattr(agent_exec, 'started_at', None),
                getattr(agent_exec, 'finished_at', None)
            )
            if agent_exec_duration is not None:  # Only append if valid
                agent_exec_durations.append(agent_exec_duration)
        
        # Verifier timing
        verifier = getattr(results, 'verifier', None)
        if verifier is not None:
            verifier_duration = calculate_duration(
                getattr(verifier, 'started_at', None),
                getattr(verifier, 'finished_at', None)
            )
            if verifier_duration is not None:  # Only append if valid
                verifier_durations.append(verifier_duration)
        
        # Extract agent result metadata
        agent_result = getattr(results, 'agent_result', None)
        if agent_result is not None:
            metadata = getattr(agent_result, 'metadata', None)
            
            # Number of episodes
            if metadata is not None and 'n_episodes' in metadata:
                n_episodes_list.append(metadata['n_episodes'])
            
            # API request times - handle both old and new formats
            if metadata is not None:
                api_request_times_msec = metadata.get('api_request_times_msec')
                if api_request_times_msec and len(api_request_times_msec) > 0:
                    try:
                        api_times_sec = []
                        
                        # Check the format by examining the first item
                        first_item = api_request_times_msec[0]
                        
                        if isinstance(first_item, (list, tuple)) and len(first_item) >= 2:
                            # OLD FORMAT: [(label, time), ...] or [[label, time], ...]
                            # Extract second element from each [label, time] pair
                            api_times_sec = [item[1] / 1000 for item in api_request_times_msec if len(item) > 1 and isinstance(item[1], (int, float))]
                        elif isinstance(first_item, (int, float)):
                            # NEW FORMAT: [time1, time2, time3, ...]
                            # Already a flat list of numbers (in milliseconds)
                            api_times_sec = [t / 1000 for t in api_request_times_msec if isinstance(t, (int, float))]
                        else:
                            logger.warning(f"Unexpected api_request_times_msec format: first_item type={type(first_item)}, value={first_item}")
                        
                        if api_times_sec:  # Only process if we have valid times
                            mean_api_request_time = np.mean(api_times_sec)
                            max_api_request_time = np.max(api_times_sec)
                            min_api_request_time = np.min(api_times_sec)
                            sum_api_request_time = np.sum(api_times_sec)  # Total time spent in ALL API calls
                            
                            mean_api_request_times_within_groups.append(mean_api_request_time)
                            max_api_request_times_within_groups.append(max_api_request_time)
                            min_api_request_times_within_groups.append(min_api_request_time)
                            sum_api_request_times_within_groups.append(sum_api_request_time)
                    except (IndexError, TypeError, ValueError) as e:
                        logger.warning(f"Failed to process api_request_times_msec: {api_request_times_msec}, error={e}")
            
            # Token counts
            if hasattr(agent_result, 'n_input_tokens') and agent_result.n_input_tokens is not None:
                n_input_tokens_list.append(agent_result.n_input_tokens)
            if hasattr(agent_result, 'n_output_tokens') and agent_result.n_output_tokens is not None:
                n_output_tokens_list.append(agent_result.n_output_tokens)
    
    timing_metrics = {}
    
    # Aggregate API request times
    if mean_api_request_times_within_groups:
        # Per-request statistics (mean/min/max across all API calls within a trajectory)
        timing_metrics['trial/largest_mean_api_request_time'] = np.max(mean_api_request_times_within_groups)
        timing_metrics['trial/smallest_min_api_request_time'] = np.min(min_api_request_times_within_groups)
        timing_metrics['trial/largest_max_api_request_time'] = np.max(max_api_request_times_within_groups)
        timing_metrics['trial/mean_of_mean_api_request_time'] = np.mean(mean_api_request_times_within_groups)
        timing_metrics['trial/stdev_of_mean_api_request_time'] = np.std(mean_api_request_times_within_groups)
        timing_metrics['trial/stdev_of_max_api_request_time'] = np.std(max_api_request_times_within_groups)
        
        # Total API time statistics (sum of all API calls within a trajectory)
        # This helps identify stragglers - trajectories that spent way more total time in API calls
        timing_metrics['trial/mean_sum_api_request_time_sec'] = np.mean(sum_api_request_times_within_groups)
        timing_metrics['trial/std_sum_api_request_time_sec'] = np.std(sum_api_request_times_within_groups)
        timing_metrics['trial/min_sum_api_request_time_sec'] = np.min(sum_api_request_times_within_groups)
        timing_metrics['trial/max_sum_api_request_time_sec'] = np.max(sum_api_request_times_within_groups)
        
        # Histogram percentiles for identifying stragglers
        timing_metrics['trial/sum_api_request_time_p50_sec'] = np.percentile(sum_api_request_times_within_groups, 50)
        timing_metrics['trial/sum_api_request_time_p75_sec'] = np.percentile(sum_api_request_times_within_groups, 75)
        timing_metrics['trial/sum_api_request_time_p90_sec'] = np.percentile(sum_api_request_times_within_groups, 90)
        timing_metrics['trial/sum_api_request_time_p95_sec'] = np.percentile(sum_api_request_times_within_groups, 95)
        timing_metrics['trial/sum_api_request_time_p99_sec'] = np.percentile(sum_api_request_times_within_groups, 99)
    
    # Aggregate overall trial timing - only compute if we have valid data
    if overall_durations:
        timing_metrics['trial/trial_total_duration_mean_sec'] = np.mean(overall_durations)
        timing_metrics['trial/trial_total_duration_std_sec'] = np.std(overall_durations)
        timing_metrics['trial/trial_total_duration_min_sec'] = np.min(overall_durations)
        timing_metrics['trial/trial_total_duration_max_sec'] = np.max(overall_durations)
        timing_metrics['trial/trial_total_duration_sum_sec'] = np.sum(overall_durations)
        
        # Percentiles for overall trial duration to identify stragglers
        timing_metrics['trial/trial_total_duration_p50_sec'] = np.percentile(overall_durations, 50)
        timing_metrics['trial/trial_total_duration_p75_sec'] = np.percentile(overall_durations, 75)
        timing_metrics['trial/trial_total_duration_p90_sec'] = np.percentile(overall_durations, 90)
        timing_metrics['trial/trial_total_duration_p95_sec'] = np.percentile(overall_durations, 95)
        timing_metrics['trial/trial_total_duration_p99_sec'] = np.percentile(overall_durations, 99)
    
    # Aggregate environment setup timing
    if env_setup_durations:
        timing_metrics['trial/environment_setup_duration_mean_sec'] = np.mean(env_setup_durations)
        timing_metrics['trial/environment_setup_duration_std_sec'] = np.std(env_setup_durations)
        timing_metrics['trial/environment_setup_duration_min_sec'] = np.min(env_setup_durations)
        timing_metrics['trial/environment_setup_duration_max_sec'] = np.max(env_setup_durations)
        timing_metrics['trial/environment_setup_duration_sum_sec'] = np.sum(env_setup_durations)
    
    # Aggregate agent setup timing
    if agent_setup_durations:
        timing_metrics['trial/agent_setup_duration_mean_sec'] = np.mean(agent_setup_durations)
        timing_metrics['trial/agent_setup_duration_std_sec'] = np.std(agent_setup_durations)
        timing_metrics['trial/agent_setup_duration_min_sec'] = np.min(agent_setup_durations)
        timing_metrics['trial/agent_setup_duration_max_sec'] = np.max(agent_setup_durations)
        timing_metrics['trial/agent_setup_duration_sum_sec'] = np.sum(agent_setup_durations)
    
    # Aggregate agent execution timing
    if agent_exec_durations:
        timing_metrics['trial/agent_execution_duration_mean_sec'] = np.mean(agent_exec_durations)
        timing_metrics['trial/agent_execution_duration_std_sec'] = np.std(agent_exec_durations)
        timing_metrics['trial/agent_execution_duration_min_sec'] = np.min(agent_exec_durations)
        timing_metrics['trial/agent_execution_duration_max_sec'] = np.max(agent_exec_durations)
        timing_metrics['trial/agent_execution_duration_sum_sec'] = np.sum(agent_exec_durations)
        
        # Percentiles for agent execution to identify stragglers
        timing_metrics['trial/agent_execution_duration_p50_sec'] = np.percentile(agent_exec_durations, 50)
        timing_metrics['trial/agent_execution_duration_p75_sec'] = np.percentile(agent_exec_durations, 75)
        timing_metrics['trial/agent_execution_duration_p90_sec'] = np.percentile(agent_exec_durations, 90)
        timing_metrics['trial/agent_execution_duration_p95_sec'] = np.percentile(agent_exec_durations, 95)
        timing_metrics['trial/agent_execution_duration_p99_sec'] = np.percentile(agent_exec_durations, 99)
    
    # Aggregate verifier timing
    if verifier_durations:
        timing_metrics['trial/verifier_duration_mean_sec'] = np.mean(verifier_durations)
        timing_metrics['trial/verifier_duration_std_sec'] = np.std(verifier_durations)
        timing_metrics['trial/verifier_duration_min_sec'] = np.min(verifier_durations)
        timing_metrics['trial/verifier_duration_max_sec'] = np.max(verifier_durations)
        timing_metrics['trial/verifier_duration_sum_sec'] = np.sum(verifier_durations)
    
    # Aggregate episode counts
    if n_episodes_list:
        timing_metrics['trial/n_episodes_mean'] = np.mean(n_episodes_list)
        timing_metrics['trial/n_episodes_std'] = np.std(n_episodes_list)
        timing_metrics['trial/n_episodes_min'] = np.min(n_episodes_list)
        timing_metrics['trial/n_episodes_max'] = np.max(n_episodes_list)
        timing_metrics['trial/n_episodes_total'] = np.sum(n_episodes_list)
    
    # Aggregate token counts
    if n_input_tokens_list:
        timing_metrics['trial/n_input_tokens_mean'] = np.mean(n_input_tokens_list)
        timing_metrics['trial/n_input_tokens_std'] = np.std(n_input_tokens_list)
        timing_metrics['trial/n_input_tokens_min'] = np.min(n_input_tokens_list)
        timing_metrics['trial/n_input_tokens_max'] = np.max(n_input_tokens_list)
        timing_metrics['trial/n_input_tokens_total'] = np.sum(n_input_tokens_list)
    
    if n_output_tokens_list:
        timing_metrics['trial/n_output_tokens_mean'] = np.mean(n_output_tokens_list)
        timing_metrics['trial/n_output_tokens_std'] = np.std(n_output_tokens_list)
        timing_metrics['trial/n_output_tokens_min'] = np.min(n_output_tokens_list)
        timing_metrics['trial/n_output_tokens_max'] = np.max(n_output_tokens_list)
        timing_metrics['trial/n_output_tokens_total'] = np.sum(n_output_tokens_list)
    
    rollout_metrics.update(timing_metrics)
    return rollout_metrics


def process_load_balance_metrics(
    outputs,
    rollout_metrics: dict
) -> dict:
    """
    Calculate load balance metrics across inference engines.
    
    Args:
        outputs: List of successful outputs with engine routing info
        rollout_metrics: Dictionary to update with load balance metrics
    
    Returns:
        Updated rollout_metrics dictionary
    """
    from collections import Counter
    
    # Count how many trajectories were routed to each engine
    engine_indices = [getattr(output, 'engine_idx', -1) for output in outputs if getattr(output, 'engine_idx', -1) >= 0]
    
    if not engine_indices:
        return rollout_metrics
    
    engine_counts = Counter(engine_indices)
    num_engines_used = len(engine_counts)
    trajectory_counts = list(engine_counts.values())
    
    # Basic load balance metrics
    rollout_metrics['inference_engine/num_engines_used'] = num_engines_used
    rollout_metrics['inference_engine/trajectories_per_engine_mean'] = np.mean(trajectory_counts)
    rollout_metrics['inference_engine/trajectories_per_engine_std'] = np.std(trajectory_counts)
    rollout_metrics['inference_engine/trajectories_per_engine_min'] = np.min(trajectory_counts)
    rollout_metrics['inference_engine/trajectories_per_engine_max'] = np.max(trajectory_counts)
    
    # Load balance coefficient (lower is more balanced)
    # Coefficient of variation: std / mean
    if np.mean(trajectory_counts) > 0:
        rollout_metrics['inference_engine/load_balance_cv'] = np.std(trajectory_counts) / np.mean(trajectory_counts)
    
    # Imbalance ratio: max / min (1.0 = perfect balance)
    if np.min(trajectory_counts) > 0:
        rollout_metrics['inference_engine/load_imbalance_ratio'] = np.max(trajectory_counts) / np.min(trajectory_counts)
    
    # Log the distribution for debugging
    logger.info(f"Load balance across {num_engines_used} engines: {dict(engine_counts)}")
    
    return rollout_metrics