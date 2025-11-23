import numpy as np
from datetime import datetime
from typing import List, Dict, Any

def calculate_duration(started_at, finished_at):
    """Calculate duration in seconds between two ISO timestamp strings."""
    if started_at is None or finished_at is None:
        return None
    
    try:
        start = datetime.fromisoformat(started_at.replace('Z', '+00:00'))
        finish = datetime.fromisoformat(finished_at.replace('Z', '+00:00'))
        return (finish - start).total_seconds()
    except (ValueError, AttributeError):
        return None


def process_trial_timings(trial_results_list: List[Dict[Any, Any]], rollout_metrics: dict) -> dict:
    """
    Extract and log aggregate timing information from multiple trial results.
    Includes API request times, trial timings, episode counts, and token usage.
    
    Args:
        trial_results_list: List of trial results dictionaries containing timing information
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
        overall_duration = calculate_duration(results.get('started_at'), results.get('finished_at'))
        if overall_duration is not None:
            overall_durations.append(overall_duration)
        
        # Environment setup timing
        env_setup = results.get('environment_setup', {})
        env_duration = calculate_duration(env_setup.get('started_at'), env_setup.get('finished_at'))
        if env_duration is not None:
            env_setup_durations.append(env_duration)
        
        # Agent setup timing
        agent_setup = results.get('agent_setup', {})
        agent_setup_duration = calculate_duration(agent_setup.get('started_at'), agent_setup.get('finished_at'))
        if agent_setup_duration is not None:
            agent_setup_durations.append(agent_setup_duration)
        
        # Agent execution timing
        agent_exec = results.get('agent_execution', {})
        agent_exec_duration = calculate_duration(agent_exec.get('started_at'), agent_exec.get('finished_at'))
        if agent_exec_duration is not None:
            agent_exec_durations.append(agent_exec_duration)
        
        # Verifier timing
        verifier = results.get('verifier', {})
        verifier_duration = calculate_duration(verifier.get('started_at'), verifier.get('finished_at'))
        if verifier_duration is not None:
            verifier_durations.append(verifier_duration)
        
        # Extract agent result metadata
        agent_result = results.get('agent_result', {})
        metadata = agent_result.get('metadata', {})
        
        # Number of episodes
        if 'n_episodes' in metadata:
            n_episodes_list.append(metadata['n_episodes'])
        
        # API request times
        api_request_times_msec = metadata.get('api_request_times_msec')
        if api_request_times_msec and len(api_request_times_msec) > 0:
            # Convert to seconds
            api_times_sec = [t / 1000 for t in api_request_times_msec]
            
            mean_api_request_time = np.mean(api_times_sec)
            max_api_request_time = np.max(api_times_sec)
            min_api_request_time = np.min(api_times_sec)
            sum_api_request_time = np.sum(api_times_sec)  # Total time spent in API calls
            
            mean_api_request_times_within_groups.append(mean_api_request_time)
            max_api_request_times_within_groups.append(max_api_request_time)
            min_api_request_times_within_groups.append(min_api_request_time)
            sum_api_request_times_within_groups.append(sum_api_request_time)
        
        # Token counts
        if 'n_input_tokens' in agent_result:
            n_input_tokens_list.append(agent_result['n_input_tokens'])
        if 'n_output_tokens' in agent_result:
            n_output_tokens_list.append(agent_result['n_output_tokens'])
    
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
        timing_metrics['trial/std_sum_api_request_time_std_sec'] = np.std(sum_api_request_times_within_groups)
        timing_metrics['trial/min_sum_api_request_time_sec'] = np.min(sum_api_request_times_within_groups)
        timing_metrics['trial/max_sum_api_request_time_sec'] = np.max(sum_api_request_times_within_groups)
        
        # Histogram percentiles for identifying stragglers
        timing_metrics['trial/sum_api_request_time_p50_sec'] = np.percentile(sum_api_request_times_within_groups, 50)
        timing_metrics['trial/sum_api_request_time_p75_sec'] = np.percentile(sum_api_request_times_within_groups, 75)
        timing_metrics['trial/sum_api_request_time_p90_sec'] = np.percentile(sum_api_request_times_within_groups, 90)
        timing_metrics['trial/sum_api_request_time_p95_sec'] = np.percentile(sum_api_request_times_within_groups, 95)
        timing_metrics['trial/sum_api_request_time_p99_sec'] = np.percentile(sum_api_request_times_within_groups, 99)
    
    # Aggregate overall trial timing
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


def _calculate_load_balance_metrics(
    outputs: List[TerminalBenchAgentOutput],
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
    engine_indices = [output.engine_idx for output in outputs if output.engine_idx >= 0]
    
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