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
            mean_api_request_time = np.mean(api_request_times_msec) / 1000  # Convert to seconds
            max_api_request_time = np.max(api_request_times_msec) / 1000
            min_api_request_time = np.min(api_request_times_msec) / 1000
            mean_api_request_times_within_groups.append(mean_api_request_time)
            max_api_request_times_within_groups.append(max_api_request_time)
            min_api_request_times_within_groups.append(min_api_request_time)
        
        # Token counts
        if 'n_input_tokens' in agent_result:
            n_input_tokens_list.append(agent_result['n_input_tokens'])
        if 'n_output_tokens' in agent_result:
            n_output_tokens_list.append(agent_result['n_output_tokens'])
    
    timing_metrics = {}
    
    # Aggregate API request times
    if mean_api_request_times_within_groups:
        timing_metrics['trial/largest_mean_api_request_time'] = np.max(mean_api_request_times_within_groups)
        timing_metrics['trial/smallest_min_api_request_time'] = np.min(min_api_request_times_within_groups)
        timing_metrics['trial/largest_max_api_request_time'] = np.max(max_api_request_times_within_groups)
        timing_metrics['trial/mean_of_mean_api_request_time'] = np.mean(mean_api_request_times_within_groups)
        timing_metrics['trial/stdev_of_mean_api_request_time'] = np.std(mean_api_request_times_within_groups)
        timing_metrics['trial/stdev_of_max_api_request_time'] = np.std(max_api_request_times_within_groups)
    
    # Aggregate overall trial timing
    if overall_durations:
        timing_metrics['trial/trial_total_duration_mean_sec'] = np.mean(overall_durations)
        timing_metrics['trial/trial_total_duration_std_sec'] = np.std(overall_durations)
        timing_metrics['trial/trial_total_duration_min_sec'] = np.min(overall_durations)
        timing_metrics['trial/trial_total_duration_max_sec'] = np.max(overall_durations)
    
    # Aggregate environment setup timing
    if env_setup_durations:
        timing_metrics['trial/environment_setup_duration_mean_sec'] = np.mean(env_setup_durations)
        timing_metrics['trial/environment_setup_duration_std_sec'] = np.std(env_setup_durations)
        timing_metrics['trial/environment_setup_duration_min_sec'] = np.min(env_setup_durations)
        timing_metrics['trial/environment_setup_duration_max_sec'] = np.max(env_setup_durations)
    
    # Aggregate agent setup timing
    if agent_setup_durations:
        timing_metrics['trial/agent_setup_duration_mean_sec'] = np.mean(agent_setup_durations)
        timing_metrics['trial/agent_setup_duration_std_sec'] = np.std(agent_setup_durations)
        timing_metrics['trial/agent_setup_duration_min_sec'] = np.min(agent_setup_durations)
        timing_metrics['trial/agent_setup_duration_max_sec'] = np.max(agent_setup_durations)
    
    # Aggregate agent execution timing
    if agent_exec_durations:
        timing_metrics['trial/agent_execution_duration_mean_sec'] = np.mean(agent_exec_durations)
        timing_metrics['trial/agent_execution_duration_std_sec'] = np.std(agent_exec_durations)
        timing_metrics['trial/agent_execution_duration_min_sec'] = np.min(agent_exec_durations)
        timing_metrics['trial/agent_execution_duration_max_sec'] = np.max(agent_exec_durations)
    
    # Aggregate verifier timing
    if verifier_durations:
        timing_metrics['trial/verifier_duration_mean_sec'] = np.mean(verifier_durations)
        timing_metrics['trial/verifier_duration_std_sec'] = np.std(verifier_durations)
        timing_metrics['trial/verifier_duration_min_sec'] = np.min(verifier_durations)
        timing_metrics['trial/verifier_duration_max_sec'] = np.max(verifier_durations)
    
    # Aggregate episode counts
    if n_episodes_list:
        timing_metrics['trial/n_episodes_mean'] = np.mean(n_episodes_list)
        timing_metrics['trial/n_episodes_std'] = np.std(n_episodes_list)
        timing_metrics['trial/n_episodes_min'] = np.min(n_episodes_list)
        timing_metrics['trial/n_episodes_max'] = np.max(n_episodes_list)
        timing_metrics['trial/n_episodes_total'] = np.sum(n_episodes_list)
    
    rollout_metrics.update(timing_metrics)
    return rollout_metrics